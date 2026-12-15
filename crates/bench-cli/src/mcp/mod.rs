//! `synaptext mcp`: the commands of this CLI as a Model Context Protocol server on stdio, for agents that do not use a
//! shell (docs/experiments.md T7.4; user documentation in crates/bench-cli/MCP.md).
//!
//! Every tool call runs this same executable as a child process, `synaptext --repo <checkout> <subcommand> <args>`, and
//! returns what that command printed, with its exit code: the server has no second implementation of any command. A
//! child process and not an in-process call, because stdout is the protocol channel here and the commands print to
//! stdout, and because a command that exits or panics must not take the server down.
//!
//! Protocol: JSON-RPC 2.0, one message per line on stdin and stdout (the MCP stdio transport). Nothing else is ever
//! written to stdout; diagnostics go to stderr. Requests are handled one at a time. Methods: `initialize`, `ping`,
//! `tools/list`, `tools/call`; notifications need no reply, and `notifications/cancelled` stops the call it names
//! (its command is killed and the request gets no reply). Built on `serde_json` alone: no MCP SDK and no async runtime
//! in a binary that is otherwise synchronous.
//!
//! Errors come in two layers. A request the server cannot accept (not JSON-RPC, an unknown method or tool, arguments
//! that fail the tool's schema) is a JSON-RPC error. A command that ran and failed is a result with `isError: true`
//! whose content holds the command's stdout, the end of its stderr and its exit code.

mod exec;
pub mod tasks;
mod tools;

#[cfg(test)]
mod tests;

use crate::config::Config;
use crate::paths::Paths;
use anyhow::{Context as _, Result};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

/// Protocol versions this server speaks, newest first. The tools behave the same in all of them; results carry
/// `structuredContent` from 2025-06-18 on.
pub const PROTOCOL_VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const STRUCTURED_SINCE: &str = "2025-06-18";

pub const SERVER_NAME: &str = "synaptext";

const INSTRUCTIONS: &str = "Tools of `synaptext`, the command-line tool of Synaptext, which re-runs \
published brain-to-text decoding methods on public data with leakage controls and compares the measured numbers with \
the published ones. Each tool runs one `synaptext` command in the server's checkout and returns its output and exit code \
(isError is true when the command failed); most return the command's JSON document as structuredContent. Start \
with synaptext_list (experiments and datasets), synaptext_results_index or synaptext_report (published vs measured) and \
synaptext_doctor (what this machine can run). synaptext_run_dry_run shows the resource gates of one experiment here; \
synaptext_audit_check checks a `synaptext audit` spec for any decoder's saved predictions. Tools that start, stop, download or \
execute something (synaptext_run, \
synaptext_stop, synaptext_fetch, synaptext_audit and the synaptext_task_* tools) exist only when the server was started with \
--allow-launch; they use this machine's disk, CPU and GPUs, download data under the hosts' licences, or run the \
Python code an audit spec names, so ask the user before calling them. synaptext_fetch and synaptext_audit run in the \
background: follow them with synaptext_task_status.";

/// JSON-RPC error codes.
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

pub struct Options {
    pub allow_launch: bool,
    pub timeout_s: u64,
}

/// What a tool call needs: the executable to run, the checkout, the limits, and the ids the tool schemas list.
pub struct Context {
    pub exe: PathBuf,
    pub repo: PathBuf,
    pub timeout: Duration,
    pub allow_launch: bool,
    /// `<runs>/_mcp`, or why there is none (no runs directory configured).
    pub tasks_root: std::result::Result<PathBuf, String>,
    pub experiments: Vec<String>,
    pub datasets: Vec<String>,
    /// Where an audit spec may be: the checkout, and the workspace when it exists (canonical paths).
    pub spec_roots: Vec<PathBuf>,
}

impl Context {
    pub fn new(paths: &Paths, cfg: &Config, opts: &Options) -> Result<Self> {
        let exe = std::env::current_exe().context("locating the bench executable")?;
        let repo = paths.repo.canonicalize().with_context(|| format!("resolving {}", paths.repo.display()))?;
        Ok(Self {
            spec_roots: spec_roots(&repo, paths),
            exe,
            repo,
            timeout: Duration::from_secs(opts.timeout_s.max(1)),
            allow_launch: opts.allow_launch,
            tasks_root: paths.runs().map(|r| r.join(tasks::DIR_NAME)).map_err(|e| format!("{e:#}")),
            experiments: cfg.experiments.iter().map(|e| e.id.clone()).collect(),

            datasets: cfg.datasets.keys().cloned().collect(),
        })
    }
}

/// The checkout and the workspace as `synaptext audit` resolves it ($SYNAPTEXT_ROOT, else ~/.synaptext), when it exists.
fn spec_roots(repo: &std::path::Path, paths: &Paths) -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    let mut roots = vec![repo.to_path_buf()];
    if let Ok(ws) = crate::audit::resolve_workspace(paths.root().ok(), home.as_deref()) {
        if let Ok(ws) = ws.canonicalize() {
            roots.push(ws);
        }
    }
    roots
}

/// `synaptext mcp`: serve on stdin/stdout until stdin is closed.
pub fn cmd(paths: &Paths, cfg: &Config, opts: &Options) -> Result<()> {
    let ctx = Context::new(paths, cfg, opts)?;
    eprintln!(
        "synaptext mcp: serving {} on stdio; launch tools {}",
        ctx.repo.display(),
        if ctx.allow_launch { "on (--allow-launch)" } else { "off (start with --allow-launch to offer them)" }
    );
    let stdout = std::io::stdout();
    Server::new(ctx).serve(std::io::BufReader::new(std::io::stdin()), stdout.lock())
}

/// The client's messages, read by a thread, so a running call can notice that it was cancelled. Messages that arrive
/// during a call wait their turn in `pending`.
pub struct Inbox {
    rx: mpsc::Receiver<String>,
    pending: VecDeque<String>,
}

impl Inbox {
    /// One line per message from `input`, until end of input.
    pub fn from_reader<R: BufRead + Send + 'static>(mut input: R) -> Self {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match input.read_until(b'\n', &mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(String::from_utf8_lossy(&buf).into_owned()).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        eprintln!("synaptext mcp: reading stdin: {e}");
                        break;
                    }
                }
            }
        });
        Self::from_channel(rx)
    }

    pub fn from_channel(rx: mpsc::Receiver<String>) -> Self {
        Self { rx, pending: VecDeque::new() }
    }

    /// The next message, waiting for it; None at end of input.
    fn next(&mut self) -> Option<String> {
        self.pending.pop_front().or_else(|| self.rx.recv().ok())
    }

    /// Without waiting: whether a `notifications/cancelled` for request `id` has arrived (it is consumed).
    fn cancelled(&mut self, id: &Value) -> bool {
        while let Ok(line) = self.rx.try_recv() {
            self.pending.push_back(line);
        }
        match self.pending.iter().position(|l| cancels(l, id)) {
            Some(i) => {
                self.pending.remove(i);
                true
            }
            None => false,
        }
    }
}

/// Whether `line` is a `notifications/cancelled` for request `id`.
fn cancels(line: &str, id: &Value) -> bool {
    serde_json::from_str::<Value>(line.trim()).is_ok_and(|m| {
        m["method"] == "notifications/cancelled" && m.get("id").is_none() && m["params"]["requestId"] == *id
    })
}

#[derive(Debug)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl RpcError {
    fn params(message: impl Into<String>) -> Self {
        Self { code: INVALID_PARAMS, message: message.into() }
    }
}

pub struct Server {
    ctx: Context,
    /// The protocol version agreed in `initialize`.
    version: Option<String>,
}

impl Server {
    pub fn new(ctx: Context) -> Self {
        Self { ctx, version: None }
    }

    /// Reads one message per line and writes one reply per request (none for a cancelled one), until end of input.
    pub fn serve<R: BufRead + Send + 'static, W: Write>(&mut self, input: R, out: W) -> Result<()> {
        self.serve_inbox(Inbox::from_reader(input), out)
    }

    pub fn serve_inbox<W: Write>(&mut self, mut inbox: Inbox, mut out: W) -> Result<()> {
        while let Some(line) = inbox.next() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_with(line, &mut |id| inbox.cancelled(id)) {
                // serde_json escapes control characters inside strings, so a reply is always one line.
                let mut s = serde_json::to_string(&reply).context("serializing a reply")?;
                s.push('\n');
                out.write_all(s.as_bytes()).context("writing stdout")?;
                out.flush().context("writing stdout")?;
            }
        }
        Ok(())
    }

    /// The reply to one message, or None when it needs none (a notification, or a response from the client).
    #[cfg(test)]
    pub fn handle(&mut self, line: &str) -> Option<Value> {
        self.handle_with(line, &mut |_| false)
    }

    /// `handle`, where `cancelled(id)` says whether request `id` was cancelled while it runs: then its command is
    /// killed and there is no reply.
    fn handle_with(&mut self, line: &str, cancelled: &mut dyn FnMut(&Value) -> bool) -> Option<Value> {
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Some(error_reply(Value::Null, PARSE_ERROR, &format!("not JSON: {e}"))),
        };
        let Some(obj) = msg.as_object() else {
            return Some(error_reply(
                Value::Null,
                INVALID_REQUEST,
                "expected one JSON-RPC message object (batches are not supported)",
            ));
        };
        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            // A response to a request of ours: this server sends none, so there is nothing to match it with.
            if obj.contains_key("result") || obj.contains_key("error") {
                return None;
            }
            return Some(error_reply(usable_id(id), INVALID_REQUEST, "a request needs a string \"method\""));
        };
        let Some(id) = id else {
            // A notification (initialized, cancelled, progress, ...): nothing to answer.
            return None;
        };
        if !(id.is_string() || id.is_i64() || id.is_u64()) || obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
        {
            return Some(error_reply(
                usable_id(Some(id)),
                INVALID_REQUEST,
                "a request needs \"jsonrpc\": \"2.0\" and a string or integer \"id\"",
            ));
        }
        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        let mut was_cancelled = false;
        let reply = {
            let mut check = || {
                let c = cancelled(&id);
                was_cancelled |= c;
                c
            };
            self.request(method, &params, &mut check)
        };
        if was_cancelled {
            return None;
        }
        Some(match reply {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(e) => error_reply(id, e.code, &e.message),
        })
    }

    fn request(
        &mut self,
        method: &str,
        params: &Value,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<Value, RpcError> {
        match method {
            "initialize" => Ok(self.initialize(params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools::definitions(&self.ctx)})),
            "tools/call" => {
                let p =
                    params.as_object().ok_or_else(|| RpcError::params("tools/call needs params {name, arguments}"))?;
                let name = p
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| RpcError::params("tools/call needs a string \"name\""))?;
                let empty = Map::new();
                let args = match p.get("arguments") {
                    None | Some(Value::Null) => &empty,
                    Some(Value::Object(m)) => m,
                    Some(_) => return Err(RpcError::params("\"arguments\" must be an object")),
                };
                tools::call(&self.ctx, name, args, self.structured(), cancelled)
            }
            _ => Err(RpcError {
                code: METHOD_NOT_FOUND,
                message: format!("method {method:?} is not supported (this server offers tools only)"),
            }),
        }
    }

    /// Answers with the client's protocol version when this server speaks it, else with its newest.
    fn initialize(&mut self, params: &Value) -> Value {
        let asked = params.get("protocolVersion").and_then(Value::as_str);
        let version = asked.filter(|v| PROTOCOL_VERSIONS.contains(v)).unwrap_or(PROTOCOL_VERSIONS[0]);
        self.version = Some(version.to_string());
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {
                "name": SERVER_NAME,
                "title": "Synaptext",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": INSTRUCTIONS,
        })
    }

    /// Whether results may carry `structuredContent` (protocol 2025-06-18 or later; assumed before `initialize`).
    fn structured(&self) -> bool {
        self.version.as_deref().is_none_or(|v| v >= STRUCTURED_SINCE)
    }
}

fn usable_id(id: Option<Value>) -> Value {
    id.filter(|v| v.is_string() || v.is_i64() || v.is_u64()).unwrap_or(Value::Null)
}

fn error_reply(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// A tool result holding one text block (a failure of the call itself, as opposed to a protocol error).
fn text_result(text: &str, is_error: bool) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": is_error})
}

/// A tool result holding a JSON document: as text always, and as `structuredContent` when the protocol has it.
fn json_result(doc: Value, structured: bool) -> Value {
    let text = serde_json::to_string_pretty(&doc).unwrap_or_default();
    let mut r = json!({"content": [{"type": "text", "text": text}], "isError": false});
    if structured && doc.is_object() {
        r["structuredContent"] = doc;
    }
    r
}
