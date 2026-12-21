//! Machine-readable output (`--json`) and exit codes.
//!
//! With `--json` a command prints exactly one JSON document on stdout and nothing else; every human message goes
//! to stderr. `run`, `fetch`, `dashboard` and `mcp` have no document of their own: with `--json` they do nothing and
//! give the error document. Every document has `"schema_version"` (`SCHEMA_VERSION`), `"command"` (the subcommand)
//! and `"ok"`.
//! On an error the document is `{"schema_version": 2, "command": ..., "ok": false, "error": "<message>",
//! "exit_code": N}`.
//!
//! Exit codes (also without `--json`):
//!
//! | code | meaning |
//! |---|---|
//! | 0 | success (`check`: no errors; `measure`: the run finished and wrote a record) |
//! | 1 | error: invalid input, a failed step, a refused gate, `check` found errors, `dashboard --check` is stale |
//! | 2 | usage error (unknown flag or command; the argument parser's message) |
//! | 3 | `measure`: this machine cannot run the experiment, or `measure` does not support it yet |
//! | 4 | `measure`: a download needs confirmation; pass `--yes` (no prompt is shown when stdin is not a terminal) |
//! | 5 | `compare`: the comparison is invalid |
//! | 6 | `compare`: inconclusive |
//! | 141 | the reader of the output closed it (`synaptext list \| head -1`); nothing is printed about it |

use serde_json::{json, Value};

/// The version of the format of every `--json` document and of results/index.json. Version 1 was never written
/// out: documents without `schema_version` are version 1 (report rows had `verdict` where version 2 has `state`).
pub const SCHEMA_VERSION: u32 = 2;

pub const OK: i32 = 0;
pub const ERROR: i32 = 1;
pub const CANNOT_RUN_HERE: i32 = 3;
pub const NEEDS_CONFIRMATION: i32 = 4;
/// 128 + SIGPIPE: what a shell reports for a program that a closed pipe ended.
pub const CLOSED_PIPE: i32 = 141;

/// An error with a specific exit code.
#[derive(Debug)]
pub struct Coded {
    pub code: i32,
    pub msg: String,
}

impl std::fmt::Display for Coded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for Coded {}

pub fn coded(code: i32, msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Coded { code, msg: msg.into() })
}

/// The exit code an error maps to: its `Coded` code, else 1.
pub fn code_of(e: &anyhow::Error) -> i32 {
    e.chain().find_map(|c| c.downcast_ref::<Coded>()).map_or(ERROR, |c| c.code)
}

/// A finished JSON document and the exit code to leave with.
pub struct Doc {
    pub value: Value,
    pub code: i32,
}

impl Doc {
    pub fn ok(value: Value) -> Self {
        Self { value, code: OK }
    }
}

/// The error document. An audit's always has `verdict` (docs/audit.md): null, since no audit ran.
pub fn error_doc(command: &str, e: &anyhow::Error) -> Value {
    let mut doc = json!({"command": command, "ok": false, "error": format!("{e:#}"), "exit_code": code_of(e)});
    if command == "audit" {
        doc["verdict"] = Value::Null;
    }
    doc
}

/// `println!` panics when the reader has closed the pipe. This makes that panic end the process quietly with
/// `CLOSED_PIPE`, wherever the print is; any other panic is reported as before. SIGPIPE stays ignored: its default
/// action would also end us on a write to a child process that has exited, where the caller reports an error.
pub fn end_quietly_on_a_closed_pipe() {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        if p.payload().downcast_ref::<String>().is_some_and(|m| is_closed_pipe(m)) {
            std::process::exit(CLOSED_PIPE);
        }
        report(p);
    }));
}

/// Whether a panic message is the standard library's for a print to a closed pipe: "failed printing to stdout: Broken
/// pipe (os error 32)".
fn is_closed_pipe(msg: &str) -> bool {
    let epipe = std::io::Error::from_raw_os_error(libc::EPIPE).to_string();
    msg.starts_with("failed printing to std") && msg.ends_with(&epipe)
}

/// The deprecated names this process was called with (docs/stability.md, Deprecation).
static DEPRECATIONS: std::sync::Mutex<Vec<Value>> = std::sync::Mutex::new(Vec::new());

/// A deprecated name was used: one note on stderr naming its replacement, and the `--json` document lists it
/// under `deprecations` ({old, new, since}), so an agent that reads only stdout sees it too.
pub fn deprecated(old: &str, new: &str, since: &str) {
    eprintln!("`{old}` is now `{new}`");
    if let Ok(mut d) = DEPRECATIONS.lock() {
        d.push(json!({"old": old, "new": new, "since": since}));
    }
}

/// The document with `schema_version` set, and `deprecations` when a deprecated name was used (objects only; a
/// document is always one).
pub fn versioned(mut value: Value) -> Value {
    if let Value::Object(m) = &mut value {
        m.insert("schema_version".into(), json!(SCHEMA_VERSION));
        let used = DEPRECATIONS.lock().map(|d| d.clone()).unwrap_or_default();
        if !used.is_empty() {
            m.insert("deprecations".into(), Value::Array(used));
        }
    }
    value
}

/// Prints the document (or the error document) on stdout, with its `schema_version`, and exits with its code.
pub fn emit(command: &str, r: anyhow::Result<Doc>) -> ! {
    let (value, code) = match r {
        Ok(d) => (d.value, d.code),
        Err(e) => {
            eprintln!("error: {e:#}");
            (error_doc(command, &e), code_of(&e))
        }
    };
    println!("{}", serde_json::to_string_pretty(&versioned(value)).expect("serializing the JSON document"));
    std::process::exit(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coded_errors_keep_their_code_through_context() {
        let e = coded(CANNOT_RUN_HERE, "no GPU");
        assert_eq!(code_of(&e), 3);
        let e = e.context("measure E4.1");
        assert_eq!(code_of(&e), 3);
        assert_eq!(code_of(&anyhow::anyhow!("plain")), ERROR);
        let d = error_doc("measure", &coded(NEEDS_CONFIRMATION, "pass --yes"));
        assert_eq!(d, json!({"command": "measure", "ok": false, "error": "pass --yes", "exit_code": 4}));
        let d = error_doc("audit", &anyhow::anyhow!("x"));
        assert_eq!(d, json!({"command": "audit", "ok": false, "error": "x", "exit_code": 1, "verdict": null}));
    }

    #[test]
    fn only_a_print_to_a_closed_pipe_ends_quietly() {
        let print = |to: &str, errno| format!("failed printing to {to}: {}", std::io::Error::from_raw_os_error(errno));
        assert!(is_closed_pipe(&print("stdout", libc::EPIPE)) && is_closed_pipe(&print("stderr", libc::EPIPE)));
        assert!(!is_closed_pipe(&print("stdout", libc::ENOSPC)), "a full disk is reported");
        assert!(!is_closed_pipe("index out of bounds"));
    }

    #[test]
    fn every_document_carries_the_schema_version() {
        let d = versioned(error_doc("report", &anyhow::anyhow!("x")));
        assert_eq!(d["schema_version"], 2);
        assert_eq!(d["ok"], false);
        let d = versioned(json!({"command": "list", "ok": true, "schema_version": 1}));
        assert_eq!(d["schema_version"], SCHEMA_VERSION, "the constant wins over anything a command set");
    }
}
