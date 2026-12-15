//! Runs one `synaptext` command for a tool call and turns what it printed into a tool result.

use anyhow::{Context as _, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// More stdout than this is cut (a report is ~100 KB); the JSON document is parsed from what was kept.
const STDOUT_MAX: usize = 8 << 20;
/// How much of stderr a result shows: the end, where the error is.
const STDERR_TAIL: usize = 16 << 10;
/// After the command exits, how long to wait for its pipes to close (a grandchild could hold them open).
const PIPE_GRACE: Duration = Duration::from_secs(2);

pub struct Output {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: Option<Duration>,
    /// The client cancelled the call and the command was killed.
    pub cancelled: bool,
}

/// `<exe> --repo <repo> <argv...>` with no stdin (so it never prompts), in the checkout. It runs in its own process
/// group, which is killed after `timeout` (with anything the command started in it; `synaptext run` starts its supervisor
/// in a session of its own, which is meant to outlive the call). Killed the same way when `cancelled()` turns true.
pub fn run(
    exe: &Path,
    repo: &Path,
    argv: &[String],
    timeout: Duration,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Output> {
    let mut child = Command::new(exe)
        .arg("--repo")
        .arg(repo)
        .args(argv)
        .current_dir(repo)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .with_context(|| format!("starting {}", exe.display()))?;
    let out = Pipe::read(child.stdout.take().expect("stdout is piped"));
    let err = Pipe::read(child.stderr.take().expect("stderr is piped"));
    let t0 = Instant::now();
    let mut timed_out = None;
    let mut was_cancelled = false;
    let status = loop {
        if let Some(st) = child.try_wait().context("waiting for the command")? {
            break st;
        }
        let over = t0.elapsed() >= timeout;
        if over || cancelled() {
            if over {
                timed_out = Some(timeout);
            } else {
                was_cancelled = true;
            }
            let _ = crate::sys::kill_group(child.id(), libc::SIGKILL);
            let _ = child.kill();
            break child.wait().context("waiting for the killed command")?;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Ok(Output {
        code: status.code(),
        signal: status.signal(),
        stdout: out.collect(),
        stderr: err.collect(),
        timed_out,
        cancelled: was_cancelled,
    })
}

/// A pipe drained by a thread, so neither pipe can fill up and block the command.
struct Pipe {
    buf: Arc<Mutex<Vec<u8>>>,
    done: mpsc::Receiver<()>,
}

impl Pipe {
    fn read<R: Read + Send + 'static>(mut r: R) -> Self {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let (tx, done) = mpsc::channel();
        let b = Arc::clone(&buf);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 64 << 10];
            while let Ok(n) = r.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                let mut b = b.lock().expect("pipe buffer");
                let room = (STDOUT_MAX + 1).saturating_sub(b.len());
                b.extend_from_slice(&chunk[..n.min(room)]);
            }
            let _ = tx.send(());
        });
        Self { buf, done }
    }

    fn collect(self) -> Vec<u8> {
        let _ = self.done.recv_timeout(PIPE_GRACE);
        std::mem::take(&mut *self.buf.lock().expect("pipe buffer"))
    }
}

impl Output {
    /// Exit 0, or a JSON document that says `"ok": true` (`synaptext audit` exits 5 or 6 for `flagged`/`incomplete`).
    pub fn ok(&self) -> bool {
        self.timed_out.is_none()
            && !self.cancelled
            && (self.code == Some(0) || doc_says_ok(&String::from_utf8_lossy(&self.stdout)))
    }

    /// How the command ended, for a failed call.
    fn outcome(&self, argv: &[String]) -> String {
        let cmd = format!("`synaptext {}`", argv.join(" "));
        if self.cancelled {
            return format!("{cmd} was cancelled by the client and killed");
        }
        match (self.timed_out, self.code, self.signal) {
            (Some(t), _, _) => format!("{cmd} did not finish within {} s and was killed", t.as_secs()),
            (None, Some(c), _) => format!("{cmd} exited with code {c}"),
            (None, None, Some(s)) => format!("{cmd} was killed by signal {s}"),
            (None, None, None) => format!("{cmd} ended without an exit code"),
        }
    }

    /// The tool result: stdout as text (and as `structuredContent` when it is a JSON object and `structured`),
    /// stderr's tail when there is any, and how the command ended when it failed (`isError`).
    pub fn to_result(&self, argv: &[String], structured: bool) -> Value {
        let stdout = String::from_utf8_lossy(&self.stdout);
        let doc = if structured && self.stdout.len() <= STDOUT_MAX {
            serde_json::from_str::<Value>(stdout.trim()).ok().filter(Value::is_object)
        } else {
            None
        };
        let mut content = Vec::new();
        let text = if stdout.trim().is_empty() {
            "(no output on stdout)".to_string()
        } else if self.stdout.len() > STDOUT_MAX {
            format!("{}\n[stdout cut at {STDOUT_MAX} bytes]", head(&stdout, STDOUT_MAX))
        } else {
            stdout.into_owned()
        };
        content.push(json!({"type": "text", "text": text}));
        let stderr = String::from_utf8_lossy(&self.stderr);
        if !stderr.trim().is_empty() {
            content.push(json!({"type": "text", "text": format!("stderr:\n{}", tail(&stderr, STDERR_TAIL))}));
        }
        if !self.ok() {
            content.push(json!({"type": "text", "text": self.outcome(argv)}));
        }
        let mut r = json!({"content": content, "isError": !self.ok()});
        if let Some(doc) = doc {
            r["structuredContent"] = doc;
        }
        r
    }
}

/// Whether `stdout` is one JSON document with `"ok": true`.
pub fn doc_says_ok(stdout: &str) -> bool {
    serde_json::from_str::<Value>(stdout.trim()).is_ok_and(|d| d.get("ok") == Some(&Value::Bool(true)))
}

/// The first `max` bytes of `s`, cut at a character boundary.
pub fn head(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut i = max;
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    &s[..i]
}

/// The last `max` bytes of `s`, cut at a character boundary.
pub fn tail(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut i = s.len() - max;
    while !s.is_char_boundary(i) {
        i += 1;
    }
    &s[i..]
}
