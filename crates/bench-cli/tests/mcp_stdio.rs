//! End to end: the built `synaptext` as a stdio MCP server (`synaptext mcp`), driven over pipes the way an MCP client drives
//! it, in this checkout with an empty temporary workspace. Needs no network, GPU or dataset.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const BENCH: &str = env!("CARGO_BIN_EXE_synaptext");
const REPLY_WAIT: Duration = Duration::from_secs(300);

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// The workspace variables, all under `ws` (never the real workspace of the machine running the tests).
fn workspace(cmd: &mut Command, ws: &Path) {
    cmd.env("SYNAPTEXT_ROOT", ws).env("SYNAPTEXT_DATA", ws.join("datasets")).env("SYNAPTEXT_RUNS", ws.join("runs"));
    // The older names (BENCH_*) a site exports would add a note on stderr (env.rs); the tests use the new
    // names only.
    for name in synaptext::env::READ {
        for old in &synaptext::env::names(name)[1..] {
            cmd.env_remove(old);
        }
    }
}

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    next_id: u64,
}

impl Client {
    fn start(ws: &Path, extra: &[&str]) -> Self {
        let mut cmd = Command::new(BENCH);
        cmd.arg("mcp").arg("--repo").arg(repo()).args(extra);
        workspace(&mut cmd, ws);
        let mut child =
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().expect("starting bench");
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let stdin = child.stdin.take();
        Self { child, stdin, lines, next_id: 1 }
    }

    fn send(&mut self, msg: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin is open");
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let line = self.lines.recv_timeout(REPLY_WAIT).unwrap_or_else(|_| panic!("no reply to {method} (id {id})"));
        let reply: Value =
            serde_json::from_str(&line).unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line}"));
        assert_eq!(reply["jsonrpc"], "2.0");
        assert_eq!(reply["id"], id, "{reply}");
        reply
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        let r = self.request("tools/call", json!({"name": name, "arguments": args}));
        assert!(r.get("error").is_none(), "{name}: protocol error {r}");
        r["result"].clone()
    }

    fn initialize(&mut self) {
        let r = self.request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "mcp_stdio test", "version": "0"}}),
        );
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(r["result"]["serverInfo"]["name"], "synaptext");
        assert!(r["result"]["capabilities"]["tools"].is_object());
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    fn tool_names(&mut self) -> Vec<String> {
        let r = self.request("tools/list", json!({}));
        r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect()
    }

    /// Closes stdin: the server must exit 0 and print nothing more.
    fn finish(mut self) {
        drop(self.stdin.take());
        let t0 = Instant::now();
        let status = loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                break st;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "server did not exit after stdin closed");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert!(status.success(), "server exited with {status}");
        assert!(self.lines.recv_timeout(Duration::from_secs(1)).is_err(), "output after the last reply");
    }
}

/// `bench <argv>` run directly, as a shell user would: (stdout, success).
fn direct(ws: &Path, argv: &[&str]) -> (String, bool) {
    let mut cmd = Command::new(BENCH);
    cmd.arg("--repo").arg(repo()).args(argv).stdin(Stdio::null());
    workspace(&mut cmd, ws);
    let out = cmd.output().unwrap();
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.success())
}

fn text(result: &Value) -> String {
    result["content"][0]["text"].as_str().unwrap().to_string()
}

/// Output with what changes from one call to the next replaced: times (`2026-12-10T00:15:03Z`, job and task stamps
/// `20261210T001503Z`) and the load average (in text, and as the `load_average` member of a JSON document).
fn normalize(s: &str) -> String {
    let times = regex::Regex::new(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?").unwrap();
    let stamps = regex::Regex::new(r"\d{8}T\d{6}Z").unwrap();
    let load = regex::Regex::new(r"load average (n/a|[0-9.]+(,? [0-9.]+)*)").unwrap();
    let load_json = regex::Regex::new(r#""load_average":\s*("[^"]*"|null)"#).unwrap();
    let s = times.replace_all(s, "<time>");
    let s = stamps.replace_all(&s, "<stamp>");
    let s = load.replace_all(&s, "load average <load>");
    load_json.replace_all(&s, r#""load_average": "<load>""#).into_owned()
}

#[test]
fn normalize_replaces_only_what_changes_between_calls() {
    assert_eq!(
        normalize("job 20261210T001503Z-E1.1 started 2026-12-10T00:15:03Z; load average 0.52 0.40 0.33 (whole)"),
        "job <stamp>-E1.1 started <time>; load average <load> (whole)"
    );
    assert_eq!(normalize(r#"{"load_average": "1.5 2 3", "n": 4}"#), r#"{"load_average": "<load>", "n": 4}"#);
    assert_eq!(normalize(r#"{"load_average":null}"#), r#"{"load_average": "<load>"}"#);
    assert_eq!(normalize("E1.1 measured 87.4, published 87.0, n=10"), "E1.1 measured 87.4, published 87.0, n=10");
}

#[test]
fn read_only_tools_return_what_the_commands_print() {
    let ws = tempfile::tempdir().unwrap();
    let mut c = Client::start(ws.path(), &[]);
    c.initialize();

    let names = c.tool_names();
    for t in [
        "synaptext_list",
        "synaptext_check",
        "synaptext_report",
        "synaptext_status",
        "synaptext_doctor",
        "synaptext_results_index",
        "synaptext_dashboard_check",
        "synaptext_run_dry_run",
        "synaptext_audit_check",
    ] {
        assert!(names.contains(&t.to_string()), "{t} not offered: {names:?}");
    }
    for t in [
        "synaptext_run",
        "synaptext_stop",
        "synaptext_fetch",
        "synaptext_audit",
        "synaptext_task_status",
        "synaptext_task_list",
        "synaptext_task_cancel",
    ] {
        assert!(!names.contains(&t.to_string()), "{t} offered without --allow-launch");
    }

    // The same output and the same success as the command run directly, once times are normalized; the commands
    // with a JSON document print it, and it is also the structured content.
    for (tool, args, argv) in [
        ("synaptext_list", json!({}), vec!["--json", "list"]),
        ("synaptext_check", json!({}), vec!["--json", "check"]),
        ("synaptext_report", json!({}), vec!["--json", "report"]),
        ("synaptext_dashboard_check", json!({}), vec!["dashboard", "--check"]),
    ] {
        let r = c.call(tool, args);
        let (stdout, ok) = direct(ws.path(), &argv);
        assert_eq!(r["isError"], !ok, "{tool}: {r}");
        let expected = if stdout.trim().is_empty() { "(no output on stdout)".to_string() } else { stdout.clone() };
        assert_eq!(normalize(&text(&r)), normalize(&expected), "{tool}");
        if argv[0] == "--json" {
            let doc: Value = serde_json::from_str(&stdout).unwrap();
            assert_eq!(doc["command"], argv[1], "{tool}");
            assert_eq!(normalize(&r["structuredContent"].to_string()), normalize(&doc.to_string()), "{tool}");
        }
    }

    // status prints the load average: compared once normalized.
    let r = c.call("synaptext_status", json!({"all": true}));
    let (stdout, ok) = direct(ws.path(), &["--json", "status", "--all"]);
    assert_eq!(r["isError"], !ok, "{r}");
    assert_eq!(normalize(&text(&r)), normalize(&stdout));
    assert_eq!(r["structuredContent"]["command"], "status", "{r}");

    // doctor probes the machine: free disk space and GPU memory in use change between two calls, so those are
    // dropped; the rest (machine, tools, every experiment's readiness and `measure` support) is compared as it is.
    let r = c.call("synaptext_doctor", json!({}));
    let (stdout, ok) = direct(ws.path(), &["--json", "doctor"]);
    assert!(ok, "{stdout}");
    assert_eq!(r["isError"], false, "{r}");
    let steady = |mut d: Value| {
        d["machine"]["disk"]["workspace_free_bytes"] = Value::Null;
        if let Some(gpus) = d["machine"]["gpus"].as_array_mut() {
            gpus.iter_mut().for_each(|g| g["memory_used_mib"] = Value::Null);
        }
        let kept: Vec<Value> = d["experiments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                assert!(e["readiness"].is_string() && e["measure"]["supported"].is_boolean(), "doctor keys: {e}");
                json!([e["id"], e["readiness"], e["measure"]])
            })
            .collect();
        d["experiments"] = json!(kept);
        d
    };
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["command"], "doctor");
    assert!(!doc["experiments"].as_array().unwrap().is_empty());
    assert_eq!(steady(r["structuredContent"].clone()), steady(doc));

    // The results index: results/index.json as committed, whole or filtered; reading it runs nothing.
    let committed: Value =
        serde_json::from_str(&std::fs::read_to_string(repo().join("results/index.json")).unwrap()).unwrap();
    let rows = committed["rows"].as_array().unwrap();
    let r = c.call("synaptext_results_index", json!({}));
    assert_eq!(r["isError"], false, "{r}");
    let got = &r["structuredContent"];
    assert_eq!(got["rows"], committed["rows"]);
    assert_eq!(got["summary"], committed["summary"]);
    assert_eq!(got["filter"]["rows_total"], rows.len());
    let e11: Vec<&Value> = rows.iter().filter(|x| x["experiment"] == "E1.1").collect();
    assert!(!e11.is_empty());
    let r = c.call("synaptext_results_index", json!({"experiment": "E1.1"}));
    assert_eq!(r["structuredContent"]["rows"], json!(e11));
    let t = e11[0]["target_id"].as_str().unwrap();
    let r = c.call("synaptext_results_index", json!({"target_id": t}));
    assert_eq!(r["structuredContent"]["rows"], json!([e11[0]]));
    let r = c.request("tools/call", json!({"name": "synaptext_results_index", "arguments": {"experiment": "../E1.1"}}));
    assert_eq!(r["error"]["code"], -32602, "{r}");

    // An audit spec from the checkout's examples, checked: its data files are made by make_synthetic.py, so here the
    // check reports them missing; the result is the command's own document, as when run directly.
    let spec = repo().join("examples/audit/planted_leak.toml");
    let r = c.call("synaptext_audit_check", json!({"spec": "examples/audit/planted_leak.toml"}));
    let (stdout, ok) = direct(ws.path(), &["audit", spec.to_str().unwrap(), "--dry-run", "--json"]);
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["command"], "audit");
    assert_eq!(r["isError"], !(ok || doc["ok"] == true), "{r}");
    assert_eq!(normalize(&text(&r)), normalize(&stdout));
    assert_eq!(normalize(&r["structuredContent"].to_string()), normalize(&doc.to_string()));
    // A spec outside the checkout and the workspace is refused before anything runs.
    let r = c.request("tools/call", json!({"name": "synaptext_audit_check", "arguments": {"spec": "/etc/hosts.toml"}}));
    assert_eq!(r["error"]["code"], -32602, "{r}");

    // A dry run starts nothing and writes nothing; whether its gates pass depends on the machine.
    let r = c.call("synaptext_run_dry_run", json!({"experiment": "E1.1"}));
    let all: String = r["content"].as_array().unwrap().iter().map(|b| b["text"].as_str().unwrap()).collect();
    assert!(all.contains("dry run"), "{r}");
    assert!(!ws.path().join("runs").join("_jobs").exists(), "a dry run created the job registry");

    // Refused before anything runs.
    let r = c.request("tools/call", json!({"name": "synaptext_run_dry_run", "arguments": {"experiment": "../E1.1"}}));
    assert_eq!(r["error"]["code"], -32602, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().starts_with("invalid arguments"), "{r}");
    // A launch tool is not there without --allow-launch.
    let r = c.request("tools/call", json!({"name": "synaptext_run", "arguments": {"experiment": "E1.1"}}));
    assert_eq!(r["error"]["code"], -32602, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("--allow-launch"));
    // Unknown methods and broken lines get errors, and the server keeps serving.
    assert_eq!(c.request("resources/list", json!({}))["error"]["code"], -32601);
    c.send(&json!("not a message"));
    let line = c.lines.recv_timeout(REPLY_WAIT).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["error"]["code"], -32600);
    assert_eq!(c.request("ping", json!({}))["result"], json!({}));

    c.finish();
}

#[test]
fn fetch_runs_as_a_background_task_that_outlives_the_call() {
    let ws = tempfile::tempdir().unwrap();
    let mut c = Client::start(ws.path(), &["--allow-launch"]);
    c.initialize();
    let names = c.tool_names();
    for t in [
        "synaptext_run",
        "synaptext_stop",
        "synaptext_fetch",
        "synaptext_audit",
        "synaptext_task_status",
        "synaptext_task_list",
        "synaptext_task_cancel",
    ] {
        assert!(names.contains(&t.to_string()), "{t} not offered with --allow-launch");
    }

    // A dataset that does not exist: `synaptext fetch` fails at once, offline, and the task records it.
    let r = c.call("synaptext_fetch", json!({"dataset": "no-such-dataset", "verify_only": true}));
    assert_eq!(r["isError"], false, "{r}");
    let started = &r["structuredContent"];
    let id = started["task_id"].as_str().unwrap().to_string();
    assert!(id.contains("-fetch-no-such-dataset"), "{id}");
    assert_eq!(started["argv"], json!(["fetch", "no-such-dataset", "--verify-only"]));
    assert!(["starting", "running", "failed"].contains(&started["state"].as_str().unwrap()), "{started}");

    let t0 = Instant::now();
    let st = loop {
        let st = c.call("synaptext_task_status", json!({"task_id": id}))["structuredContent"].clone();
        if !["starting", "running"].contains(&st["state"].as_str().unwrap()) {
            break st;
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "task never ended: {st}");
        std::thread::sleep(Duration::from_millis(200));
    };
    assert_eq!(st["state"], "failed", "{st}");
    assert_eq!(st["exit_code"], 1, "{st}");
    assert!(st["stderr_tail"].as_str().unwrap().contains("no-such-dataset"), "{st}");
    let dir = ws.path().join("runs").join("_mcp").join(&id);
    assert!(dir.join("exit.json").is_file(), "no exit record in {}", dir.display());

    let l = c.call("synaptext_task_list", json!({}))["structuredContent"].clone();
    assert_eq!(l["tasks"][0]["task_id"], id.as_str(), "{l}");
    let r = c.call("synaptext_task_cancel", json!({"task_id": id}))["structuredContent"].clone();
    assert_eq!(r["cancel"], "nothing to cancel: the task is failed", "{r}");

    // An audit as a task: the example's data files do not exist here, so it fails at once with the command's document.
    let r = c.call("synaptext_audit", json!({"spec": "examples/audit/planted_leak.toml", "n_perm": 50}));
    assert_eq!(r["isError"], false, "{r}");
    let aid = r["structuredContent"]["task_id"].as_str().unwrap().to_string();
    assert!(aid.contains("-audit-planted_leak"), "{aid}");
    let t0 = Instant::now();
    let st = loop {
        let st = c.call("synaptext_task_status", json!({"task_id": aid}))["structuredContent"].clone();
        if !["starting", "running"].contains(&st["state"].as_str().unwrap()) {
            break st;
        }
        assert!(t0.elapsed() < Duration::from_secs(120), "audit task never ended: {st}");
        std::thread::sleep(Duration::from_millis(200));
    };
    assert_eq!(st["state"], "failed", "{st}");
    assert_eq!(st["exit_code"], 1, "{st}");
    assert_eq!(st["result"]["command"], "audit", "{st}");
    assert_eq!(st["result"]["ok"], false, "{st}");

    // An id that is not a task, and one that is not a plain id.
    assert_eq!(c.call("synaptext_task_status", json!({"task_id": "20200101T000000Z-fetch-x"}))["isError"], true);
    let r = c.request("tools/call", json!({"name": "synaptext_task_status", "arguments": {"task_id": "../_jobs"}}));
    assert_eq!(r["error"]["code"], -32602, "{r}");
    c.finish();
}

#[test]
fn the_wrapper_refuses_a_directory_outside_the_task_root() {
    let ws = tempfile::tempdir().unwrap();
    let elsewhere = ws.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::create_dir_all(ws.path().join("runs").join("_mcp")).unwrap();
    let mut cmd = Command::new(BENCH);
    cmd.arg("--repo").arg(repo()).arg("_mcp_task").arg(&elsewhere).stdin(Stdio::null());
    workspace(&mut cmd, ws.path());
    let out = cmd.output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("is not a task directory"), "{out:?}");
}
