//! Unit tests of `synaptext mcp`: the protocol, the tool table, argument checks, results, and background tasks. The
//! commands are played by a stand-in program (a shell script) so no test needs the network, a GPU or a dataset; the
//! real binary over a real pipe is tested in tests/mcp_stdio.rs.

use super::tasks;
use super::tools::{self, Plan, TOOLS};
use super::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// One stand-in `synaptext` for every test: `stand-in --repo <repo> <args...>` sources `<repo>/behaviour.sh` with the
/// args as "$@". Written and executed once before any test uses it: an executable written while another test thread
/// forks can fail to start ("text file busy"), the sourced behaviour file cannot.
fn stand_in() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("bench-mcp-stand-in-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("bench");
        std::fs::write(&exe, "#!/bin/sh\nrepo=\"$2\"\nshift 2\n. \"$repo/behaviour.sh\"\n").unwrap();
        std::fs::set_permissions(&exe, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let probe = dir.join("probe");
        std::fs::create_dir_all(&probe).unwrap();
        std::fs::write(probe.join("behaviour.sh"), "exit 0\n").unwrap();
        for _ in 0..100 {
            match std::process::Command::new(&exe).arg("--repo").arg(&probe).status() {
                Ok(st) if st.success() => return exe,
                _ => std::thread::sleep(Duration::from_millis(20)),
            }
        }
        panic!("the stand-in bench never started");
    })
}

struct Fixture {
    _tmp: tempfile::TempDir,
    repo: PathBuf,
    runs: PathBuf,
    /// The workspace (an audit spec may be here or in the checkout); `outside` is neither.
    ws: PathBuf,
    outside: PathBuf,
}

/// A checkout whose stand-in `synaptext` runs `behaviour` (shell, with the bench args as "$@").
fn fixture(behaviour: &str) -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().canonicalize().unwrap();
    let (repo, runs, ws, outside) = (base.join("repo"), base.join("runs"), base.join("ws"), base.join("outside"));
    for d in [&repo, &ws, &outside] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(repo.join("behaviour.sh"), behaviour).unwrap();
    Fixture { repo, runs, ws, outside, _tmp: tmp }
}

impl Fixture {
    fn ctx(&self, allow_launch: bool) -> Context {
        Context {
            exe: stand_in().to_path_buf(),
            repo: self.repo.clone(),
            timeout: Duration::from_secs(20),
            allow_launch,
            tasks_root: Ok(self.runs.join(tasks::DIR_NAME)),
            experiments: vec!["E1.1".into(), "E4.2".into()],
            datasets: vec!["ds003626".into()],
            spec_roots: vec![self.repo.clone(), self.ws.clone()],
        }
    }
    fn server(&self, allow_launch: bool) -> Server {
        Server::new(self.ctx(allow_launch))
    }
    fn ran(&self) -> bool {
        self.repo.join("ran").exists()
    }
}

fn request(s: &mut Server, id: u64, method: &str, params: Value) -> Value {
    let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    s.handle(&msg.to_string()).expect("a request gets a reply")
}

fn call(s: &mut Server, name: &str, args: Value) -> Value {
    let r = request(s, 7, "tools/call", json!({"name": name, "arguments": args}));
    assert!(r.get("error").is_none(), "protocol error: {r}");
    r["result"].clone()
}

fn texts(result: &Value) -> String {
    result["content"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap()).collect::<Vec<_>>().join("\n")
}

fn args(v: Value) -> serde_json::Map<String, Value> {
    v.as_object().unwrap().clone()
}

// ---- protocol ----

#[test]
fn initialize_answers_the_clients_version_when_supported_else_the_newest() {
    let f = fixture("");
    let mut s = f.server(false);
    for (asked, answered) in [
        ("2025-03-26", "2025-03-26"),
        ("2024-11-05", "2024-11-05"),
        ("2025-11-25", "2025-11-25"),
        ("1999-01-01", PROTOCOL_VERSIONS[0]),
    ] {
        let r = request(
            &mut s,
            1,
            "initialize",
            json!({"protocolVersion": asked, "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"}}),
        );
        assert_eq!(r["id"], 1);
        assert_eq!(r["result"]["protocolVersion"], answered, "asked {asked}");
        assert_eq!(r["result"]["serverInfo"]["name"], SERVER_NAME);
        assert_eq!(r["result"]["capabilities"]["tools"]["listChanged"], false);
        assert!(r["result"]["instructions"].as_str().unwrap().contains("--allow-launch"));
    }
}

#[test]
fn notifications_and_responses_get_no_reply_and_ping_gets_an_empty_result() {
    let f = fixture("");
    let mut s = f.server(false);
    assert_eq!(s.handle(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#), None);
    assert_eq!(s.handle(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":3}}"#), None);
    assert_eq!(s.handle(r#"{"jsonrpc":"2.0","id":5,"result":{}}"#), None);
    let r = request(&mut s, 2, "ping", Value::Null);
    assert_eq!(r, json!({"jsonrpc": "2.0", "id": 2, "result": {}}));
    // String ids are echoed as they are.
    let r = s.handle(r#"{"jsonrpc":"2.0","id":"abc","method":"ping"}"#).unwrap();
    assert_eq!(r["id"], "abc");
}

#[test]
fn malformed_messages_get_the_json_rpc_error_codes() {
    let f = fixture("");
    let mut s = f.server(false);
    let code = |r: Option<Value>| r.unwrap()["error"]["code"].as_i64().unwrap();
    assert_eq!(code(s.handle("not json")), -32700);
    assert_eq!(s.handle("not json").unwrap()["id"], Value::Null);
    assert_eq!(code(s.handle(r#"[{"jsonrpc":"2.0","id":1,"method":"ping"}]"#)), -32600);
    assert_eq!(code(s.handle(r#"{"id":1,"method":"ping"}"#)), -32600, "no jsonrpc member");
    assert_eq!(code(s.handle(r#"{"jsonrpc":"2.0","id":1.5,"method":"ping"}"#)), -32600, "fractional id");
    assert_eq!(code(s.handle(r#"{"jsonrpc":"2.0","id":1}"#)), -32600, "no method");
    assert_eq!(code(s.handle(r#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#)), -32601);
    assert_eq!(code(s.handle(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#)), -32602, "no params");
    assert_eq!(code(s.handle(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{}}"#)), -32602, "no name");
    let r = request(&mut s, 1, "tools/call", json!({"name": "synaptext_list", "arguments": [1]}));
    assert_eq!(r["error"]["code"], -32602, "arguments not an object");
    let r = request(&mut s, 1, "tools/call", json!({"name": "rm_rf", "arguments": {}}));
    assert_eq!(r["error"]["code"], -32602);
    assert!(r["error"]["message"].as_str().unwrap().contains("unknown tool"));
}

#[test]
fn serve_writes_exactly_one_line_per_request() {
    let f = fixture("echo listed\n");
    let mut s = f.server(false);
    let input = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"synaptext_list"}}"#,
        "{oops",
    ]
    .join("\n");
    let mut out = Vec::new();
    s.serve(std::io::Cursor::new(input.into_bytes()), &mut out).unwrap();
    let lines: Vec<Value> =
        String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).expect("each line is JSON")).collect();
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(texts(&lines[1]["result"]), "listed\n");
    assert_eq!(lines[2]["error"]["code"], -32700);
}

// ---- tool table ----

#[test]
fn launch_tools_are_offered_only_with_allow_launch() {
    let f = fixture("touch \"$PWD/ran\"\n");
    let names = |s: &mut Server| -> Vec<String> {
        let r = request(s, 1, "tools/list", json!({}));
        r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect()
    };
    let read_only: Vec<&str> = TOOLS.iter().filter(|t| !t.launch).map(|t| t.name).collect();
    assert_eq!(names(&mut f.server(false)), read_only);
    assert_eq!(names(&mut f.server(true)), TOOLS.iter().map(|t| t.name).collect::<Vec<_>>());
    for t in TOOLS.iter().filter(|t| t.launch) {
        let r = request(&mut f.server(false), 3, "tools/call", json!({"name": t.name, "arguments": {}}));
        assert_eq!(r["error"]["code"], -32602, "{}", t.name);
        assert!(r["error"]["message"].as_str().unwrap().contains("--allow-launch"));
    }
    assert!(!f.ran(), "a refused tool ran a command");
}

#[test]
fn every_tool_has_a_closed_schema_and_honest_annotations() {
    let f = fixture("");
    let ctx = f.ctx(true);
    for t in tools::definitions(&ctx) {
        let name = t["name"].as_str().unwrap();
        assert!(name.starts_with("synaptext_"), "{name}");
        assert!(!t["description"].as_str().unwrap().is_empty());
        let schema = &t["inputSchema"];
        assert_eq!(schema["type"], "object", "{name}");
        assert_eq!(schema["additionalProperties"], false, "{name}");
        for req in schema["required"].as_array().unwrap() {
            assert!(schema["properties"].get(req.as_str().unwrap()).is_some(), "{name}: {req} not a property");
        }
        let read_only = t["annotations"]["readOnlyHint"].as_bool().unwrap();
        // synaptext_audit writes an audit record and, in model mode, runs the spec's Python: not read-only.
        let mutating =
            ["synaptext_run", "synaptext_stop", "synaptext_fetch", "synaptext_audit", "synaptext_task_cancel"]
                .contains(&name);
        assert_eq!(read_only, !mutating, "{name}");
        let destructive = t["annotations"]["destructiveHint"].as_bool().unwrap();
        assert_eq!(destructive, ["synaptext_stop", "synaptext_task_cancel"].contains(&name), "{name}");
        let open_world = t["annotations"]["openWorldHint"].as_bool().unwrap();
        assert_eq!(open_world, name == "synaptext_fetch", "{name}");
    }
    let defs = tools::definitions(&ctx);
    let run = defs.iter().find(|t| t["name"] == "synaptext_run").unwrap();
    assert_eq!(run["inputSchema"]["properties"]["experiment"]["enum"], json!(["E1.1", "E4.2"]));
}

#[test]
fn arguments_become_exactly_the_documented_argv() {
    let p = |name: &str, a: Value| tools::plan(name, &args(a), &[]).unwrap();
    let run = |v: &[&str]| Plan::Run(v.iter().map(|s| s.to_string()).collect());
    // The commands that have a JSON document print it (`--json` is global: it comes before the subcommand).
    assert_eq!(p("synaptext_list", json!({})), run(&["--json", "list"]));
    assert_eq!(p("synaptext_check", json!({})), run(&["--json", "check"]));
    assert_eq!(p("synaptext_check", json!({"strict": true})), run(&["--json", "check", "--strict"]));
    assert_eq!(p("synaptext_check", json!({"strict": null})), run(&["--json", "check"]));
    assert_eq!(p("synaptext_report", json!({})), run(&["--json", "report"]));
    assert_eq!(p("synaptext_status", json!({"all": true})), run(&["--json", "status", "--all"]));
    assert_eq!(p("synaptext_doctor", json!({})), run(&["--json", "doctor"]));
    assert_eq!(p("synaptext_results_index", json!({})), Plan::Index { experiment: None, target_id: None });
    assert_eq!(
        p("synaptext_results_index", json!({"experiment": "E1.1", "target_id": null})),
        Plan::Index { experiment: Some("E1.1".into()), target_id: None }
    );
    assert_eq!(
        p("synaptext_results_index", json!({"target_id": "E1.1-inner-acc"})),
        Plan::Index { experiment: None, target_id: Some("E1.1-inner-acc".into()) }
    );
    assert_eq!(p("synaptext_dashboard_check", json!({})), run(&["dashboard", "--check"]));
    assert_eq!(p("synaptext_run_dry_run", json!({"experiment": "E1.1"})), run(&["run", "E1.1", "--dry-run"]));
    assert_eq!(
        p("synaptext_run", json!({"experiment": "E4.2", "gpus": [3, 5], "procs": 4})),
        run(&["run", "E4.2", "--gpu", "3", "--gpu", "5", "--procs", "4"])
    );
    assert_eq!(
        p("synaptext_stop", json!({"job": "20261209T234200Z-E1.1"})),
        run(&["stop", "20261209T234200Z-E1.1", "--grace", "30"])
    );
    assert_eq!(
        p("synaptext_fetch", json!({"dataset": "ds003626", "verify_only": true, "include": "-sub-01/.*"})),
        Plan::Task {
            kind: "fetch",
            target: "ds003626".into(),
            argv: ["fetch", "ds003626", "--verify-only", "--include=-sub-01/.*"].map(String::from).to_vec()
        }
    );
    assert_eq!(p("synaptext_task_status", json!({"task_id": "t-1"})), Plan::TaskStatus("t-1".into()));
    assert_eq!(p("synaptext_task_list", json!({})), Plan::TaskList);
    assert_eq!(
        p("synaptext_task_cancel", json!({"task_id": "t-1", "grace_s": 0})),
        Plan::TaskCancel("t-1".into(), Duration::ZERO)
    );
}

#[test]
fn bad_arguments_are_refused_and_nothing_runs() {
    let f = fixture("touch \"$PWD/ran\"\necho ran\n");
    let mut s = f.server(true);
    let refused = [
        ("synaptext_list", json!({"repo": "/"})),
        ("synaptext_check", json!({"strict": "yes"})),
        ("synaptext_run_dry_run", json!({})),
        ("synaptext_run_dry_run", json!({"experiment": "../x"})),
        ("synaptext_run_dry_run", json!({"experiment": "-x"})),
        ("synaptext_run_dry_run", json!({"experiment": "a/b"})),
        ("synaptext_run_dry_run", json!({"experiment": ".hidden"})),
        ("synaptext_run_dry_run", json!({"experiment": "E1.1; rm -rf ~"})),
        ("synaptext_run_dry_run", json!({"experiment": ""})),
        ("synaptext_run_dry_run", json!({"experiment": "x".repeat(65)})),
        ("synaptext_run_dry_run", json!({"experiment": 11})),
        ("synaptext_run", json!({"experiment": "E1.1", "gpus": [-1]})),
        ("synaptext_run", json!({"experiment": "E1.1", "gpus": [1.5]})),
        ("synaptext_run", json!({"experiment": "E1.1", "gpus": [256]})),
        ("synaptext_run", json!({"experiment": "E1.1", "gpus": [2, 2]})),
        ("synaptext_run", json!({"experiment": "E1.1", "gpus": "0"})),
        ("synaptext_run", json!({"experiment": "E1.1", "procs": 0})),
        ("synaptext_run", json!({"experiment": "E1.1", "extra": ["--evil"]})),
        ("synaptext_stop", json!({"job": "../../etc"})),
        ("synaptext_stop", json!({"job": "j", "grace_s": 99999})),
        ("synaptext_fetch", json!({"dataset": "ds003626", "dest": "/tmp/x"})),
        ("synaptext_fetch", json!({"dataset": "ds003626", "verify_only": true, "dry_run": true})),
        ("synaptext_fetch", json!({"dataset": "ds003626", "include": "a\nb"})),
        ("synaptext_fetch", json!({"dataset": "ds003626", "include": "x".repeat(513)})),
        ("synaptext_task_status", json!({"task_id": "../../x"})),
        ("synaptext_task_cancel", json!({"task_id": "t", "grace_s": -1})),
        ("synaptext_doctor", json!({"verbose": true})),
        ("synaptext_results_index", json!({"experiment": "../E1.1"})),
        ("synaptext_results_index", json!({"experiment": 11})),
        ("synaptext_results_index", json!({"target_id": "a/b"})),
        ("synaptext_results_index", json!({"target_id": "x".repeat(129)})),
        ("synaptext_results_index", json!({"path": "/etc/passwd"})),
    ];
    for (name, a) in refused {
        // Arguments that fail the schema are a protocol error, not a result.
        let r = request(&mut s, 9, "tools/call", json!({"name": name, "arguments": a}));
        assert_eq!(r["error"]["code"], -32602, "{name} {a}: {r}");
        let msg = r["error"]["message"].as_str().unwrap();
        assert!(msg.starts_with(&format!("invalid arguments for {name}: ")), "{name} {a}: {msg}");
    }
    assert!(!f.ran(), "a refused call ran a command");
    assert!(!f.runs.exists(), "a refused call created a task");
}

#[test]
fn audit_specs_must_be_toml_files_inside_the_checkout_or_the_workspace() {
    let f = fixture("touch \"$PWD/ran\"\necho \"$*\"\n");
    let write = |p: PathBuf| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, "label = \"x\"\n").unwrap();
        p
    };
    let in_repo = write(f.repo.join("specs/my audit.toml"));
    let in_ws = write(f.ws.join("audits/b.toml"));
    let outside = write(f.outside.join("c.toml"));
    write(f.repo.join("specs/notes.txt"));
    std::os::unix::fs::symlink(&outside, f.repo.join("specs/link.toml")).unwrap();
    std::os::unix::fs::symlink(&f.outside, f.repo.join("out")).unwrap();
    let mut s = f.server(true);

    // A relative spec is relative to the checkout; the command gets its real, absolute path.
    let r = call(&mut s, "synaptext_audit_check", json!({"spec": "specs/my audit.toml"}));
    assert_eq!(texts(&r), format!("audit {} --dry-run --json\n", in_repo.display()));
    let r = call(&mut s, "synaptext_audit_check", json!({"spec": in_ws.display().to_string()}));
    assert_eq!(texts(&r), format!("audit {} --dry-run --json\n", in_ws.display()));
    std::fs::remove_file(f.repo.join("ran")).unwrap();

    for spec in [
        json!(outside.display().to_string()),
        json!("specs/link.toml"),
        json!("out/c.toml"),
        json!("../outside/c.toml"),
        json!("specs/notes.txt"),
        json!("specs/missing.toml"),
        json!("specs"),
        json!("/etc/passwd"),
        json!(5),
    ] {
        for tool in ["synaptext_audit_check", "synaptext_audit"] {
            let r = request(&mut s, 9, "tools/call", json!({"name": tool, "arguments": {"spec": spec}}));
            assert_eq!(r["error"]["code"], -32602, "{tool} {spec}: {r}");
        }
    }
    assert!(!f.ran(), "a refused spec ran a command");
    assert!(!f.runs.exists(), "a refused spec started a task");
}

#[test]
fn audit_options_become_flags_and_the_task_is_named_after_the_spec() {
    let f = fixture("");
    std::fs::create_dir_all(f.repo.join("specs")).unwrap();
    std::fs::write(f.repo.join("specs/leaky windows.toml"), "").unwrap();
    let roots = [f.repo.clone(), f.ws.clone()];
    let spec = f.repo.join("specs/leaky windows.toml").display().to_string();
    let a = json!({"spec": "specs/leaky windows.toml", "n_perm": 200, "seed": 7, "alpha": 0.01, "n_refit": 0});
    assert_eq!(
        tools::plan("synaptext_audit", &args(a), &roots).unwrap(),
        Plan::Task {
            kind: "audit",
            target: "leaky_windows".into(),
            argv: vec![
                "audit".into(),
                spec.clone(),
                "--json".into(),
                "--n-perm".into(),
                "200".into(),
                "--seed".into(),
                "7".into(),
                "--alpha".into(),
                "0.01".into(),
                "--n-refit".into(),
                "0".into()
            ]
        }
    );
    for bad in [
        json!({"spec": "specs/leaky windows.toml", "alpha": 0}),
        json!({"spec": "specs/leaky windows.toml", "alpha": 0.6}),
        json!({"spec": "specs/leaky windows.toml", "alpha": "0.05"}),
        json!({"spec": "specs/leaky windows.toml", "n_perm": 0}),
        json!({"spec": "specs/leaky windows.toml", "n_perm": 100_001}),
        json!({"spec": "specs/leaky windows.toml", "n_refit": 10_001}),
        json!({"spec": "specs/leaky windows.toml", "out": "/tmp"}),
        json!({"spec": "specs/leaky windows.toml", "python": "/bin/sh"}),
        json!({"n_perm": 10}),
    ] {
        assert!(tools::plan("synaptext_audit", &args(bad.clone()), &roots).is_err(), "{bad}");
    }
    // The most an audit takes, here and in the schema a client reads.
    let most = json!({"spec": "specs/leaky windows.toml", "n_perm": 100_000, "n_refit": 10_000});
    assert!(tools::plan("synaptext_audit", &args(most), &roots).is_ok());
    let tools = tools::definitions(&f.ctx(true));
    let audit = tools.iter().find(|t| t["name"] == "synaptext_audit").unwrap();
    let props = &audit["inputSchema"]["properties"];
    assert_eq!((&props["n_perm"]["maximum"], &props["n_refit"]["maximum"]), (&json!(100_000), &json!(10_000)));
}

#[test]
fn a_document_that_says_ok_is_not_an_error_whatever_the_exit_code() {
    // The stand-in gets the spec's absolute path as $2.
    let f = fixture(
        "case \"$2\" in\n\
         */flagged.toml) echo '{\"command\": \"audit\", \"ok\": true, \"verdict\": \"flagged\", \"exit_code\": 5}'; exit 5 ;;\n\
         */broken.toml) echo '{\"command\": \"audit\", \"ok\": false, \"exit_code\": 1}'; exit 1 ;;\n\
         esac\n",
    );
    std::fs::write(f.repo.join("flagged.toml"), "").unwrap();
    std::fs::write(f.repo.join("broken.toml"), "").unwrap();
    let mut s = f.server(true);
    let r = call(&mut s, "synaptext_audit_check", json!({"spec": "flagged.toml"}));
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["verdict"], "flagged");
    let r = call(&mut s, "synaptext_audit_check", json!({"spec": "broken.toml"}));
    assert_eq!(r["isError"], true, "{r}");
    assert!(texts(&r).contains("exited with code 1"), "{}", texts(&r));

    // The same rule for a task: a flagged audit finished; a broken spec failed.
    let flagged = f.repo.join("flagged.toml").display().to_string();
    let (id, h) = wrapped(&f, &["audit", &flagged, "--json"]);
    h.join().unwrap();
    let st = tasks::status(&root(&f), &id).unwrap();
    assert_eq!(st["state"], "finished", "{st}");
    assert_eq!(st["exit_code"], 5);
    assert_eq!(st["result"]["verdict"], "flagged");
    let broken = f.repo.join("broken.toml").display().to_string();
    let (id, h) = wrapped(&f, &["audit", &broken, "--json"]);
    h.join().unwrap();
    assert_eq!(tasks::status(&root(&f), &id).unwrap()["state"], "failed");
}

// ---- results ----

#[test]
fn a_call_returns_stdout_stderr_and_how_the_command_ended() {
    let f = fixture(
        "[ \"$1\" = --json ] && shift\n\
         case \"$1\" in\n\
         list) echo \"args: $*\"; echo 'a warning' >&2 ;;\n\
         report) echo '{\"command\": \"report\", \"ok\": true, \"rows\": []}' ;;\n\
         check) echo 'E: broken'; exit 3 ;;\n\
         status) kill -9 $$ ;;\n\
         esac\n",
    );
    let mut s = f.server(false);
    let r = call(&mut s, "synaptext_list", json!({}));
    assert_eq!(r["isError"], false);
    assert_eq!(r["content"][0]["text"], "args: list\n");
    assert_eq!(r["content"][1]["text"], "stderr:\na warning\n");
    assert!(r.get("structuredContent").is_none());

    let r = call(&mut s, "synaptext_report", json!({}));
    assert_eq!(r["isError"], false);
    assert_eq!(r["structuredContent"], json!({"command": "report", "ok": true, "rows": []}));

    let r = call(&mut s, "synaptext_check", json!({}));
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("E: broken"));
    assert!(texts(&r).contains("`synaptext --json check` exited with code 3"), "{}", texts(&r));

    let r = call(&mut s, "synaptext_status", json!({}));
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("was killed by signal 9"), "{}", texts(&r));

    // Protocol versions before 2025-06-18 have no structuredContent.
    request(&mut s, 1, "initialize", json!({"protocolVersion": "2025-03-26"}));
    let r = call(&mut s, "synaptext_report", json!({}));
    assert!(r.get("structuredContent").is_none());
    assert!(texts(&r).contains("\"rows\""));
}

#[test]
fn every_tool_name_starts_with_the_prefix() {
    let f = fixture("echo '{\"ok\": true}'\n");
    let listed = request(&mut f.server(true), 2, "tools/list", json!({}));
    assert!(listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t["name"].as_str().unwrap().starts_with("synaptext_")));
}

#[test]
fn the_command_gets_the_checkout_and_no_stdin() {
    let f = fixture("pwd; if read line; then echo \"read: $line\"; else echo 'stdin is empty'; fi\n");
    let r = call(&mut f.server(false), "synaptext_list", json!({}));
    let out = texts(&r);
    let pwd = std::path::PathBuf::from(out.lines().next().unwrap());
    assert_eq!(pwd.canonicalize().unwrap(), f.repo.canonicalize().unwrap());
    assert!(out.contains("stdin is empty"), "{out}");
}

#[test]
fn a_command_over_the_time_limit_is_killed() {
    let f = fixture("sleep 30\n");
    let mut ctx = f.ctx(false);
    ctx.timeout = Duration::from_secs(1);
    let t0 = Instant::now();
    let r = tools::call(&ctx, "synaptext_list", &args(json!({})), true, &mut || false).unwrap();
    // The whole group is killed, so the sleep does not hold the pipes open for the grace period.
    assert!(t0.elapsed() < Duration::from_secs(4), "took {:?}", t0.elapsed());
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("did not finish within 1 s and was killed"), "{}", texts(&r));
}

// ---- cancellation ----

/// Serves `lines` sent one by one (each after `before(i)` returns), and returns the replies and how long it took.
fn serve_lines(s: Server, lines: Vec<Value>, before: impl Fn(usize)) -> (Vec<Value>, Duration) {
    let (tx, rx) = std::sync::mpsc::channel();
    let t0 = Instant::now();
    let mut s = s;
    let h = std::thread::spawn(move || {
        let mut out = Vec::new();
        s.serve_inbox(Inbox::from_channel(rx), &mut out).unwrap();
        out
    });
    for (i, l) in lines.iter().enumerate() {
        before(i);
        tx.send(format!("{l}\n")).unwrap();
    }
    drop(tx);
    let out = h.join().unwrap();
    let replies = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    (replies, t0.elapsed())
}

fn wait_for(path: &Path) {
    let t0 = Instant::now();
    while !path.exists() {
        assert!(t0.elapsed() < Duration::from_secs(10), "{} never appeared", path.display());
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_cancelled_call_kills_its_command_and_gets_no_reply() {
    let f = fixture("echo $$ > \"$PWD/pid.tmp\"; mv \"$PWD/pid.tmp\" \"$PWD/pid\"\nexec sleep 30\n");
    let call5 = json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "synaptext_list"}});
    let cancel5 = json!({"jsonrpc": "2.0", "method": "notifications/cancelled",
        "params": {"requestId": 5, "reason": "user stopped it"}});
    let ping = json!({"jsonrpc": "2.0", "id": 6, "method": "ping"});
    let pid_file = f.repo.join("pid");
    let (replies, took) = serve_lines(f.server(false), vec![call5, cancel5, ping], |i| {
        if i == 1 {
            wait_for(&pid_file);
        }
    });
    assert!(took < Duration::from_secs(10), "took {took:?}: the command was not killed");
    assert_eq!(replies, vec![json!({"jsonrpc": "2.0", "id": 6, "result": {}})], "the cancelled call got a reply");
    let pid: u32 = std::fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
    assert!(!crate::sys::pid_alive(pid), "the command {pid} still runs");
}

#[test]
fn messages_during_a_call_wait_their_turn_and_other_cancellations_do_not_stop_it() {
    let f = fixture("touch \"$PWD/started\"; sleep 1; echo done\n");
    let call5 = json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "synaptext_list"}});
    let cancel99 = json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}});
    let cancel_as_request = json!({"jsonrpc": "2.0", "id": 7, "method": "notifications/cancelled",
        "params": {"requestId": 5}});
    let ping = json!({"jsonrpc": "2.0", "id": 6, "method": "ping"});
    let started = f.repo.join("started");
    let (replies, _) = serve_lines(f.server(false), vec![call5, cancel99, cancel_as_request, ping], |i| {
        if i == 1 {
            wait_for(&started);
        }
    });
    assert_eq!(replies.len(), 3, "{replies:?}");
    assert_eq!(replies[0]["id"], 5);
    assert_eq!(texts(&replies[0]["result"]), "done\n");
    // A message with an id is a request, not a cancellation: unknown method.
    assert_eq!(replies[1]["id"], 7);
    assert_eq!(replies[1]["error"]["code"], -32601);
    assert_eq!(replies[2], json!({"jsonrpc": "2.0", "id": 6, "result": {}}));
}

#[test]
fn the_results_index_is_read_from_the_checkout_and_filtered() {
    let f = fixture("touch \"$PWD/ran\"\n");
    std::fs::create_dir_all(f.repo.join("results")).unwrap();
    let doc = json!({"columns": ["target_id", "experiment"], "summary": {"total": 3}, "rows": [
        {"target_id": "a-1", "experiment": "E1.1"},
        {"target_id": "a-2", "experiment": "E1.1"},
        {"target_id": "b-1", "experiment": "E4.2"},
    ]});
    std::fs::write(f.repo.join("results/index.json"), doc.to_string()).unwrap();
    let mut s = f.server(false);
    let ids = |r: &Value| -> Vec<String> {
        let rows = r["structuredContent"]["rows"].as_array().unwrap();
        rows.iter().map(|x| x["target_id"].as_str().unwrap().to_string()).collect()
    };
    let r = call(&mut s, "synaptext_results_index", json!({}));
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(ids(&r), ["a-1", "a-2", "b-1"]);
    assert_eq!(r["structuredContent"]["columns"], json!(["target_id", "experiment"]));
    assert_eq!(r["structuredContent"]["summary"], json!({"total": 3}), "other members are returned as they are");
    let r = call(&mut s, "synaptext_results_index", json!({"experiment": "E1.1"}));
    assert_eq!(ids(&r), ["a-1", "a-2"]);
    assert_eq!(
        r["structuredContent"]["filter"],
        json!({"experiment": "E1.1", "target_id": null, "rows_kept": 2, "rows_total": 3})
    );
    let r = call(&mut s, "synaptext_results_index", json!({"experiment": "E1.1", "target_id": "a-2"}));
    assert_eq!(ids(&r), ["a-2"]);
    let r = call(&mut s, "synaptext_results_index", json!({"experiment": "E4.2", "target_id": "a-2"}));
    assert_eq!(ids(&r), Vec::<String>::new());
    assert!(!f.ran(), "reading the index ran a command");

    // No index in the checkout: an error result that names the file, not a protocol error.
    std::fs::remove_file(f.repo.join("results/index.json")).unwrap();
    let r = call(&mut s, "synaptext_results_index", json!({}));
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("results/index.json"), "{}", texts(&r));
    std::fs::write(f.repo.join("results/index.json"), "{\"columns\": []}").unwrap();
    let r = call(&mut s, "synaptext_results_index", json!({}));
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("no \"rows\" list"), "{}", texts(&r));
}

// ---- background tasks ----

fn root(f: &Fixture) -> PathBuf {
    f.runs.join(tasks::DIR_NAME)
}

/// A task run by the wrapper in a thread of this test, as `synaptext _mcp_task` would; the wrapper record is this test
/// process, which is alive.
fn wrapped(f: &Fixture, argv: &[&str]) -> (String, std::thread::JoinHandle<()>) {
    let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    let (id, dir) = tasks::create(&root(f), "fetch", "ds003626", &argv, chrono::Utc::now()).unwrap();
    std::fs::write(
        dir.join("wrapper.json"),
        format!(
            "{{\"pid\": {}, \"ticks\": {}}}",
            std::process::id(),
            crate::sys::start_ticks(std::process::id()).map_or("null".into(), |t| t.to_string())
        ),
    )
    .unwrap();
    let (exe, repo) = (stand_in().to_path_buf(), f.repo.clone());
    let h = std::thread::spawn(move || tasks::run_wrapped(&dir, &exe, &repo).unwrap());
    (id, h)
}

#[test]
fn a_task_records_its_result_and_exit_code() {
    let f = fixture(
        "case \"$2\" in\n\
         good) echo '{\"command\": \"fetch\", \"ok\": true}'; echo progress >&2 ;;\n\
         bad) echo 'half a line'; echo 'no such dataset' >&2; exit 1 ;;\n\
         esac\n",
    );
    let (good, h) = wrapped(&f, &["fetch", "good"]);
    h.join().unwrap();
    let st = tasks::status(&root(&f), &good).unwrap();
    assert_eq!(st["state"], "finished", "{st}");
    assert_eq!(st["exit_code"], 0);
    assert_eq!(st["result"], json!({"command": "fetch", "ok": true}));
    assert_eq!(st["stderr_tail"], "progress\n");
    assert_eq!(st["argv"], json!(["fetch", "good"]));

    let (bad, h) = wrapped(&f, &["fetch", "bad"]);
    h.join().unwrap();
    let st = tasks::status(&root(&f), &bad).unwrap();
    assert_eq!(st["state"], "failed", "{st}");
    assert_eq!(st["exit_code"], 1);
    assert_eq!(st["result"], Value::Null);
    assert_eq!(st["stdout_tail"], "half a line\n");
    assert_eq!(st["stderr_tail"], "no such dataset\n");

    // Two tasks started in the same second get distinct ids; the list is newest first.
    assert_ne!(good, bad);
    let l = tasks::list(&root(&f)).unwrap();
    let ids: Vec<&str> = l["tasks"].as_array().unwrap().iter().map(|t| t["task_id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&good.as_str()) && ids.contains(&bad.as_str()));
    let nothing = tasks::cancel(&root(&f), &good, Duration::from_secs(1)).unwrap();
    assert_eq!(nothing["cancel"], "nothing to cancel: the task is finished");
}

#[test]
fn cancel_ends_a_running_task_and_records_the_signal() {
    let f = fixture("exec sleep 60\n");
    let (id, h) = wrapped(&f, &["fetch", "slow"]);
    let t0 = Instant::now();
    while tasks::status(&root(&f), &id).unwrap()["state"] != "running" {
        assert!(t0.elapsed() < Duration::from_secs(10), "never running");
        std::thread::sleep(Duration::from_millis(50));
    }
    let st = tasks::cancel(&root(&f), &id, Duration::from_secs(5)).unwrap();
    h.join().unwrap();
    assert_eq!(st["state"], "failed", "{st}");
    assert_eq!(st["signal"], libc::SIGTERM);
    assert_eq!(st["cancel"]["signals"], json!(["SIGTERM"]));
    assert!(t0.elapsed() < Duration::from_secs(20));
}

#[test]
fn a_task_whose_wrapper_is_gone_without_a_record_is_lost() {
    let f = fixture("");
    let (id, dir) = tasks::create(&root(&f), "fetch", "x", &["fetch".to_string()], chrono::Utc::now()).unwrap();
    // Within the start grace, no wrapper yet means starting.
    assert_eq!(tasks::status(&root(&f), &id).unwrap()["state"], "starting");
    let mut gone = std::process::Command::new("true").spawn().unwrap();
    let pid = gone.id();
    gone.wait().unwrap();
    std::fs::write(dir.join("wrapper.json"), format!("{{\"pid\": {pid}, \"ticks\": 1}}")).unwrap();
    std::fs::write(dir.join("wrapper.log"), "error: no pipeline/bench.toml\n").unwrap();
    let st = tasks::status(&root(&f), &id).unwrap();
    assert_eq!(st["state"], "lost", "{st}");
    assert_eq!(st["wrapper_log"], "error: no pipeline/bench.toml\n");
    assert_eq!(tasks::cancel(&root(&f), &id, Duration::ZERO).unwrap()["cancel"], "nothing to cancel: the task is lost");
}

#[test]
fn task_ids_are_checked_and_unknown_ones_are_errors() {
    let f = fixture("");
    std::fs::create_dir_all(root(&f)).unwrap();
    for bad in ["../x", "", "a/b", "-x"] {
        assert!(tasks::status(&root(&f), bad).is_err(), "{bad:?}");
        assert!(tasks::cancel(&root(&f), bad, Duration::ZERO).is_err(), "{bad:?}");
    }
    let e = tasks::status(&root(&f), "20261209T000000Z-fetch-x").unwrap_err();
    assert!(format!("{e:#}").contains("no task"), "{e:#}");
    // Through the server: an unknown task is a tool error, not a protocol error.
    let r = call(&mut f.server(true), "synaptext_task_status", json!({"task_id": "nope"}));
    assert_eq!(r["isError"], true);
    assert_eq!(tasks::list(&root(&f)).unwrap()["tasks"], json!([]));
}

#[test]
fn without_a_runs_directory_task_tools_say_why() {
    let f = fixture("");
    let mut ctx = f.ctx(true);
    ctx.tasks_root = Err("SYNAPTEXT_RUNS is not set".into());
    let r = tools::call(&ctx, "synaptext_task_list", &args(json!({})), true, &mut || false).unwrap();
    assert_eq!(r["isError"], true);
    assert!(texts(&r).contains("SYNAPTEXT_RUNS is not set"), "{}", texts(&r));
}
