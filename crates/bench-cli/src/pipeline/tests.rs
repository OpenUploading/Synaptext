//! Planner and scheduler tests, with fake commands (`sh -c`) and a throwaway repository.

use super::exec::{self, CardPool, Job, Options, Outcome};
use super::*;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

/// A throwaway repository with three experiments (one card, CPU only, two cards) and a workspace.
struct T {
    _t: tempfile::TempDir,
    cfg: Config,
    runs: PathBuf,
    scratch: PathBuf,
}

fn setup() -> T {
    let t = tempfile::tempdir().unwrap();
    let repo = t.path().join("repo");
    let root = t.path().join("root");
    std::fs::create_dir_all(repo.join("pipeline")).unwrap();
    std::fs::create_dir_all(root.join("runs")).unwrap();
    std::fs::create_dir_all(t.path().join("scratch")).unwrap();
    std::fs::write(
        repo.join("pipeline/bench.toml"),
        "[cpu]\nbudget_cores = 8\nthreads_per_proc = 2\ncores_per_proc = 2\nnice = 10\n\
         [gpu]\nreservations = \"/dev/null\"\nidle_mib = 1000\napproved = [0, 1]\nnote_tag = \"t\"\n\
         [disk]\nmin_free_gb = 0\n[fetch]\njobs = 1\nretries = 0\nconnect_timeout_s = 1\nread_timeout_s = 1\n",
    )
    .unwrap();
    let exp = |id: &str, gpus: u32, args: &str| {
        format!(
            "[[experiment]]\nid = \"{id}\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"test\"\nenv = \"core\"\nmodule = \"m\"\n\
             args = {args}\nprocs = 1\ngpus = {gpus}\nstatus = \"ready\"\n"
        )
    };
    std::fs::write(
        repo.join("pipeline/experiments.toml"),
        [exp("E-gpu", 1, r#"["--jobs", "1"]"#), exp("E-cpu", 0, "[]"), exp("E-two", 2, "[]")].concat(),
    )
    .unwrap();
    let paths = Paths::for_tests(repo, root.clone());
    let cfg = Config::load(&paths).unwrap();
    T { cfg, runs: root.join("runs"), scratch: t.path().join("scratch"), _t: t }
}

fn pipe(s: &str) -> Pipeline {
    toml::from_str(s).unwrap()
}

fn errors_of(t: &T, s: &str) -> String {
    pipe(s).validate(&t.cfg).join("\n")
}

fn names(p: &Pipeline, order: &[usize]) -> Vec<String> {
    order.iter().map(|&i| p.stages[i].name.clone()).collect()
}

#[test]
fn a_cycle_is_an_error_and_names_its_stages() {
    let t = setup();
    let s = r#"
        [[stage]]
        name = "a"
        needs = ["c"]
        command = ["true"]
        [[stage]]
        name = "b"
        needs = ["a"]
        command = ["true"]
        [[stage]]
        name = "c"
        needs = ["b"]
        command = ["true"]
        [[stage]]
        name = "d"
        command = ["true"]
    "#;
    let e = errors_of(&t, s);
    assert!(e.contains("cycle through: a, b, c"), "{e}");
    assert!(pipe(s).topo_order().is_err());
}

#[test]
fn unknown_self_and_duplicate_needs_are_errors() {
    let t = setup();
    let e = errors_of(
        &t,
        r#"
        [[stage]]
        name = "a"
        needs = ["nope", "a"]
        command = ["true"]
        [[stage]]
        name = "b"
        needs = ["a", "a"]
        command = ["true"]
        [[stage]]
        name = "b"
        command = ["true"]
    "#,
    );
    assert!(e.contains("stage a: needs unknown stage \"nope\""), "{e}");
    assert!(e.contains("stage a: needs itself"), "{e}");
    assert!(e.contains("stage b: needs \"a\" twice"), "{e}");
    assert!(e.contains("stage \"b\" is defined twice"), "{e}");
}

#[test]
fn dependency_order_keeps_declaration_order_among_ready_stages() {
    let p = pipe(
        r#"
        [[stage]]
        name = "agg"
        needs = ["s2", "s1"]
        command = ["true"]
        [[stage]]
        name = "s2"
        needs = ["prep"]
        command = ["true"]
        [[stage]]
        name = "s1"
        needs = ["prep"]
        command = ["true"]
        [[stage]]
        name = "prep"
        command = ["true"]
    "#,
    );
    assert_eq!(names(&p, &p.topo_order().unwrap()), ["prep", "s2", "s1", "agg"]);
}

#[test]
fn stage_kinds_cards_and_placeholders_are_checked() {
    let t = setup();
    let e = errors_of(
        &t,
        r#"
        [[stage]]
        name = "../x"
        command = ["true"]
        [[stage]]
        name = "both"
        experiment = "E-gpu"
        command = ["true"]
        [[stage]]
        name = "neither"
        [[stage]]
        name = "nosuch"
        experiment = "E-none"
        [[stage]]
        name = "two"
        experiment = "E-two"
        [[stage]]
        name = "mismatch"
        experiment = "E-cpu"
        gpu = true
        [[stage]]
        name = "cardless"
        gpu = true
        command = ["true"]
        [[stage]]
        name = "cpu-gpu"
        command = ["echo", "{gpu}"]
        [[stage]]
        name = "exp-gpu"
        experiment = "E-gpu"
        args = ["--card", "{gpu}"]
        [[stage]]
        name = "ids"
        command = ["echo", "{run_id:R9}", "{bogus}", "{repo"]
        [[stage]]
        name = "cmdargs"
        command = ["true"]
        args = ["x"]
    "#,
    );
    for want in [
        "stage name \"../x\"",
        "stage both: give exactly one of `experiment` and `command`",
        "stage neither: give exactly one",
        "stage nosuch: no experiment \"E-none\"",
        "stage two: E-two needs 2 cards; a stage takes one",
        "stage mismatch: gpu = true, but E-cpu has gpus = 0",
        "stage cardless: gpu = true, but the command never receives its card",
        "stage cpu-gpu: {gpu} in a stage that takes no card",
        "stage exp-gpu: {gpu} in an experiment stage",
        "stage ids: {run_id:R9}: no [[run_id]] named R9",
        "unknown placeholder {bogus}",
        "unclosed '{'",
        "stage cmdargs: `args` and `procs` belong to experiment stages",
    ] {
        assert!(e.contains(want), "missing {want:?} in:\n{e}");
    }
    // A valid GPU command stage and an experiment stage whose card follows the experiment.
    let ok = r#"
        [[stage]]
        name = "fit"
        gpu = true
        command = ["fit.sh", "--card={gpu}"]
        [[stage]]
        name = "train"
        experiment = "E-gpu"
        [[stage]]
        name = "agg"
        experiment = "E-cpu"
    "#;
    assert_eq!(errors_of(&t, ok), "");
    let p = pipe(ok);
    assert_eq!((p.gpu(&t.cfg, 0), p.gpu(&t.cfg, 1), p.gpu(&t.cfg, 2)), (true, true, false));
}

fn ctx(gpu: Option<u32>) -> Ctx {
    Ctx {
        repo: "/r".into(),
        bench_root: Some("/b".into()),
        run_ids: BTreeMap::from([("R1".into(), "20261208T000000Z-x".into())]),
        gpu,
        vars: BTreeMap::from([("EXTRA".into(), "  --grad-ckpt   --x ".into()), ("PEAK".into(), "4096".into())]),
    }
}

#[test]
fn placeholders_expand() {
    let c = ctx(Some(3));
    let x = |s: &str| c.expand(s).unwrap();
    assert_eq!(x("{repo}/families/run.sh"), "/r/families/run.sh");
    assert_eq!(x("{core_python}"), "/b/envs/core/bin/python");
    assert_eq!(x("{python:tang2023}"), "/b/envs/tang2023/bin/python");
    assert_eq!(x("--resume={run_id:R1}"), "--resume=20261208T000000Z-x");
    assert_eq!(x("--card={gpu}"), "--card=3");
    assert_eq!(x("{env:PEAK}"), "4096");
    assert_eq!(x("{env:UNSET_VARIABLE}"), "");
    assert_eq!(x("plain"), "plain");
    assert!(c.expand("{run_id:R2}").is_err());
    assert!(c.expand("{foo}").is_err());
    assert!(c.expand("{gpu").is_err());
    assert_eq!(ctx(None).expand("{gpu}").unwrap(), "<card>");
    let no_root = Ctx { bench_root: None, ..ctx(None) };
    assert!(no_root.expand("{core_python}").is_err());
}

#[test]
fn procs_on_an_experiment_without_jobs_is_an_error_before_any_node() {
    // job dreamy_needle_y8zsmy3vbw: the node was the first to say this, after its whole setup
    let t = setup();
    let e = errors_of(&t, "[[stage]]\nname = \"cpu\"\nexperiment = \"E-cpu\"\nprocs = 1\n");
    assert!(e.contains("E-cpu passes no --jobs in its args, so --procs cannot resize it"), "{e}");
    assert_eq!(errors_of(&t, "[[stage]]\nname = \"cpu\"\nexperiment = \"E-cpu\"\n"), "");
    assert_eq!(errors_of(&t, "[[stage]]\nname = \"g\"\nexperiment = \"E-gpu\"\nprocs = 1\n"), "");
}

#[test]
fn launches_of_experiment_and_command_stages() {
    let t = setup();
    let p = pipe(
        r#"
        [[run_id]]
        name = "R1"
        file = "f"
        tag = "x"
        [[stage]]
        name = "seed"
        experiment = "E-gpu"
        procs = 1
        args = ["--resume", "{run_id:R1}"]
        extra_args_env = "EXTRA"
        [[stage]]
        name = "agg"
        env = { PEAK_MIB = "{env:PEAK}" }
        command = ["{core_python}", "-m", "agg", "--resume", "{run_id:R1}"]
        [[stage]]
        name = "cpu"
        experiment = "E-cpu"
    "#,
    );
    assert_eq!(p.validate(&t.cfg), Vec::<String>::new());
    let l = p.launch(&t.cfg, 0, &ctx(Some(3)), Path::new("/bin/synaptext")).unwrap();
    assert_eq!(
        l.argv,
        [
            "/bin/synaptext",
            "--repo",
            "/r",
            "run",
            "E-gpu",
            "--gpu",
            "3",
            "--procs",
            "1",
            "--foreground",
            "--",
            "--resume",
            "20261208T000000Z-x",
            "--grad-ckpt",
            "--x"
        ]
    );
    assert!(l.env_remove.is_empty() && l.env.is_empty());
    let l = p.launch(&t.cfg, 1, &ctx(None), Path::new("/bin/synaptext")).unwrap();
    assert_eq!(l.argv, ["/b/envs/core/bin/python", "-m", "agg", "--resume", "20261208T000000Z-x"]);
    assert_eq!(l.env, [("PEAK_MIB".to_string(), "4096".to_string())]);
    assert_eq!(l.env_remove, crate::pipeline::COMMAND_ENV_REMOVE);
    assert!(l.env_remove.iter().any(|k| k == "SYNAPTEXT_JOB_ID") && l.env_remove.iter().any(|k| k == "BENCH_JOB_ID"));
    let l = p.launch(&t.cfg, 2, &ctx(None), Path::new("bench")).unwrap();
    assert_eq!(l.argv, ["bench", "--repo", "/r", "run", "E-cpu", "--foreground"]);
}

#[test]
fn run_ids_are_created_once_shared_per_file_and_read_back() {
    let t = setup();
    let p = pipe(
        r#"
        [[run_id]]
        name = "R3"
        file = "zuco_run_ids"
        tag = "e23"
        [[run_id]]
        name = "R4"
        file = "zuco_run_ids"
        tag = "e24"
        [[run_id]]
        name = "R5"
        file = "zuco_run_ids"
        tag = "e25"
        [[run_id]]
        name = "R43"
        file = "e43_run_id"
        tag = "megxl"
        [[stage]]
        name = "a"
        command = ["true"]
    "#,
    );
    let dir = t.runs.join(STATE_DIR);
    let t1 = chrono::DateTime::parse_from_rfc3339("2026-12-08T10:11:12Z").unwrap().with_timezone(&Utc);
    let t2 = chrono::DateTime::parse_from_rfc3339("2026-12-09T00:00:00Z").unwrap().with_timezone(&Utc);
    let want = |n: &str| BTreeSet::from([n.to_string()]);
    // A plan (no create) shows a new id and writes nothing.
    let shown = p.resolve_run_ids(&want("R4"), &dir, t1, false).unwrap();
    assert_eq!(shown["R4"], "<new: 20261208T101112Z-e24>");
    assert!(!dir.join("zuco_run_ids").exists());
    // Created: every id of the file, one timestamp, in the format the step scripts source.
    let got = p.resolve_run_ids(&want("R4"), &dir, t1, true).unwrap();
    assert_eq!(got["R4"], "20261208T101112Z-e24");
    assert_eq!(
        std::fs::read_to_string(dir.join("zuco_run_ids")).unwrap(),
        "R3=20261208T101112Z-e23 R4=20261208T101112Z-e24 R5=20261208T101112Z-e25\n"
    );
    // Kept: a later attempt reads the same ids.
    let again = p.resolve_run_ids(&BTreeSet::from(["R3".into(), "R5".into()]), &dir, t2, true).unwrap();
    assert_eq!((again["R3"].as_str(), again["R5"].as_str()), ("20261208T101112Z-e23", "20261208T101112Z-e25"));
    // A file an old step script wrote is read as it is.
    std::fs::write(dir.join("e43_run_id"), "R43=20261201T000000Z-megxl\n").unwrap();
    assert_eq!(p.resolve_run_ids(&want("R43"), &dir, t2, true).unwrap()["R43"], "20261201T000000Z-megxl");
    // A file that does not set the id is never overwritten.
    std::fs::write(dir.join("e43_run_id"), "OTHER=1\n").unwrap();
    assert!(p.resolve_run_ids(&want("R43"), &dir, t2, true).is_err());
    assert_eq!(std::fs::read_to_string(dir.join("e43_run_id")).unwrap(), "OTHER=1\n");
}

const SEEDS: &str = r#"
    [[stage]]
    name = "prep"
    command = ["true"]
    [[stage]]
    name = "seed1"
    needs = ["prep"]
    command = ["true"]
    [[stage]]
    name = "seed2"
    needs = ["prep"]
    command = ["true"]
    [[stage]]
    name = "agg"
    needs = ["seed1", "seed2"]
    command = ["true"]
"#;

#[test]
fn marked_stages_are_skipped_and_a_finished_aggregate_makes_its_inputs_unneeded() {
    let p = pipe(SEEDS);
    let all = vec![true; 4];
    let fates = |marked: &[&str]| p.fates(&all, |n| marked.contains(&n)).unwrap();
    assert_eq!(fates(&[]), [Fate::Run; 4]);
    assert_eq!(fates(&["prep", "seed1"]), [Fate::Done, Fate::Done, Fate::Run, Fate::Run]);
    assert_eq!(fates(&["agg"]), [Fate::NotNeeded, Fate::NotNeeded, Fate::NotNeeded, Fate::Done]);
    assert_eq!(fates(&["seed1", "seed2"]), [Fate::NotNeeded, Fate::Done, Fate::Done, Fate::Run]);
}

#[test]
fn selection_drops_stages_and_their_needs() {
    let t = setup();
    let s = r#"
        [select]
        env = "PICK"
        default = ["A", "B"]
        [[stage]]
        name = "a"
        select = "A"
        command = ["true"]
        [[stage]]
        name = "b"
        select = "B"
        command = ["true"]
        [[stage]]
        name = "rec-a"
        select = "A"
        needs = ["a", "b"]
        command = ["true"]
        [[stage]]
        name = "rec-b"
        select = "B"
        needs = ["a", "b", "rec-a"]
        command = ["true"]
    "#;
    assert_eq!(errors_of(&t, s), "");
    let p = pipe(s);
    assert_eq!(p.selection(None).unwrap(), [true; 4]);
    assert_eq!(p.selection(Some("  ")).unwrap(), [true; 4]);
    let only_b = p.selection(Some("B")).unwrap();
    assert_eq!(only_b, [false, true, false, true]);
    let f = p.fates(&only_b, |_| false).unwrap();
    assert_eq!(f, [Fate::NotSelected, Fate::Run, Fate::NotSelected, Fate::Run]);
    let e = p.selection(Some("B C")).unwrap_err().to_string();
    assert!(e.contains("PICK names \"C\""), "{e}");
    let bad = errors_of(&t, &s.replace("default = [\"A\", \"B\"]", "default = [\"A\", \"Z\"]"));
    assert!(bad.contains("[select] default names \"Z\""), "{bad}");
    let no_table = errors_of(&t, &s.replace("[select]\n        env = \"PICK\"\n        default = [\"A\", \"B\"]", ""));
    assert!(no_table.contains("no [select] table"), "{no_table}");
}

#[test]
fn card_pool_never_hands_out_a_busy_card_and_staggers_first_use() {
    let mut pool = CardPool::new(vec![4, 5, 6], Duration::from_secs(30));
    let s = Duration::from_secs;
    assert_eq!(pool.take(s(0), &[]), Some(4));
    assert_eq!(pool.take(s(0), &[]), None); // 5 opens at 30 s
    assert_eq!(pool.take(s(30), &[]), Some(5));
    assert_eq!(pool.take(s(59), &[]), None);
    pool.release(4);
    assert_eq!(pool.take(s(60), &[6]), Some(6)); // the preferred card, when it is free and open
    assert_eq!(pool.take(s(60), &[5]), Some(4)); // 5 is busy: the first free one
    assert_eq!(pool.take(s(600), &[]), None);
    pool.release(5);
    assert_eq!(pool.take(s(600), &[]), Some(5));
}

fn sh_job<'a>(name: &str, needs: &[usize], gpu: bool, script: &str) -> Job<'a> {
    let script = script.to_string();
    Job {
        name: name.into(),
        needs: needs.to_vec(),
        gpu,
        start_delay: Duration::ZERO,
        launch: Box::new(move |card| {
            let s = script.replace("{gpu}", &card.map_or(String::new(), |c| c.to_string()));
            Ok(Launch { argv: vec!["sh".into(), "-c".into(), s], env: Vec::new(), env_remove: Vec::new() })
        }),
    }
}

fn opts(t: &T, cards: Vec<u32>) -> Options {
    Options {
        cwd: t.scratch.clone(),
        runs: t.runs.clone(),
        cards,
        card_stagger: Duration::ZERO,
        poll: Duration::from_millis(20),
    }
}

#[test]
fn a_failure_skips_its_dependents_while_independent_stages_finish() {
    let t = setup();
    let d = t.scratch.display().to_string();
    let jobs = vec![
        sh_job("a", &[], false, "echo a"),
        sh_job("b", &[0], false, "exit 3"),
        sh_job("c", &[1], false, &format!("touch {d}/c-ran")),
        sh_job("d", &[2], false, &format!("touch {d}/d-ran")),
        sh_job("e", &[], false, &format!("sleep 0.3; touch {d}/e-ran")),
    ];
    let out = exec::execute(&jobs, &opts(&t, vec![]), &AtomicUsize::new(0));
    assert!(matches!(out[0], Outcome::Ok { card: None, .. }), "{out:?}");
    assert_eq!(out[1], Outcome::Failed("exit 3".into()));
    assert!(matches!(&out[2], Outcome::Skipped(w) if w.contains("needs b")), "{out:?}");
    assert!(matches!(&out[3], Outcome::Skipped(w) if w.contains("needs c")), "{out:?}");
    assert!(matches!(out[4], Outcome::Ok { .. }), "{out:?}");
    assert!(!t.scratch.join("c-ran").exists() && !t.scratch.join("d-ran").exists());
    assert!(t.scratch.join("e-ran").exists());
    // Markers: only stages that exited 0, in the file az_stage writes.
    for (n, want) in [("a", true), ("b", false), ("c", false), ("d", false), ("e", true)] {
        assert_eq!(marker(&t.runs, n).is_file(), want, "{n}");
    }
    assert_eq!(marker(&t.runs, "a"), t.runs.join("_azure/a.done"));
    let stamp = std::fs::read_to_string(marker(&t.runs, "a")).unwrap();
    assert!(stamp.trim_end().ends_with('Z') && stamp.len() == "2026-12-08T10:00:00Z\n".len(), "{stamp:?}");
}

#[test]
fn every_card_is_held_by_one_stage_at_a_time() {
    let t = setup();
    let d = t.scratch.display().to_string();
    // mkdir fails if the directory exists: a double-booked card makes a stage fail.
    let script = format!("mkdir {d}/card{{gpu}} || exit 9; echo {{gpu}} >> {d}/used; sleep 0.2; rmdir {d}/card{{gpu}}");
    let jobs: Vec<Job> = (0..6).map(|k| sh_job(&format!("g{k}"), &[], true, &script)).collect();
    let out = exec::execute(&jobs, &opts(&t, vec![5, 7]), &AtomicUsize::new(0));
    for o in &out {
        assert!(matches!(o, Outcome::Ok { card: Some(5 | 7), .. }), "{out:?}");
    }
    let used = std::fs::read_to_string(t.scratch.join("used")).unwrap();
    assert!(used.lines().any(|l| l == "5") && used.lines().any(|l| l == "7"), "{used}");
    assert_eq!(used.lines().count(), 6);
}

#[test]
fn a_chain_of_gpu_stages_keeps_its_card() {
    let t = setup();
    let jobs = vec![
        sh_job("s2-a", &[], true, "sleep 0.1"),
        sh_job("s3-a", &[], true, "sleep 0.3"),
        sh_job("s2-b", &[0], true, "sleep 0.3"),
        sh_job("s3-b", &[1], true, "true"),
    ];
    let out = exec::execute(&jobs, &opts(&t, vec![0, 1, 2]), &AtomicUsize::new(0));
    let card = |i: usize| match out[i] {
        Outcome::Ok { card, .. } => card,
        _ => panic!("{out:?}"),
    };
    assert_eq!((card(0), card(1)), (Some(0), Some(1)));
    assert_eq!((card(2), card(3)), (Some(0), Some(1)));
}

#[test]
fn a_stop_signal_is_forwarded_and_nothing_interrupted_is_marked() {
    let t = setup();
    let d = t.scratch.display().to_string();
    let jobs = vec![
        sh_job(
            "long",
            &[],
            false,
            &format!("trap 'echo term > {d}/got-term; exit 0' TERM; touch {d}/started; while :; do sleep 0.05; done"),
        ),
        sh_job("after", &[0], false, &format!("touch {d}/after-ran")),
    ];
    let stop = AtomicUsize::new(0);
    let out = std::thread::scope(|sc| {
        sc.spawn(|| {
            let t0 = std::time::Instant::now();
            while !t.scratch.join("started").exists() && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(10));
            }
            stop.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        exec::execute(&jobs, &opts(&t, vec![]), &stop)
    });
    assert_eq!(out, [Outcome::Interrupted, Outcome::NotStarted]);
    assert!(t.scratch.join("got-term").exists());
    assert!(!t.scratch.join("after-ran").exists());
    assert!(!marker(&t.runs, "long").exists(), "a stage that exited 0 after the stop signal must not be marked");
}

#[test]
fn a_stage_that_cannot_start_fails_and_releases_its_card() {
    let t = setup();
    let jobs = vec![
        Job {
            name: "broken".into(),
            needs: vec![],
            gpu: true,
            start_delay: Duration::ZERO,
            launch: Box::new(|_| {
                Ok(Launch { argv: vec!["/no/such/program".into()], env: Vec::new(), env_remove: Vec::new() })
            }),
        },
        sh_job("next", &[0], false, "true"),
        sh_job("other", &[], true, "true"),
    ];
    let out = exec::execute(&jobs, &opts(&t, vec![0]), &AtomicUsize::new(0));
    assert!(matches!(&out[0], Outcome::Failed(w) if w.contains("could not start")), "{out:?}");
    assert!(matches!(out[1], Outcome::Skipped(_)), "{out:?}");
    assert!(matches!(out[2], Outcome::Ok { card: Some(0), .. }), "{out:?}");
}

#[test]
fn recent_logs_and_tail() {
    let t = setup();
    let deep = t.runs.join("fam/method/run1");
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(deep.join("log"), (1..=50).map(|i| format!("line {i}\n")).collect::<String>()).unwrap();
    std::fs::write(deep.join("train.log"), "x\n").unwrap();
    std::fs::write(deep.join("notes.txt"), "not a log\n").unwrap();
    let found = exec::recent_logs(&t.runs, Duration::from_secs(120), 4);
    assert_eq!(found.len(), 2, "{found:?}");
    let last = exec::tail(&deep.join("log"), 40);
    assert_eq!((last.len(), last[0].as_str(), last[39].as_str()), (40, "line 11", "line 50"));
}

/// The pipelines in this repository validate against its experiments, and plan the stages the step scripts ran.
#[test]
fn shipped_pipelines_are_valid_and_plan_as_the_step_scripts_did() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tmp = tempfile::tempdir().unwrap();
    let paths = Paths::for_tests(repo.clone(), tmp.path().to_path_buf());
    let cfg = Config::load(&paths).unwrap();
    let (n, errs) = check_all(&paths, &cfg);
    assert!(errs.is_empty(), "{errs:#?}");
    assert!(n >= 5, "{n} pipelines");
    let load = |name: &str| Pipeline::load(&repo.join(PIPELINES_DIR).join(format!("{name}.toml"))).unwrap();
    let run_names = |p: &Pipeline, sel: Option<&str>| {
        let f = p.fates(&p.selection(sel).unwrap(), |_| false).unwrap();
        let order = p.topo_order().unwrap();
        order.into_iter().filter(|&i| f[i] == Fate::Run).map(|i| p.stages[i].name.clone()).collect::<Vec<_>>()
    };

    let megxl = load("megxl");
    assert_eq!(run_names(&megxl, None), ["e43-prepare", "e43-seed42", "e43-seed43", "e43-seed44", "e43"]);
    let libri = load("libribrain");
    assert_eq!(run_names(&libri, None), ["e42-seed0", "e42-seed1", "e42-seed2", "e42"]);
    let bm = load("brainmagick");
    assert_eq!(run_names(&bm, None), ["e44-prepare", "e44-seed2036", "e44-seed2037", "e44-seed2038", "e44"]);

    let zuco = load("zuco");
    let all = run_names(&zuco, None);
    assert_eq!(all.len(), 18);
    // The queue order of azure_zuco.sh: T5 jobs first, then E2.3 / BART / Wang per seed; then the records in order.
    assert_eq!(&all[..3], ["zuco-e24-t5-312", "zuco-e25-t5-312", "zuco-e24-t5-1312"]);
    assert_eq!(&all[6..9], ["zuco-e23-312", "zuco-e24-bart-312", "zuco-e25-wang-312"]);
    assert_eq!(&all[15..], ["zuco-e23-record", "zuco-e24-record", "zuco-e25-record"]);
    let e24 = run_names(&zuco, Some("E2.4"));
    assert_eq!(
        e24,
        [
            "zuco-e24-t5-312",
            "zuco-e24-t5-1312",
            "zuco-e24-t5-2312",
            "zuco-e24-bart-312",
            "zuco-e24-bart-1312",
            "zuco-e24-bart-2312",
            "zuco-e24-record"
        ]
    );
    assert!(zuco
        .stages
        .iter()
        .filter(|s| s.experiment.is_some())
        .all(|s| zuco.gpu(&cfg, zuco.index()[s.name.as_str()])));

    // Five stages per subject, and patch 0006's tests (tests/test_semantic_fmri_ridge_gpu.py) on a card of their own
    // whatever the subjects: no needs, nothing needs them, the card handed to the tests as SEMDEC_TEST_GPU.
    let e53 = load("e53");
    let s2s3 = run_names(&e53, None);
    assert_eq!(s2s3.len(), 11);
    assert_eq!(s2s3[0], "e53-ridge-gpu-test");
    assert!(s2s3[1..].iter().all(|n| n.starts_with("e53-s2-") || n.starts_with("e53-s3-")), "{s2s3:?}");
    let s1 = run_names(&e53, Some("S1"));
    assert_eq!(s1.len(), 6);
    assert!(s1[0] == "e53-ridge-gpu-test" && s1[1..].iter().all(|n| n.starts_with("e53-s1-")), "{s1:?}");
    let test = e53.stages.iter().find(|s| s.name == "e53-ridge-gpu-test").unwrap();
    assert!(test.gpu == Some(true) && test.needs.is_empty() && test.select.is_none());
    assert_eq!(test.env.get("SEMDEC_TEST_GPU").map(String::as_str), Some("{gpu}"));
    assert!(e53.stages.iter().all(|s| !s.needs.contains(&test.name)));

    // azure_e54_e55.sh's stages: per subject E5.4 on CPU; per control decode then evaluate on one card; the record
    // after both evaluates, on CPU. E5.4 and E5.5 do not depend on each other.
    let e5x = load("e54_e55");
    assert_eq!(run_names(&e5x, None).len(), 12);
    let s2 = run_names(&e5x, Some("S2"));
    let at = |n: &str| s2.iter().position(|x| x == n).unwrap_or_else(|| panic!("{n} not in {s2:?}"));
    assert_eq!(s2.len(), 6, "{s2:?}");
    for c in ["shuffle", "substitute"] {
        assert!(at(&format!("e55-s2-{c}-decode")) < at(&format!("e55-s2-{c}-evaluate")), "{s2:?}");
        assert!(at(&format!("e55-s2-{c}-evaluate")) < at("e55-s2-record"), "{s2:?}");
    }
    let ix = e5x.index();
    let gpu = |n: &str| e5x.gpu(&cfg, ix[n]);
    assert!(!gpu("e54-s2") && !gpu("e55-s2-record"));
    assert!(["shuffle", "substitute"]
        .iter()
        .all(|c| gpu(&format!("e55-s2-{c}-decode")) && gpu(&format!("e55-s2-{c}-evaluate"))));
    assert!(e5x.stages[ix["e54-s2"]].needs.is_empty());
    // E5X_ONLY=e54: E5.4 alone, under the same marker names.
    let e54 = load("e54");
    assert_eq!(run_names(&e54, Some("S2")), ["e54-s2"]);
    assert_eq!(run_names(&e54, None), ["e54-s2", "e54-s3"]);
    // E5X_ONLY=e55-seeds: E5.5's exploratory seeds 1-3, per seed and control decode then evaluate on one card, one
    // record per seed on CPU; seed 0's markers (e55-<id>-<control>-...) are not among its stages.
    let seeds = load("e55_seeds");
    assert_eq!(run_names(&seeds, None).len(), 30);
    let s2 = run_names(&seeds, Some("S2"));
    let at = |n: &str| s2.iter().position(|x| x == n).unwrap_or_else(|| panic!("{n} not in {s2:?}"));
    assert_eq!(s2.len(), 15, "{s2:?}");
    let ix = seeds.index();
    for k in 1..=3 {
        let rec = format!("e55-s2-seed{k}-record");
        assert!(!seeds.gpu(&cfg, ix[rec.as_str()]));
        for c in ["shuffle", "substitute"] {
            let (dec, ev) = (format!("e55-s2-seed{k}-{c}-decode"), format!("e55-s2-seed{k}-{c}-evaluate"));
            assert!(at(&dec) < at(&ev) && at(&ev) < at(&rec), "{s2:?}");
            assert!(seeds.gpu(&cfg, ix[dec.as_str()]) && seeds.gpu(&cfg, ix[ev.as_str()]));
        }
    }
    // Every stage (decode, evaluate and record, both subjects) carries exactly one `--seed`, its own: run_controls.py
    // defaults to seed 0, so a stage without it would write into the pre-registered run's dirs.
    for s in &seeds.stages {
        let k = s.name.split("-seed").nth(1).and_then(|r| r.split('-').next()).unwrap_or_default();
        assert!(["1", "2", "3"].contains(&k), "{}", s.name);
        let cmd = s.command.as_deref().unwrap();
        let given: Vec<&str> = cmd.windows(2).filter(|w| w[0] == "--seed").map(|w| w[1].as_str()).collect();
        assert_eq!(given, [k], "{}: {cmd:?}", s.name);
    }
    assert!(seeds.stages.iter().all(|s| !e5x.index().contains_key(s.name.as_str())));
    // E5X_ONLY=e55-s1: S1 on the E5.6 S1 models. The uncontrolled decode -> evaluate first; E5.4 and every
    // record after it; seeds 0-3 per control decode -> evaluate on a card. No stage fits a model.
    let s1 = load("e55_s1");
    let all = run_names(&s1, None);
    assert_eq!(all.len(), 23, "{all:?}");
    assert_eq!(run_names(&s1, Some("S1")), all);
    assert_eq!(&all[..2], ["e55-s1-uncontrolled-decode", "e55-s1-uncontrolled-evaluate"]);
    let ix = s1.index();
    let needs = |n: &str| s1.stages[ix[n]].needs.clone();
    assert_eq!(needs("e54-s1"), ["e55-s1-uncontrolled-evaluate"]);
    assert!(!s1.gpu(&cfg, ix["e54-s1"]));
    for tag in ["", "-seed1", "-seed2", "-seed3"] {
        let rec = format!("e55-s1{tag}-record");
        assert!(!s1.gpu(&cfg, ix[rec.as_str()]));
        assert!(needs(&rec).iter().any(|n| n == "e55-s1-uncontrolled-evaluate"), "{rec}");
        for c in ["shuffle", "substitute"] {
            let (dec, ev) = (format!("e55-s1{tag}-{c}-decode"), format!("e55-s1{tag}-{c}-evaluate"));
            assert_eq!(needs(&ev), std::slice::from_ref(&dec));
            assert!(needs(&rec).contains(&ev), "{rec}");
            assert!(s1.gpu(&cfg, ix[dec.as_str()]) && s1.gpu(&cfg, ix[ev.as_str()]));
        }
        // Seed 0 is run_controls.py's default (no --seed), the pre-registered run; seed k carries --seed k alone.
        let want: Vec<&str> = tag.strip_prefix("-seed").into_iter().collect();
        for s in s1.stages.iter().filter(|s| s.name.starts_with(&format!("e55-s1{tag}-"))) {
            let rest = &s.name[format!("e55-s1{tag}-").len()..];
            if tag.is_empty() && (rest.starts_with("seed") || rest.starts_with("uncontrolled")) {
                continue;
            }
            let cmd = s.command.as_deref().unwrap();
            let given: Vec<&str> = cmd.windows(2).filter(|w| w[0] == "--seed").map(|w| w[1].as_str()).collect();
            assert_eq!(given, want, "{}: {cmd:?}", s.name);
        }
    }
    // Seed 0's stage names are e54_e55.toml's S1 ones, so the markers mean the same run.
    for n in run_names(&e5x, Some("S1")) {
        assert!(ix.contains_key(n.as_str()), "{n} not in e55_s1");
    }
    assert!(s1.stages.iter().all(|s| s.command.as_deref().unwrap().iter().all(|a| !a.contains("run_models"))));
    // Every E5.5 record stage names the experiment whose models decoded, once: S1's on Azure are E5.6's.
    for (p, stages, want) in [
        (&e5x, 3, [("-s1-", "E5.2"), ("-s2-", "E5.3"), ("-s3-", "E5.3")]),
        (&seeds, 6, [("-s1-", ""), ("-s2-", "E5.3"), ("-s3-", "E5.3")]),
        (&s1, 4, [("-s1-", "E5.6"), ("-s2-", ""), ("-s3-", "")]),
    ] {
        let records: Vec<_> =
            p.stages.iter().filter(|s| s.name.starts_with("e55-") && s.name.ends_with("-record")).collect();
        assert_eq!(records.len(), stages);
        for s in records {
            let source = want.iter().find(|(id, _)| s.name.contains(id)).unwrap().1;
            let cmd = s.command.as_deref().unwrap();
            let given: Vec<&str> =
                cmd.windows(2).filter(|w| w[0] == "--source-experiment").map(|w| w[1].as_str()).collect();
            assert_eq!(given, [source], "{}: {cmd:?}", s.name);
        }
    }
    // azure_e53_export.sh: one CPU export per subject from the E5.3 states mounted read-only (docs/design/dev-layer.md
    // section 7, decision 4).
    let export = load("e53_export");
    assert_eq!(run_names(&export, None), ["e53-export-s2", "e53-export-s3"]);
    assert_eq!(run_names(&export, Some("S3")), ["e53-export-s3"]);
    let ix = export.index();
    assert!(export.stages.iter().all(|s| !export.gpu(&cfg, ix[s.name.as_str()]) && s.needs.is_empty()));
}

#[test]
fn check_json_lists_every_stage_and_names_the_ones_that_cannot_be_built() {
    let t = setup();
    let repo = t._t.path().join("repo");
    let paths = Paths::for_tests(repo.clone(), t._t.path().join("root"));
    let dir = repo.join(PIPELINES_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("json-plan-test.toml"),
        "description = \"d\"\n[[stage]]\nname = \"a\"\ncommand = [\"echo\", \"{repo}\"]\n\
         [[stage]]\nname = \"b\"\nneeds = [\"a\"]\ncommand = [\"{python:core}\", \"-c\", \"pass\"]\n",
    )
    .unwrap();
    std::fs::create_dir_all(t.runs.join(STATE_DIR)).unwrap();
    std::fs::write(marker(&t.runs, "a"), "").unwrap();
    let file = Path::new("json-plan-test");
    let d = check_json(&paths, &t.cfg, file).unwrap();
    assert_eq!(d.code, output::OK, "{}", d.value);
    assert_eq!((d.value["command"].as_str(), d.value["ok"].as_bool()), (Some("pipeline check"), Some(true)));
    let st = d.value["stages"].as_array().unwrap();
    assert_eq!((st[0]["name"].as_str(), st[0]["fate"].as_str()), (Some("a"), Some("done")));
    assert!(st[0]["command"].is_null(), "only a stage that would run shows its command");
    assert_eq!(st[1]["fate"], "run");
    assert!(st[1]["command"][0].as_str().unwrap().ends_with("root/envs/core/bin/python"), "{}", st[1]);
    // The approved cards come from SYNAPTEXT_GPU_APPROVED when it is set (an Azure node sets all eight), else the file.
    assert_eq!(
        (d.value["would_run"].as_u64(), d.value["approved_cards"].clone()),
        (Some(1), json!(t.cfg.approved_gpus()))
    );

    let mut pl = plan(&paths, &t.cfg, file, false).unwrap();
    pl.ctx.bench_root = None;
    let (v, broken) = plan_json(&t.cfg, &pl, Path::new("bench"));
    assert_eq!(broken, ["b"]);
    assert!(v["stages"][1]["error"].as_str().unwrap().contains("needs SYNAPTEXT_ROOT"), "{v}");
    assert_eq!(broken_error(&broken), "1 stage(s) that would run cannot be built: b");
    assert_eq!(Fate::NotNeeded.key(), "not_needed");
}

#[test]
fn a_launch_gets_the_workspace_first_and_the_stage_env_wins() {
    let l = crate::pipeline::Launch {
        argv: vec!["x".into()],
        env: vec![("SYNAPTEXT_ROOT".into(), "/stage".into()), ("A".into(), "1".into())],
        env_remove: Vec::new(),
    };
    let ws = [("SYNAPTEXT_ROOT".to_string(), "/w".to_string()), ("SYNAPTEXT_RUNS".to_string(), "/w/runs".to_string())];
    let l = l.with_workspace(&ws);
    assert_eq!(l.env[..2], ws);
    // Command::env is applied in order, so the child sees each name's last value.
    let seen: std::collections::BTreeMap<_, _> = l.env.iter().cloned().collect();
    assert_eq!(seen["SYNAPTEXT_ROOT"], "/stage");
    assert_eq!(seen["SYNAPTEXT_RUNS"], "/w/runs");
    assert_eq!(seen["A"], "1");
}
