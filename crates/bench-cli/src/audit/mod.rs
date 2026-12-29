//! `synaptext audit SPEC.toml`: the bench's leakage and shortcut controls on a decoder or dataset that is not ours
//! (docs/experiments.md T7.3, docs/audit.md).
//!
//! This side checks the spec and the input files' headers, finds a Python, runs `python -m synaptext.audit` with the
//! normalised spec on stdin, and reports. The statistics (metrics, permutation nulls, paired swap tests, the leakage
//! check, model-mode controls) and the record writing are in synaptext/audit.py and synaptext/audit_models.py, so the
//! record has the same envelope as every run record (synaptext/records.py).
//!
//! Site-independent: no path is assumed. Records go to `--out`, else the workspace (`SYNAPTEXT_ROOT`, else
//! `~/.synaptext`), under `audit/<label>/<run_id>.json`; never into the repository's `results/`.
//!
//! Exit codes: 0 verdict `pass`; 1 error (bad spec, missing column, Python failed); 2 usage; 5 verdict `flagged`
//! (a required check failed); 6 verdict `incomplete` (a required check could not run for lack of input).
//! With `--json`: exactly one JSON document on stdout, `{"command": "audit", "ok": true, "verdict", "exit_code",
//! "record_path", "checks", ...}` or `{"command": "audit", "ok": false, "error", "exit_code"}`; messages on stderr.

pub mod examples;
pub mod export;
pub mod spec;

use crate::config::Config;
use crate::jobs::{gate, registry};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// Shown under `synaptext audit --help`.
pub const AFTER_HELP: &str = "\
Exit codes: 0 pass; 5 flagged (a required check failed); 6 incomplete (a required check \
could not run for lack of input); 1 error (bad spec, missing column, no Python, Python failed); 2 usage.
With --example NAME: 0 when the audit gives the example's known result (pass or flagged), 1 when it does not.
With --json, stdout is one JSON document that always carries \"verdict\" (null when no audit ran) and \"exit_code\".
Defaults: alpha 0.05, n_perm 1000, n_refit 100 (model mode), distinct_warn 0.10; the values used are in the record.
Spec format, checks and criteria: docs/audit.md.";

pub const EXIT_FLAGGED: i32 = 5;
pub const EXIT_INCOMPLETE: i32 = 6;

#[derive(clap::Args, Debug)]
pub struct AuditArgs {
    /// The audit spec (TOML): task, metric, held-out unit, input files or model entry. See docs/audit.md.
    #[arg(required_unless_present_any = ["example", "record"], conflicts_with_all = ["example", "record"])]
    pub spec: Option<PathBuf>,
    /// Run a synthetic example from examples/audit/ end to end (data generated into the workspace) and compare
    /// with its known result; without NAME, list the examples.
    #[arg(long, value_name = "NAME", num_args = 0..=1, default_missing_value = "")]
    pub example: Option<String>,
    /// Write the record under DIR/audit/<label>/ (default: the workspace, $SYNAPTEXT_ROOT or ~/.synaptext).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Permutations for the pairing null and the paired swap tests (default: the spec's n_perm, else 1000).
    #[arg(long)]
    pub n_perm: Option<u32>,
    /// Random seed (default: the spec's seed, else 0).
    #[arg(long)]
    pub seed: Option<u64>,
    /// Significance level of every test (default: the spec's alpha, else 0.05).
    #[arg(long)]
    pub alpha: Option<f64>,
    /// Model mode: refits on permuted labels for the refit null, 0 to skip (default: model.n_refit, else 100).
    #[arg(long)]
    pub n_refit: Option<u32>,
    /// Generation: warn when fewer than this share of predictions per seed are distinct (default: the spec's
    /// distinct_warn, else 0.10).
    #[arg(long)]
    pub distinct_warn: Option<f64>,
    /// Write a metrics-only record: every example value (shared group values, target texts) is left out and the
    /// counts stay; the record says `text_free`. For data whose text may not leave the machine (docs/audit.md).
    #[arg(long)]
    pub no_text: bool,
    /// Python interpreter with numpy and scipy (model mode: also scikit-learn). Default: $SYNAPTEXT_PYTHON, else
    /// <workspace>/envs/core/bin/python.
    #[arg(long)]
    pub python: Option<PathBuf>,
    /// Model mode: a GPU for fit_predict, once per GPU the spec's `[model] gpus` asks for. Each passes the GPU
    /// gates of `synaptext run` (approved, not held by a bench job, idle or not full); without `[model] gpus`,
    /// fit_predict sees no GPU.
    #[arg(long = "gpu", value_name = "INDEX")]
    pub gpus: Vec<u32>,
    /// Check the spec and inputs, print the normalised spec, and run nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Print the audit for a paper instead of the report: a table of every check, a Methods paragraph and a BibTeX
    /// entry for the bench, all from the record (docs/audit.md, "For a paper").
    #[arg(long, value_enum, value_name = "FORMAT")]
    pub export: Option<export::Format>,
    /// With --export: an existing audit record to export; nothing runs and no Python is needed.
    #[arg(long, value_name = "RECORD", requires = "export", conflicts_with_all = ["example", "dry_run"])]
    pub record: Option<PathBuf>,
    /// Print one JSON document on stdout and nothing else; messages go to stderr.
    #[arg(long)]
    pub json: bool,
}

/// The workspace: $SYNAPTEXT_ROOT when set; else ~/.synaptext (`paths::default_workspace`).
pub fn resolve_workspace(bench_root: Option<PathBuf>, home: Option<&Path>) -> Result<PathBuf> {
    if let Some(r) = bench_root {
        return Ok(r);
    }
    let Some(home) = home else {
        bail!("SYNAPTEXT_ROOT is not set and there is no home directory: set SYNAPTEXT_ROOT or pass --out")
    };
    Ok(crate::paths::default_workspace(home))
}

fn workspace(paths: &Paths) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    resolve_workspace(paths.root().ok(), home.as_deref())
}

/// The interpreter: --python, else $SYNAPTEXT_PYTHON, else <workspace>/envs/core/bin/python. Never the system python3
/// by default (on a shared machine it may load another project's code at startup). The path is absolute: the callers
/// start it in the checkout.
pub fn resolve_python(
    flag: Option<&Path>,
    env_python: Option<PathBuf>,
    workspace: Option<&Path>,
    repo: &Path,
) -> Result<PathBuf> {
    if let Some(p) = flag {
        if !p.exists() {
            bail!("--python {}: no such file", p.display());
        }
        return Ok(crate::paths::absolute(p));
    }
    if let Some(p) = env_python {
        if !p.exists() {
            bail!("SYNAPTEXT_PYTHON={}: no such file", p.display());
        }
        return Ok(crate::paths::absolute(&p));
    }
    if let Some(ws) = workspace {
        let p = ws.join("envs").join("core").join("bin").join("python");
        if p.exists() {
            return Ok(p);
        }
    }
    let env = workspace.map_or_else(|| PathBuf::from("<workspace>/envs/core"), |w| w.join("envs").join("core"));
    let (env, py, pyproject) =
        (env.display().to_string(), env.join("bin").join("python").display().to_string(), repo.join("pyproject.toml"));
    bail!(
        "no Python for `synaptext audit`, `data`, `protocol new` or `plugins` (the system python3 is never used). Build the bench's core env, \
         which has everything they need, with `synaptext setup core` (uses uv, https://docs.astral.sh/uv/), or by hand:\n  \
         uv venv --python 3.11 {env}\n  \
         uv pip install --python {py} --index-url https://pypi.org/simple -r {pyproject}\n\
         or pass --python PATH, or set SYNAPTEXT_PYTHON, to an interpreter with numpy and scipy (model mode: also \
         scikit-learn; riemann_lr: pyriemann)",
        pyproject = pyproject.display()
    )
}

pub fn exit_code(verdict: &str) -> i32 {
    match verdict {
        "pass" => 0,
        "flagged" => EXIT_FLAGGED,
        "incomplete" => EXIT_INCOMPLETE,
        _ => 1,
    }
}

/// Runs `python -m synaptext.audit` from the repository with the normalised spec on stdin; returns its result document
/// (`{"ok": true, "record_path", "record"}`). The child's stdout carries only that document; its stderr is ours.
/// How often `spawn_retrying` tries again after "Text file busy", waiting 20 ms, 40 ms, ... (0.72 s at most in all).
const SPAWN_RETRIES: u32 = 8;

/// `cmd.spawn()`, tried again while exec fails with ETXTBSY ("Text file busy"). On Linux an executable written a
/// moment ago can still be open for writing in a child that another thread forked before the file was closed and
/// that has not exec'd yet (it inherited the descriptor; rust-lang/rust#114554). The descriptor closes when that
/// child execs, so a short wait is enough; cargo retries the same way. Any other error is returned at once.
pub fn spawn_retrying(cmd: &mut Command) -> std::io::Result<Child> {
    let mut attempt = 0;
    loop {
        match cmd.spawn() {
            Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) && attempt < SPAWN_RETRIES => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(20 * u64::from(attempt)));
            }
            r => return r,
        }
    }
}

pub fn run_python(
    python: &Path,
    repo: &Path,
    out_root: &Path,
    normalised: &Value,
    env: &BTreeMap<String, String>,
) -> Result<Value> {
    let mut child = spawn_retrying(
        Command::new(python)
            .args(["-m", "synaptext.audit", "--out-root"])
            .arg(out_root)
            .current_dir(repo)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1") // the spec and the result are UTF-8 in every locale
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit()),
    )
    .with_context(|| format!("starting {}", python.display()))?;
    {
        let mut stdin = child.stdin.take().context("child stdin")?;
        stdin.write_all(serde_json::to_string(normalised)?.as_bytes()).context("sending the spec to Python")?;
    }
    let out = child.wait_with_output().context("waiting for Python")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let doc: Option<Value> =
        stdout.lines().rev().find(|l| !l.trim().is_empty()).and_then(|l| serde_json::from_str(l).ok());
    match doc {
        Some(d) if d["ok"] == json!(true) => Ok(d),
        Some(d) => bail!("{}", d["error"].as_str().unwrap_or("python -m synaptext.audit failed")),
        None => bail!(
            "python -m synaptext.audit exited {} without a result (messages above); interpreter {}",
            out.status.code().map_or("by a signal".to_string(), |c| c.to_string()),
            python.display()
        ),
    }
}

/// The `--gpu` flags against the spec's request: files mode fits nothing, and model mode names exactly the
/// `[model] gpus` cards it asks for.
pub fn check_gpu_flags(model_mode: bool, need: u32, gpus: &[u32]) -> Result<()> {
    if !model_mode && !gpus.is_empty() {
        bail!("--gpu is for model mode: a files-mode audit fits nothing");
    }
    if need == 0 && !gpus.is_empty() {
        bail!("the spec asks for no GPU ([model] gpus is 0, the default): drop --gpu, or set [model] gpus");
    }
    if gpus.len() != need as usize {
        bail!(
            "the spec asks for {need} GPU(s) ([model] gpus); got {} --gpu flag(s): name approved GPUs that are idle \
             or not full (`synaptext doctor` lists them)",
            gpus.len()
        );
    }
    Ok(())
}

/// The variables model mode's Python gets, as `synaptext run` sets them for a job: the granted cards (none when the
/// spec asks for none, so fit_predict cannot touch a card), in nvidia-smi's order, and the expected peak that
/// `synaptext.gpu.cap_memory()` caps the process at.
pub fn gpu_env(gpus: &[u32], gpu_mem_mib: Option<u64>) -> BTreeMap<String, String> {
    let granted = gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let mut env = BTreeMap::new();
    env.insert("CUDA_VISIBLE_DEVICES".to_string(), granted.clone());
    env.insert("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string());
    env.extend(crate::env::all("SYNAPTEXT_GPU_GRANTED", granted));
    if let (false, Some(m)) = (gpus.is_empty(), gpu_mem_mib) {
        env.extend(crate::env::all("SYNAPTEXT_GPU_MEM_MIB", m.to_string()));
    }
    env
}

/// Cards an audit holds: noted in the profile's reservations file when taken, and again when released.
struct HeldGpus {
    cfg: Config,
    gpus: Vec<u32>,
    label: String,
}

impl HeldGpus {
    /// Applies `synaptext run`'s GPU gates (printed on stderr) and notes each card in the reservations file. Refuses,
    /// starting nothing, when a gate fails or a note cannot be written.
    fn take(paths: &Paths, label: &str, gpus: &[u32], need: u32, gpu_mem_mib: Option<u64>) -> Result<Self> {
        let cfg = Config::load(paths)?;
        let usage = paths
            .jobs_dir()
            .and_then(|d| registry::Registry::new(d).list())
            .map(|jobs| registry::usage(&jobs, chrono::Utc::now()))
            .map_err(|e| format!("{e:#}"));
        let gates = gate::gpu_gates(&cfg, gpus, need, gpu_mem_mib.unwrap_or(0), &usage);
        eprint!("{}", gate::render(&gates));
        let failed = gate::failures(&gates);
        if failed > 0 {
            bail!("refused: {failed} GPU gate(s) failed; nothing started");
        }
        let g = &cfg.bench.gpu;
        let peak = gpu_mem_mib.map(|m| format!(", expected peak {m} MiB (capped)")).unwrap_or_default();
        for (n, i) in gpus.iter().enumerate() {
            let text = format!("took GPU {i} for audit {label} (model mode, foreground){peak}; one-shot, no restart");
            if let Err(e) = crate::gpu::note(g.reservations.as_deref(), &g.note_tag, &text) {
                for j in &gpus[..n] {
                    let _ = crate::gpu::note(
                        g.reservations.as_deref(),
                        &g.note_tag,
                        &format!("released GPU {j} (audit {label}): not started"),
                    );
                }
                return Err(e.context("could not note the GPU in the reservations file; nothing started"));
            }
        }
        Ok(Self { cfg, gpus: gpus.to_vec(), label: label.to_string() })
    }

    fn release(&self, outcome: &str) {
        let g = &self.cfg.bench.gpu;
        for i in &self.gpus {
            let text = format!("released GPU {i} (audit {}): {outcome}", self.label);
            if let Err(e) = crate::gpu::note(g.reservations.as_deref(), &g.note_tag, &text) {
                eprintln!(
                    "ERROR: could not note the release of GPU {i}: {e:#}; add it to {} by hand",
                    g.reservations_label()
                );
            }
        }
    }
}

/// The `--json` document of a finished audit. `report` is the text report, as the command prints it without
/// `--json`, so a caller (synaptext/audit_api.py) shows the same block from one run.
pub fn json_doc(result: &Value) -> Value {
    let rec = &result["record"];
    let verdict = rec["verdict"].as_str().unwrap_or("");
    json!({
        "command": "audit", "ok": true, "verdict": verdict, "exit_code": exit_code(verdict),
        "record_path": result["record_path"], "label": rec["method"], "run_id": rec["run_id"], "mode": rec["mode"],
        "task": rec["task"], "metric": rec["metric"], "value": rec["summary"]["real"]["value"],
        "aggregate": rec["aggregate"], "held_out_unit": rec["held_out_unit"], "n": rec["n"], "chance": rec["chance"],
        "checks": rec["checks"], "summary": rec["summary"], "bench_commit": rec["bench_commit"],
        "report": render(result),
    })
}

/// The text report of a finished audit.
pub fn render(result: &Value) -> String {
    let rec = &result["record"];
    let mut s = format!(
        "audit {} ({} mode, {}): {}\n  {} {} on {} test items, held-out unit {}\n",
        rec["method"].as_str().unwrap_or("?"),
        rec["mode"].as_str().unwrap_or("?"),
        rec["task"].as_str().unwrap_or("?"),
        rec["verdict"].as_str().unwrap_or("?").to_uppercase(),
        rec["metric"].as_str().unwrap_or("?"),
        rec["summary"]["real"]["value"].as_f64().map_or("?".into(), |v| format!("{v:.4}")),
        rec["n"]["test_items"],
        rec["held_out_unit"].as_str().unwrap_or("?"),
    );
    if rec["aggregate"]["pooled"] == json!(false) {
        s += &format!("  score: {}\n", rec["aggregate"]["description"].as_str().unwrap_or("?"));
    }
    if let Some(checks) = rec["checks"].as_array() {
        let w = checks.iter().filter_map(|c| c["id"].as_str()).map(str::len).max().unwrap_or(0);
        for c in checks {
            let status = c["status"].as_str().unwrap_or("?");
            let mark = match status {
                "fail" => "FAIL",
                "warn" => "warn",
                "skipped" => "skip",
                _ => "ok  ",
            };
            let opt = if c["required"] == json!(false) && status != "pass" { " (advisory)" } else { "" };
            // One line per check: a reason that quotes a Python error can run to several; the record keeps it whole.
            s += &format!(
                "  {mark}  {:w$}  {}{opt}\n",
                c["id"].as_str().unwrap_or("?"),
                c["reason"].as_str().unwrap_or("").lines().next().unwrap_or("")
            );
        }
    }
    s += &format!("  record: {}\n", result["record_path"].as_str().unwrap_or("?"));
    s
}

/// Writes the examples' data and specs into the workspace with make_synthetic.py; the spec of `name`.
fn prepare_example(paths: &Paths, a: &AuditArgs, name: &str) -> Result<PathBuf> {
    examples::find(name)?;
    let ws = workspace(paths)?;
    let python = resolve_python(
        a.python.as_deref(),
        std::env::var_os("SYNAPTEXT_PYTHON").filter(|v| !v.is_empty()).map(PathBuf::from),
        Some(&ws),
        &paths.repo,
    )?;
    let dir = examples::dir(&ws);
    eprintln!("example {name}: writing the synthetic data to {}", dir.display());
    // Its one line of output goes to stderr: stdout carries only the report or the JSON document.
    use std::os::fd::AsFd;
    let err = std::io::stderr().as_fd().try_clone_to_owned()?;
    let st = spawn_retrying(
        Command::new(&python)
            .arg(paths.repo.join("examples").join("audit").join("make_synthetic.py"))
            .arg("--out")
            .arg(&dir)
            .current_dir(&paths.repo)
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::from(err)),
    )
    .with_context(|| format!("starting {}", python.display()))?
    .wait()?;
    if !st.success() {
        bail!("examples/audit/make_synthetic.py failed (interpreter {}; messages above)", python.display());
    }
    Ok(dir.join(format!("{name}.toml")))
}

fn run(paths: &Paths, a: &AuditArgs) -> Result<(Value, i32)> {
    let spec_arg = match (&a.example, &a.spec) {
        (Some(name), _) => prepare_example(paths, a, name)?,
        (None, Some(s)) => s.clone(),
        (None, None) => bail!("give a spec, or --example"),
    };
    let spec_path = std::fs::canonicalize(&spec_arg).with_context(|| format!("audit spec {}", spec_arg.display()))?;
    let spec = spec::load(&spec_path)?;
    let dir = spec_path.parent().unwrap_or(Path::new("."));
    let ov = spec::Overrides {
        n_perm: a.n_perm,
        seed: a.seed,
        alpha: a.alpha,
        n_refit: a.n_refit,
        distinct_warn: a.distinct_warn,
        no_text: a.no_text,
    };
    let normalised = spec.normalise(dir, &ov)?;
    let model_mode = normalised["mode"] == json!("model");
    let (need_gpus, gpu_mem_mib) = spec.gpu_request();
    check_gpu_flags(model_mode, need_gpus, &a.gpus)?;
    if a.dry_run {
        return Ok((
            json!({"command": "audit", "ok": true, "dry_run": true, "verdict": null, "exit_code": 0, "spec": normalised}),
            0,
        ));
    }
    let ws = workspace(paths);
    let python = resolve_python(
        a.python.as_deref(),
        std::env::var_os("SYNAPTEXT_PYTHON").filter(|v| !v.is_empty()).map(PathBuf::from),
        ws.as_ref().ok().map(PathBuf::as_path),
        &paths.repo,
    )?;
    let out_root = match &a.out {
        Some(o) => o.clone(),
        None => ws?,
    };
    std::fs::create_dir_all(&out_root).with_context(|| format!("creating {}", out_root.display()))?;
    let out_root = std::fs::canonicalize(&out_root)?;
    eprintln!("audit {}: python {}, records under {}", spec.label, python.display(), out_root.join("audit").display());
    let env = if model_mode { gpu_env(&a.gpus, gpu_mem_mib) } else { BTreeMap::new() };
    let held =
        if need_gpus > 0 { Some(HeldGpus::take(paths, &spec.label, &a.gpus, need_gpus, gpu_mem_mib)?) } else { None };
    let result = run_python(&python, &paths.repo, &out_root, &normalised, &env);
    if let Some(h) = &held {
        h.release(
            match &result {
                Ok(r) => format!("finished, outcome {}", r["record"]["verdict"].as_str().unwrap_or("?")),
                Err(_) => "failed".to_string(),
            }
            .as_str(),
        );
    }
    let result = result?;
    let code = exit_code(result["record"]["verdict"].as_str().unwrap_or(""));
    Ok((result, code))
}

/// `--record PATH --export FORMAT`: the export of an existing record, as text or as a `--json` document.
fn export_record(paths: &Paths, path: &Path, fmt: export::Format) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("audit record {}", path.display()))?;
    let rec: Value =
        serde_json::from_str(&text).with_context(|| format!("audit record {}: not JSON", path.display()))?;
    let ex = export::render(&rec, fmt, export::Citation::from_repo(&paths.repo)?.as_ref())?;
    let verdict = rec["verdict"].as_str().unwrap_or("");
    Ok(
        json!({"command": "audit", "ok": true, "verdict": verdict, "exit_code": 0, "record_path": path.display().to_string(),
              "label": rec["method"], "run_id": rec["run_id"], "export": ex}),
    )
}

pub fn cmd(paths: &Paths, a: AuditArgs) -> Result<()> {
    if let (Some(path), Some(fmt)) = (&a.record, a.export) {
        return match export_record(paths, path, fmt) {
            Ok(doc) if a.json => {
                println!("{}", serde_json::to_string_pretty(&crate::output::versioned(doc))?);
                Ok(())
            }
            Ok(doc) => {
                print!("{}", doc["export"]["text"].as_str().unwrap_or(""));
                Ok(())
            }
            Err(e) if a.json => {
                eprintln!("error: {e:#}");
                let doc = json!({"command": "audit", "ok": false, "error": format!("{e:#}"), "exit_code": 1,
                                 "verdict": null});
                println!("{}", serde_json::to_string_pretty(&crate::output::versioned(doc))?);
                std::process::exit(1)
            }
            Err(e) => Err(e),
        };
    }
    if a.example.as_deref() == Some("") {
        if a.json {
            println!("{}", serde_json::to_string_pretty(&crate::output::versioned(examples::list_json()))?);
        } else {
            print!("{}", examples::render_list());
        }
        return Ok(());
    }
    let example = a.example.as_deref().map(examples::find).transpose();
    match run(paths, &a) {
        Ok((v, mut code)) => {
            // An example: exit 0 when it gives its known result, 1 when not.
            let check = match (&example, a.dry_run) {
                (Ok(Some(e)), false) => {
                    let ok = e.matches(&v["record"]);
                    code = if ok { 0 } else { 1 };
                    Some((e, ok))
                }
                _ => None,
            };
            let exported = match (a.export, a.dry_run) {
                (Some(fmt), false) => {
                    Some(export::render(&v["record"], fmt, export::Citation::from_repo(&paths.repo)?.as_ref())?)
                }
                _ => None,
            };
            if a.json {
                let mut doc = if a.dry_run { v } else { json_doc(&v) };
                if let Some(ex) = exported {
                    doc["export"] = ex;
                }
                if let Some((e, ok)) = check {
                    doc["example"] = e.json();
                    doc["example"]["matches"] = json!(ok);
                    doc["exit_code"] = json!(code);
                }
                println!("{}", serde_json::to_string_pretty(&crate::output::versioned(doc))?);
            } else if a.dry_run {
                println!("{}", serde_json::to_string_pretty(&v["spec"])?);
            } else if let Some(ex) = &exported {
                print!("{}", ex["text"].as_str().unwrap_or(""));
                eprint!("{}", render(&v));
            } else {
                print!("{}", render(&v));
                if let Some((e, ok)) = check {
                    let got = v["record"]["verdict"].as_str().unwrap_or("?");
                    if ok {
                        println!("example {}: {}, the result it was built to give", e.name, e.known());
                    } else {
                        eprintln!("example {}: {got}, but its known result is {}", e.name, e.known());
                    }
                }
            }
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Err(e) if a.json => {
            eprintln!("error: {e:#}");
            let doc =
                json!({"command": "audit", "ok": false, "error": format!("{e:#}"), "exit_code": 1, "verdict": null});
            println!("{}", serde_json::to_string_pretty(&crate::output::versioned(doc))?);
            std::process::exit(1)
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    /// A shell script standing in for Python, under its own name: tests never rewrite a file another one runs.
    fn fake_python(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[test]
    fn gpu_flags_must_match_the_specs_request() {
        assert!(check_gpu_flags(true, 0, &[]).is_ok());
        assert!(check_gpu_flags(false, 0, &[]).is_ok());
        assert!(check_gpu_flags(true, 2, &[3, 5]).is_ok());
        let e = |m, n, g: &[u32]| check_gpu_flags(m, n, g).unwrap_err().to_string();
        assert!(e(false, 0, &[1]).contains("files-mode audit fits nothing"));
        assert!(e(true, 0, &[1]).contains("asks for no GPU"));
        assert!(e(true, 2, &[1]).contains("asks for 2 GPU(s)"));
        // A card named twice is the gate's to refuse (`synaptext run`'s check_gpu_args), with the same words.
        assert!(gate::check_gpu_args(&[1, 1], 2).unwrap_err().contains("twice"));
    }

    #[test]
    fn model_mode_sees_only_the_granted_cards() {
        let none = gpu_env(&[], Some(9000));
        assert_eq!(none["CUDA_VISIBLE_DEVICES"], "", "no GPU unless the spec asks for one");
        assert!(!none.contains_key("SYNAPTEXT_GPU_MEM_MIB"), "no cap without a card");
        let two = gpu_env(&[4, 6], Some(9000));
        assert_eq!(two["CUDA_VISIBLE_DEVICES"], "4,6");
        assert_eq!(two["CUDA_DEVICE_ORDER"], "PCI_BUS_ID");
        for k in crate::env::names("SYNAPTEXT_GPU_GRANTED") {
            assert_eq!(two[&k], "4,6", "{k}");
        }
        for k in crate::env::names("SYNAPTEXT_GPU_MEM_MIB") {
            assert_eq!(two[&k], "9000", "{k}");
        }
        assert!(!gpu_env(&[4], None).contains_key("SYNAPTEXT_GPU_MEM_MIB"));
    }

    #[test]
    fn the_child_gets_the_gpu_variables() {
        let d = tempfile::tempdir().unwrap();
        let doc = r#"{"ok": true, "record_path": "r.json", "record": {"cuda": "'"$CUDA_VISIBLE_DEVICES"'"}}"#;
        let py = fake_python(d.path(), "py-env", &format!("cat >/dev/null; echo '{doc}'"));
        let r = run_python(&py, d.path(), d.path(), &json!({}), &gpu_env(&[2], None)).unwrap();
        assert_eq!(r["record"]["cuda"], "2");
    }

    /// Python's UTF-8 mode: the spec goes in and the result comes out in UTF-8, in every locale.
    #[test]
    fn the_child_reads_and_writes_utf8() {
        let d = tempfile::tempdir().unwrap();
        let doc = r#"{"ok": true, "record": {"utf8": "'"$PYTHONUTF8"'"}}"#;
        let py = fake_python(d.path(), "py-utf8", &format!("cat >/dev/null; echo '{doc}'"));
        let r = run_python(&py, d.path(), d.path(), &json!({}), &BTreeMap::new()).unwrap();
        assert_eq!(r["record"]["utf8"], "1");
    }

    #[test]
    fn spawning_waits_out_an_executable_that_is_briefly_open_for_writing() {
        // The race of rust-lang/rust#114554, made deterministic: the script is still open for writing (here in this
        // process) when it is exec'd. Linux refuses with ETXTBSY until the descriptor closes 60 ms later.
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("busy");
        let mut f = fs::File::create(&p).unwrap();
        f.write_all(b"#!/bin/sh\nexit 7\n").unwrap();
        f.flush().unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        let closer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            drop(f);
        });
        let status = spawn_retrying(&mut Command::new(&p)).unwrap().wait().unwrap();
        closer.join().unwrap();
        assert_eq!(status.code(), Some(7));
        // other errors are not retried
        let e = spawn_retrying(&mut Command::new(d.path().join("missing"))).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn python_is_resolved_in_order_and_never_guessed() {
        let d = tempfile::tempdir().unwrap();
        let flag = fake_python(d.path(), "python", "true");
        let ws = d.path().join("ws");
        let core = ws.join("envs/core/bin");
        fs::create_dir_all(&core).unwrap();
        fs::write(core.join("python"), "").unwrap();
        let repo = Path::new("/r");
        assert_eq!(resolve_python(Some(&flag), Some(ws.join("x")), Some(&ws), repo).unwrap(), flag);
        assert_eq!(resolve_python(None, Some(flag.clone()), Some(&ws), repo).unwrap(), flag);
        assert_eq!(resolve_python(None, None, Some(&ws), repo).unwrap(), core.join("python"));
        assert!(resolve_python(None, Some(d.path().join("none")), Some(&ws), repo).is_err());
        let empty = d.path().join("empty");
        let e = resolve_python(None, None, Some(&empty), repo).unwrap_err().to_string();
        let env = empty.join("envs/core");
        assert!(e.contains(&format!("uv venv --python 3.11 {}", env.display())), "{e}");
        assert!(e.contains(&format!("uv pip install --python {} ", env.join("bin/python").display())), "{e}");
        assert!(
            e.contains("-r /r/pyproject.toml") && e.contains("--python PATH") && e.contains("SYNAPTEXT_PYTHON"),
            "{e}"
        );
        assert!(resolve_python(None, None, None, repo).unwrap_err().to_string().contains("<workspace>/envs/core"));
    }

    /// The callers start the interpreter in the checkout, where a relative path names another file. A venv's python is a
    /// symlink, and following it would leave the venv.
    #[test]
    fn a_relative_python_is_returned_absolute_and_keeps_its_symlink() {
        let d = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(d.path()).unwrap();
        fs::create_dir_all(base.join("venv/bin")).unwrap();
        let real = fake_python(&base, "python3.11", "true");
        std::os::unix::fs::symlink(&real, base.join("venv/bin/python")).unwrap();
        let rel = crate::paths::relative(&base.join("venv/bin/python"));
        for got in [
            resolve_python(Some(&rel), None, None, Path::new("/r")).unwrap(),
            resolve_python(None, Some(rel.clone()), None, Path::new("/r")).unwrap(),
        ] {
            assert!(got.is_absolute() && got.ends_with("venv/bin/python"), "{}", got.display());
            assert_eq!(fs::canonicalize(&got).unwrap(), real);
        }
    }

    #[test]
    fn workspace_follows_the_toolkit_rules() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(resolve_workspace(Some("/w".into()), Some(d.path())).unwrap(), PathBuf::from("/w"));
        assert_eq!(resolve_workspace(None, Some(d.path())).unwrap(), d.path().join(".synaptext"));
        assert!(resolve_workspace(None, None).is_err());
    }

    #[test]
    fn verdicts_map_to_exit_codes() {
        assert_eq!(exit_code("pass"), 0);
        assert_eq!(exit_code("flagged"), 5);
        assert_eq!(exit_code("incomplete"), 6);
        assert_eq!(exit_code("?"), 1);
    }

    fn canned() -> Value {
        json!({"ok": true, "record_path": "/w/audit/x/r.json", "record": {
            "method": "x", "run_id": "r", "mode": "files", "task": "classification", "metric": "accuracy",
            "verdict": "flagged", "held_out_unit": "trial", "n": {"test_items": 4}, "chance": {"nominal": 0.5},
            "bench_commit": "abc", "summary": {"real": {"value": 0.75}},
            "checks": [{"id": "split_leakage", "status": "fail", "required": true, "reason": "2 of 4 test rows"},
                       {"id": "distinct_outputs", "status": "warn", "required": false, "reason": "few"}]}})
    }

    #[test]
    fn the_child_stdout_carries_only_the_result_and_errors_are_reported() {
        let d = tempfile::tempdir().unwrap();
        let line = serde_json::to_string(&canned()).unwrap().replace('\'', "'\\''");
        // reads the spec from stdin, prints noise on stderr, then the one result line
        let py = fake_python(d.path(), "python-ok", &format!("cat > \"$0.stdin\"; echo progress >&2; echo '{line}'"));
        let spec = json!({"label": "x"});
        let r = run_python(&py, d.path(), d.path(), &spec, &BTreeMap::new()).unwrap();
        assert_eq!(r["record"]["verdict"], "flagged");
        let sent: Value = serde_json::from_str(&fs::read_to_string(d.path().join("python-ok.stdin")).unwrap()).unwrap();
        assert_eq!(sent, spec);

        let py = fake_python(
            d.path(),
            "python-error",
            "cat >/dev/null; echo '{\"ok\": false, \"error\": \"column y_pred missing\"}'; exit 1",
        );
        assert!(run_python(&py, d.path(), d.path(), &spec, &BTreeMap::new())
            .unwrap_err()
            .to_string()
            .contains("column y_pred missing"));
        let py = fake_python(d.path(), "python-crash", "cat >/dev/null; echo Traceback >&2; exit 3");
        let e = run_python(&py, d.path(), d.path(), &spec, &BTreeMap::new()).unwrap_err().to_string();
        assert!(e.contains("exited 3 without a result"), "{e}");
    }

    #[test]
    fn json_document_and_text_report() {
        let doc = json_doc(&canned());
        assert_eq!(doc["command"], "audit");
        assert_eq!(doc["ok"], true);
        assert_eq!(doc["verdict"], "flagged");
        assert_eq!(doc["exit_code"], 5);
        assert_eq!(doc["value"], 0.75);
        assert_eq!(doc["checks"].as_array().unwrap().len(), 2);
        let t = render(&canned());
        assert_eq!(doc["report"], t, "the JSON document carries the text report");
        assert!(t.starts_with("audit x (files mode, classification): FLAGGED"), "{t}");
        assert!(t.contains("FAIL  split_leakage"), "{t}");
        assert!(t.contains("warn  distinct_outputs  few (advisory)"), "{t}");
        assert!(t.contains("record: /w/audit/x/r.json"), "{t}");
    }
}
