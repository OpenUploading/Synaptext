//! The tools of `synaptext mcp`: names, descriptions, input schemas, and the exact `synaptext` argv each call runs.
//!
//! Arguments are checked here before anything runs (the command checks them again): ids are plain names, numbers are
//! small integers, and no tool takes a path or free-form arguments (`--repo`, `--out`, `--dest` and `synaptext run --
//! <extra>` are not exposed). The schemas list the known experiment and dataset ids; whether an id exists is left to
//! the command, which says which ids it has.

use super::{exec, json_result, tasks, text_result, Context, RpcError};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct Tool {
    pub name: &'static str,
    title: &'static str,
    description: &'static str,
    /// Listed and callable only with `synaptext mcp --allow-launch`.
    pub launch: bool,
    read_only: bool,
    destructive: bool,
    /// Talks to hosts outside this machine (downloads).
    open_world: bool,
}

pub const TOOLS: &[Tool] = &[
    Tool {
        name: "synaptext_list",
        title: "List experiments and datasets",
        description: "The experiments (id, family, status, running jobs) and the datasets (with their download and \
            manifest status) of the bench, as a JSON document. Runs `synaptext --json list`. Start here.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_check",
        title: "Validate the pipeline",
        description: "Validates pipeline/ (experiments, datasets, resource rules) and the result records against \
            pipeline/published/targets.csv: a JSON document with the errors and warnings. Runs `synaptext --json check \
            [--strict]`; isError is true when it finds errors.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_report",
        title: "Published vs measured",
        description: "Every registered comparison from pipeline/published/targets.csv: the published value (with its source), \
            the measured value from results/, the gap, the tolerance, the state, the run id and the commit, \
            computed from the records now. Runs `synaptext --json report`. synaptext_results_index gives the same rows as \
            committed in results/index.json.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_status",
        title: "Jobs and CPU share",
        description: "Jobs started by `synaptext run` (state, cores, GPUs, start, wall time, exit code, log path) and the \
            CPU share in use, as a JSON document. Runs `synaptext --json status [--all]`; `all` includes finished jobs.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_doctor",
        title: "What this machine can run",
        description: "This machine's OS, cores, memory, GPUs, tools and workspace, and for every experiment its \
            readiness (ready, needs_setup, blocked) with what blocks it, the setup steps still missing, and whether \
            `synaptext measure` supports it (measure). Probes only: runs `<tool> --version` and `nvidia-smi`, reads files; writes \
            nothing. Runs `synaptext --json doctor`.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_results_index",
        title: "Published results index",
        description: "results/index.json as committed: one row per registered comparison (published and measured \
            values, gap, tolerance, state, held-out unit, n, run id, commit, source) and a summary by state; \
            optionally only the rows of one experiment or one target. Reads the file and runs nothing (synaptext_report \
            computes the same rows from the records now).",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_dashboard_check",
        title: "Is results/README.md up to date",
        description: "Whether results/README.md matches results/. Runs `synaptext dashboard --check`; writes \
            nothing; isError is true when the page is out of date.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_run_dry_run",
        title: "Could this machine run an experiment",
        description: "What `synaptext run <experiment>` would do here: every resource gate (CPU share, GPUs, disk, \
            data, Python env) with its decision, and the exact command. Starts nothing and writes nothing. Runs \
            `synaptext run <experiment> --dry-run [--gpu N]... [--procs N]`; isError is true when a gate fails.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_audit_check",
        title: "Check an audit spec",
        description: "Checks a `synaptext audit` spec (TOML) and the headers of every input file it names, and returns \
            the normalised spec or every problem at once. Runs nothing and writes nothing. `spec` is a path inside \
            the checkout (relative paths are relative to it) or inside the workspace. Runs `synaptext audit <spec> \
            --dry-run --json`. Spec format: docs/audit.md.",
        launch: false,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_run",
        title: "Start an experiment",
        description: "Starts an experiment through every resource gate under a detached supervisor and returns the \
            job id at once; follow it with synaptext_status and stop it with synaptext_stop. It uses this machine's CPU and \
            GPUs for hours: ask the user first. Runs `synaptext run <experiment> [--gpu N]... [--procs N]`.",
        launch: true,
        read_only: false,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_stop",
        title: "Stop a job",
        description: "Stops a job started by `synaptext run`: SIGTERM to its process group, SIGKILL after grace_s \
            seconds (default 30). Acts only on bench's own jobs. Runs `synaptext stop <job> --grace <grace_s>`.",
        launch: true,
        read_only: false,
        destructive: true,
        open_world: false,
    },
    Tool {
        name: "synaptext_fetch",
        title: "Download or verify a dataset",
        description: "Downloads a dataset with resume and checksum verification (or only verifies the files on \
            disk with verify_only, or lists what would be downloaded with dry_run). Runs in the background: returns a \
            task_id at once; follow it with synaptext_task_status. Datasets can be hundreds of GB and come under their \
            hosts' licences: ask the user first. Runs `synaptext fetch <dataset> [--verify-only] [--dry-run] [--rehash] \
            [--include=<regex>]`.",
        launch: true,
        read_only: false,
        destructive: false,
        open_world: true,
    },
    Tool {
        name: "synaptext_audit",
        title: "Audit a decoder",
        description: "Applies the bench's leakage and shortcut controls (grouped splits, permutation nulls, shuffled \
            pairing, noise and zero input, peripheral channels, LM-only baselines) to any decoder's saved predictions \
            or model, as a `synaptext audit` spec describes it, and writes an audit record in the workspace. In model mode it runs \
            the spec's Python fit_predict under every control. Runs in the background: returns a task_id; \
            synaptext_task_status gives the command's JSON document (verdict pass, flagged or incomplete; exit code \
            0, 5 or 6). `spec` is a path inside the checkout or the workspace. Runs `synaptext audit <spec> --json \
            [--n-perm N] [--seed S] [--alpha A] [--n-refit R]`.",
        launch: true,
        read_only: false,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_task_status",
        title: "State of a background task",
        description: "A background task started by this server (synaptext_fetch): its state (starting, running, \
            finished, failed, lost), exit code, the JSON document the command printed if any, and the end of its \
            output. A lost task ended without recording how (for example the machine restarted).",
        launch: true,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_task_list",
        title: "Background tasks",
        description: "The background tasks started through `synaptext mcp` in this workspace, newest first, with their \
            state.",
        launch: true,
        read_only: true,
        destructive: false,
        open_world: false,
    },
    Tool {
        name: "synaptext_task_cancel",
        title: "Cancel a background task",
        description: "Cancels a background task: SIGTERM to its process group, SIGKILL after grace_s seconds \
            (default 30). A download that is cancelled resumes when it is started again.",
        launch: true,
        read_only: false,
        destructive: true,
        open_world: false,
    },
];

/// Tasks ids are `<UTC stamp>-<kind>-<target>[-n]`: longer than job ids.
pub const TASK_ID_MAX: usize = 160;
const ID_MAX: usize = 64;
const MAX_GPUS: usize = 16;
const MAX_GPU_INDEX: u64 = 255;
const MAX_PROCS: u64 = 1024;
const MAX_GRACE_S: u64 = 3600;
const INCLUDE_MAX: usize = 512;
const SPEC_MAX: usize = 4096;
const MAX_PERM: u64 = crate::audit::spec::MAX_PERM as u64;
const MAX_REFIT: u64 = crate::audit::spec::MAX_REFIT as u64;
/// Target ids of pipeline/published/targets.csv are longer than experiment ids.
const TARGET_ID_MAX: usize = 128;
/// The global flag that makes a command print one JSON document (list, check, report, status, doctor).
const JSON: &str = "--json";

/// A plain name: starts with a letter or digit, then letters, digits, `.`, `_`, `-`. No `/`, no leading `-` or `.`,
/// so it can be neither a path nor an option.
pub fn is_id(s: &str, max: usize) -> bool {
    let mut chars = s.chars();
    s.len() <= max
        && chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// The tools this server offers.
pub fn offered(ctx: &Context) -> impl Iterator<Item = &'static Tool> + '_ {
    TOOLS.iter().filter(|t| ctx.allow_launch || !t.launch)
}

/// `tools/list`.
pub fn definitions(ctx: &Context) -> Vec<Value> {
    offered(ctx)
        .map(|t| {
            json!({
                "name": t.name,
                "title": t.title,
                "description": t.description,
                "inputSchema": schema(t.name, ctx),
                "annotations": {
                    "title": t.title,
                    "readOnlyHint": t.read_only,
                    "destructiveHint": t.destructive,
                    "idempotentHint": t.read_only,
                    "openWorldHint": t.open_world,
                },
            })
        })
        .collect()
}

fn object(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn schema(name: &str, ctx: &Context) -> Value {
    let experiment = json!({"type": "string", "description": "Experiment id, as synaptext_list shows it.",
        "enum": ctx.experiments});
    let gpus = json!({"type": "array", "description": "GPU indices to use; required when the experiment needs GPUs.",
        "items": {"type": "integer", "minimum": 0, "maximum": MAX_GPU_INDEX}, "maxItems": MAX_GPUS,
        "uniqueItems": true});
    let procs = json!({"type": "integer", "minimum": 1, "maximum": MAX_PROCS,
        "description": "Worker processes instead of the experiment's default."});
    let grace = json!({"type": "integer", "minimum": 0, "maximum": MAX_GRACE_S,
        "description": "Seconds between SIGTERM and SIGKILL (default 30)."});
    let task_id = json!({"type": "string", "description": "The task_id synaptext_fetch or synaptext_audit returned."});
    let spec = json!({"type": "string", "maxLength": SPEC_MAX,
        "description": "The audit spec (.toml): relative to the checkout, or an absolute path inside the checkout or \
            the workspace."});
    match name {
        "synaptext_check" => object(
            json!({"strict": {"type": "boolean",
                "description": "Treat missing module files and envs of non-planned experiments as errors."}}),
            &[],
        ),
        "synaptext_status" => object(json!({"all": {"type": "boolean", "description": "Include finished jobs."}}), &[]),
        "synaptext_run_dry_run" | "synaptext_run" => {
            object(json!({"experiment": experiment, "gpus": gpus, "procs": procs}), &["experiment"])
        }
        "synaptext_stop" => object(
            json!({"job": {"type": "string", "description": "Job id, as synaptext_status shows it."}, "grace_s": grace}),
            &["job"],
        ),
        "synaptext_fetch" => object(
            json!({
                "dataset": {"type": "string", "description": "Dataset id, as synaptext_list shows it.",
                    "enum": ctx.datasets},
                "verify_only": {"type": "boolean", "description": "Only verify files already on disk."},
                "dry_run": {"type": "boolean", "description": "List remote files and the plan; download nothing."},
                "rehash": {"type": "boolean", "description": "Re-hash files the manifest says were verified."},
                "include": {"type": "string", "maxLength": INCLUDE_MAX,
                    "description": "Only files whose dataset-relative path matches this regex."},
            }),
            &["dataset"],
        ),
        "synaptext_results_index" => object(
            json!({
                "experiment": {"type": "string", "description": "Only the rows of this experiment.",
                    "enum": ctx.experiments},
                "target_id": {"type": "string", "maxLength": TARGET_ID_MAX,
                    "description": "Only the row of this target (pipeline/published/targets.csv)."},
            }),
            &[],
        ),
        "synaptext_audit_check" => object(json!({"spec": spec}), &["spec"]),
        "synaptext_audit" => object(
            json!({
                "spec": spec,
                "n_perm": {"type": "integer", "minimum": 1, "maximum": MAX_PERM,
                    "description": "Permutations for the nulls (default: the spec's, else 1000)."},
                "seed": {"type": "integer", "minimum": 0, "description": "Random seed (default: the spec's, else 0)."},
                "alpha": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5,
                    "description": "Significance level of every test (default: the spec's, else 0.05)."},
                "n_refit": {"type": "integer", "minimum": 0, "maximum": MAX_REFIT,
                    "description": "Model mode: refits on permuted labels, 0 to skip (default: the spec's, else 100)."},
            }),
            &["spec"],
        ),
        "synaptext_task_status" => object(json!({"task_id": task_id}), &["task_id"]),
        "synaptext_task_cancel" => object(json!({"task_id": task_id, "grace_s": grace}), &["task_id"]),
        _ => object(json!({}), &[]),
    }
}

/// What a call does once its arguments are checked.
#[derive(Debug, PartialEq)]
pub enum Plan {
    /// Run `bench <argv>` and return its output.
    Run(Vec<String>),
    /// Start `bench <argv>` as a background task named after `kind` and `target`.
    Task {
        kind: &'static str,
        target: String,
        argv: Vec<String>,
    },
    /// Rows of results/index.json, optionally filtered.
    Index {
        experiment: Option<String>,
        target_id: Option<String>,
    },
    TaskStatus(String),
    TaskList,
    TaskCancel(String, Duration),
}

/// The arguments of one call.
struct Args<'a>(&'a Map<String, Value>);

impl Args<'_> {
    fn only(&self, keys: &[&str]) -> Result<(), String> {
        for k in self.0.keys() {
            if !keys.contains(&k.as_str()) {
                let takes = if keys.is_empty() { "no arguments".to_string() } else { keys.join(", ") };
                return Err(format!("unknown argument {k:?}; this tool takes {takes}"));
            }
        }
        Ok(())
    }

    fn flag(&self, k: &str) -> Result<bool, String> {
        match self.0.get(k) {
            None | Some(Value::Null) => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            Some(_) => Err(format!("{k} must be true or false")),
        }
    }

    fn id(&self, k: &str, max: usize) -> Result<String, String> {
        match self.0.get(k) {
            Some(Value::String(s)) if is_id(s, max) => Ok(s.clone()),
            Some(Value::String(s)) => Err(format!(
                "{k} {s:?} is not a plain id (a letter or digit, then letters, digits, '.', '_' or '-'; at most {max})"
            )),
            Some(_) => Err(format!("{k} must be a string")),
            None => Err(format!("{k} is required")),
        }
    }

    fn opt_id(&self, k: &str, max: usize) -> Result<Option<String>, String> {
        match self.0.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(_) => self.id(k, max).map(Some),
        }
    }

    fn uint(&self, k: &str, min: u64, max: u64) -> Result<Option<u64>, String> {
        match self.0.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => match v.as_u64() {
                Some(n) if (min..=max).contains(&n) => Ok(Some(n)),
                _ => Err(format!("{k} must be an integer from {min} to {max}")),
            },
        }
    }

    fn gpus(&self) -> Result<Vec<u64>, String> {
        let list = match self.0.get("gpus") {
            None | Some(Value::Null) => return Ok(Vec::new()),
            Some(Value::Array(a)) => a,
            Some(_) => return Err("gpus must be a list of GPU indices".into()),
        };
        if list.len() > MAX_GPUS {
            return Err(format!("at most {MAX_GPUS} GPUs"));
        }
        let mut out = Vec::new();
        for v in list {
            match v.as_u64() {
                Some(n) if n <= MAX_GPU_INDEX && !out.contains(&n) => out.push(n),
                Some(n) if out.contains(&n) => return Err(format!("GPU {n} is listed twice")),
                _ => return Err(format!("gpus must be integers from 0 to {MAX_GPU_INDEX}")),
            }
        }
        Ok(out)
    }

    fn float(&self, k: &str, above: f64, max: f64) -> Result<Option<f64>, String> {
        match self.0.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => match v.as_f64() {
                Some(x) if x > above && x <= max => Ok(Some(x)),
                _ => Err(format!("{k} must be a number above {above} and at most {max}")),
            },
        }
    }

    /// An existing `.toml` file whose real path (symlinks resolved) is inside one of `roots`; relative paths are
    /// relative to the first root (the checkout).
    fn spec(&self, roots: &[PathBuf]) -> Result<PathBuf, String> {
        let s = self.text("spec", SPEC_MAX)?.ok_or("spec is required")?;
        let p = Path::new(&s);
        let full = if p.is_absolute() { p.to_path_buf() } else { roots[0].join(p) };
        if full.extension().and_then(|e| e.to_str()) != Some("toml") {
            return Err(format!("spec {s:?} is not a .toml file"));
        }
        let real = full.canonicalize().map_err(|e| format!("spec {s:?}: {e}"))?;
        if !real.is_file() {
            return Err(format!("spec {s:?} is not a file"));
        }
        if !roots.iter().any(|r| real.starts_with(r)) {
            let allowed: Vec<String> = roots.iter().map(|r| r.display().to_string()).collect();
            return Err(format!("spec {s:?} is outside the checkout and the workspace ({})", allowed.join(", ")));
        }
        Ok(real)
    }

    fn text(&self, k: &str, max: usize) -> Result<Option<String>, String> {
        match self.0.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) if s.len() <= max && !s.chars().any(char::is_control) => Ok(Some(s.clone())),
            Some(Value::String(_)) => Err(format!("{k} must be at most {max} bytes, without control characters")),
            Some(_) => Err(format!("{k} must be a string")),
        }
    }
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The checked arguments of a call as the argv it runs (or the task it starts), or why they are refused.
/// `spec_roots`: where an audit spec may be (the checkout first).
pub fn plan(name: &str, args: &Map<String, Value>, spec_roots: &[PathBuf]) -> Result<Plan, String> {
    let a = Args(args);
    match name {
        "synaptext_audit_check" => {
            a.only(&["spec"])?;
            let spec = a.spec(spec_roots)?;
            Ok(Plan::Run(vec!["audit".into(), spec.display().to_string(), "--dry-run".into(), "--json".into()]))
        }
        "synaptext_audit" => {
            a.only(&["spec", "n_perm", "seed", "alpha", "n_refit"])?;
            let spec = a.spec(spec_roots)?;
            let mut v = vec!["audit".to_string(), spec.display().to_string(), "--json".into()];
            if let Some(n) = a.uint("n_perm", 1, MAX_PERM)? {
                v.extend(["--n-perm".into(), n.to_string()]);
            }
            if let Some(n) = a.uint("seed", 0, u64::MAX)? {
                v.extend(["--seed".into(), n.to_string()]);
            }
            if let Some(x) = a.float("alpha", 0.0, 0.5)? {
                v.extend(["--alpha".into(), x.to_string()]);
            }
            if let Some(n) = a.uint("n_refit", 0, MAX_REFIT)? {
                v.extend(["--n-refit".into(), n.to_string()]);
            }
            // The task is named after the spec file: a plain id made of its stem.
            let stem = spec.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let mut target: String = stem
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
                .collect();
            target.truncate(ID_MAX);
            if !target.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                target = format!("spec{target}");
            }
            Ok(Plan::Task { kind: "audit", target, argv: v })
        }
        "synaptext_list" => {
            a.only(&[])?;
            Ok(Plan::Run(strs(&[JSON, "list"])))
        }
        "synaptext_check" => {
            a.only(&["strict"])?;
            let mut v = strs(&[JSON, "check"]);
            if a.flag("strict")? {
                v.push("--strict".into());
            }
            Ok(Plan::Run(v))
        }
        "synaptext_report" => {
            a.only(&[])?;
            Ok(Plan::Run(strs(&[JSON, "report"])))
        }
        "synaptext_status" => {
            a.only(&["all"])?;
            let mut v = strs(&[JSON, "status"]);
            if a.flag("all")? {
                v.push("--all".into());
            }
            Ok(Plan::Run(v))
        }
        "synaptext_doctor" => {
            a.only(&[])?;
            Ok(Plan::Run(strs(&[JSON, "doctor"])))
        }
        "synaptext_results_index" => {
            a.only(&["experiment", "target_id"])?;
            Ok(Plan::Index {
                experiment: a.opt_id("experiment", ID_MAX)?,
                target_id: a.opt_id("target_id", TARGET_ID_MAX)?,
            })
        }
        "synaptext_dashboard_check" => {
            a.only(&[])?;
            Ok(Plan::Run(strs(&["dashboard", "--check"])))
        }
        "synaptext_run_dry_run" | "synaptext_run" => {
            a.only(&["experiment", "gpus", "procs"])?;
            let mut v = vec!["run".to_string(), a.id("experiment", ID_MAX)?];
            for g in a.gpus()? {
                v.extend(["--gpu".to_string(), g.to_string()]);
            }
            if let Some(n) = a.uint("procs", 1, MAX_PROCS)? {
                v.extend(["--procs".to_string(), n.to_string()]);
            }
            if name == "synaptext_run_dry_run" {
                v.push("--dry-run".into());
            }
            Ok(Plan::Run(v))
        }
        "synaptext_stop" => {
            a.only(&["job", "grace_s"])?;
            let job = a.id("job", ID_MAX + 32)?;
            let grace = a.uint("grace_s", 0, MAX_GRACE_S)?.unwrap_or(30);
            Ok(Plan::Run(vec!["stop".into(), job, "--grace".into(), grace.to_string()]))
        }
        "synaptext_fetch" => {
            a.only(&["dataset", "verify_only", "dry_run", "rehash", "include"])?;
            let dataset = a.id("dataset", ID_MAX)?;
            let mut v = vec!["fetch".to_string(), dataset.clone()];
            let (verify_only, dry_run) = (a.flag("verify_only")?, a.flag("dry_run")?);
            if verify_only && dry_run {
                return Err("verify_only and dry_run exclude each other".into());
            }
            if verify_only {
                v.push("--verify-only".into());
            }
            if dry_run {
                v.push("--dry-run".into());
            }
            if a.flag("rehash")? {
                v.push("--rehash".into());
            }
            if let Some(re) = a.text("include", INCLUDE_MAX)? {
                // One token, so a pattern that starts with '-' is never read as an option.
                v.push(format!("--include={re}"));
            }
            Ok(Plan::Task { kind: "fetch", target: dataset, argv: v })
        }
        "synaptext_task_status" => {
            a.only(&["task_id"])?;
            Ok(Plan::TaskStatus(a.id("task_id", TASK_ID_MAX)?))
        }
        "synaptext_task_list" => {
            a.only(&[])?;
            Ok(Plan::TaskList)
        }
        "synaptext_task_cancel" => {
            a.only(&["task_id", "grace_s"])?;
            let id = a.id("task_id", TASK_ID_MAX)?;
            let grace = a.uint("grace_s", 0, MAX_GRACE_S)?.unwrap_or(30);
            Ok(Plan::TaskCancel(id, Duration::from_secs(grace)))
        }
        _ => Err(format!("no tool {name:?}")),
    }
}

/// `tools/call`. An unknown tool and refused arguments are protocol errors (-32602); a command that ran and failed is
/// a result with `isError`. `cancelled` is polled while a command runs in the foreground.
pub fn call(
    ctx: &Context,
    name: &str,
    args: &Map<String, Value>,
    structured: bool,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Value, RpcError> {
    let Some(tool) = offered(ctx).find(|t| t.name == name) else {
        let hint = if TOOLS.iter().any(|t| t.name == name) {
            " (it starts, stops or downloads something: the server must be started with `synaptext mcp --allow-launch`)"
        } else {
            ""
        };
        return Err(RpcError::params(format!("unknown tool {name:?}{hint}")));
    };
    let plan = match plan(tool.name, args, &ctx.spec_roots) {
        Ok(p) => p,
        Err(why) => return Err(RpcError::params(format!("invalid arguments for {name}: {why}"))),
    };
    let r = match plan {
        Plan::Run(argv) => {
            exec::run(&ctx.exe, &ctx.repo, &argv, ctx.timeout, cancelled).map(|out| out.to_result(&argv, structured))
        }
        Plan::Task { kind, target, argv } => {
            tasks::start(ctx, kind, &target, &argv).map(|d| json_result(d, structured))
        }
        Plan::TaskStatus(id) => {
            tasks::root(ctx).and_then(|r| tasks::status(&r, &id)).map(|d| json_result(d, structured))
        }
        Plan::Index { experiment, target_id } => {
            index(&ctx.repo, experiment.as_deref(), target_id.as_deref()).map(|d| json_result(d, structured))
        }
        Plan::TaskList => tasks::root(ctx).and_then(|r| tasks::list(&r)).map(|d| json_result(d, structured)),
        Plan::TaskCancel(id, grace) => {
            tasks::root(ctx).and_then(|r| tasks::cancel(&r, &id, grace)).map(|d| json_result(d, structured))
        }
    };
    Ok(r.unwrap_or_else(|e| text_result(&format!("{name}: {e:#}"), true)))
}

/// `synaptext_results_index`: results/index.json as `synaptext dashboard` wrote it, its rows filtered when asked. The other
/// members (columns, summary, ...) are returned as they are; `filter` says what was kept.
fn index(repo: &Path, experiment: Option<&str>, target_id: Option<&str>) -> anyhow::Result<Value> {
    use anyhow::Context as _;
    let path = crate::report::index::json_path(repo);
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut doc: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let rows = doc.get_mut("rows").and_then(Value::as_array_mut).context("results/index.json has no \"rows\" list")?;
    let total = rows.len();
    rows.retain(|r| {
        experiment.is_none_or(|e| r["experiment"].as_str() == Some(e))
            && target_id.is_none_or(|t| r["target_id"].as_str() == Some(t))
    });
    let kept = rows.len();
    doc["filter"] = json!({"experiment": experiment, "target_id": target_id, "rows_kept": kept, "rows_total": total});
    Ok(doc)
}
