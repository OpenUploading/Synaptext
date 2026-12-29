//! `synaptext submit`: package a community result for a pull request to `results/submissions/<family>/<slug>/`
//! (docs/submit.md),
//! and the checks `synaptext check` runs on every submission.
//!
//! Two kinds:
//! * `dev`: a dev-layer run (`synaptext train` / `synaptext test` / `synaptext compare`, docs/design/dev-layer.md). It is packaged with its
//!   test evaluation, the paired anchor's, the resolved config, the comparison (run here by `synaptext compare`, not
//!   pasted), the project's test-use ledger, the `[compare]` block frozen at the first test use, the preregistration
//!   when there is one, and, on request, the fork's diff;
//! * `audit`: a `synaptext audit` record of a decoder that is not ours (docs/audit.md). Text examples are emptied and
//!   local paths cut to file names before it is packaged.
//!
//! Nothing is uploaded, and nothing is written into a checkout unless `--out` points there. A refusal writes nothing.
//! What `synaptext check` verifies and what stays self-reported is in each submission's CHECKLIST.md (`checklist`) and in
//! docs/submit.md. Submissions never enter results/, `synaptext report` or results/index.*.

pub mod pages;
pub mod recompute;

use crate::dev::project::CompareChoice;
use crate::dev::{compare, fork, ledger, prereg, project, resolve, tune};
use crate::output::Doc;
use crate::paths::Paths;
use crate::protocol::{sha256_hex, ATTESTATION};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// The community submissions, relative to the checkout: beside the bench's own records, apart from them.
pub const DIR: &str = "results/submissions";
pub const SCHEMA: &str = "synaptext.submission/1";
pub const MANIFEST: &str = "submission.toml";
pub const SUMS: &str = "SHA256SUMS";
pub const CHECKLIST: &str = "CHECKLIST.md";
pub const FROZEN: &str = "frozen_compare.json";
pub const PREREG: &str = "preregistration.json";
pub const FORK_PATCH: &str = "fork.patch";
/// The largest file a submission may hold: per-unit scores are KB to a few MB.
pub const MAX_FILE: u64 = 5 * 1024 * 1024;
/// The longest string a JSON file of a submission may hold. Generated descriptions in records are well under 200
/// characters; a dump of text is not.
pub const MAX_STRING: usize = 500;
pub const MAX_TITLE: usize = 200;
pub const MAX_NOTES: usize = 500;
/// Keys whose strings would be text of the data (predictions, references, sentences). Such a key may hold an
/// object (an audit's `inputs.predictions` is a path and a hash), never a string or a list of strings.
pub const TEXT_KEYS: [&str; 20] = [
    "text",
    "texts",
    "prediction",
    "predictions",
    "pred",
    "preds",
    "y_pred",
    "y_true",
    "reference",
    "references",
    "hypothesis_text",
    "hypotheses",
    "sentence",
    "sentences",
    "target_text",
    "label_text",
    "transcript",
    "generated",
    "decoded",
    "content",
];
pub const TIERS: [&str; 3] = ["submitted", "recomputed", "verified"];
pub const KINDS: [&str; 2] = ["dev", "audit"];
/// The licences a submission may declare: CC BY 4.0 (the default, as LICENSES/CC-BY-4.0.txt) or CC0 1.0, so that every row
/// of the community results can be shared under CC BY 4.0 (CONTRIBUTING.md, "Licence of contributions").
pub const LICENCES: [&str; 2] = ["CC-BY-4.0", "CC0-1.0"];

/// Why a declared licence is refused (None: it is one of LICENCES).
pub fn licence_problem(licence: &str) -> Option<String> {
    if licence.trim().is_empty() {
        Some("no licence declared".into())
    } else if LICENCES.contains(&licence) {
        None
    } else {
        Some(format!(
            "licence {licence:?}: a submission is shared under {} (the default) or {}, so that it can be \
             redistributed with the results under CC BY 4.0",
            LICENCES[0], LICENCES[1]
        ))
    }
}
/// The files every dev submission holds; `preregistration.json` and `fork.patch` are optional.
pub const DEV_FILES: [&str; 10] = [
    MANIFEST,
    "record.json",
    "units.jsonl.gz",
    "anchor/record.json",
    "anchor/units.jsonl.gz",
    "resolved.json",
    "compare.json",
    "ledger.jsonl",
    FROZEN,
    CHECKLIST,
];
pub const DEV_OPTIONAL: [&str; 3] = [PREREG, FORK_PATCH, TUNE_RESULT];
/// The result of the tune that chose a tuned config's knobs on val (`dev/tune.rs`): included for a tuned config.
pub const TUNE_RESULT: &str = "tune_result.json";
pub const AUDIT_FILES: [&str; 3] = [MANIFEST, "record.json", CHECKLIST];
/// The input controls an audit submission needs at least one of (docs/audit.md, `control_<name>`).
pub const AUDIT_CONTROLS: [&str; 4] = ["noise", "zero", "shuffled_input", "shuffled_train"];
/// Of these, a generation audit needs at least one (evaluation rule 5, docs/protocol.md section 3).
pub const GENERATION_CONTROLS: [&str; 2] = ["noise", "zero"];
/// The units sidecar's row keys, sorted (docs/design/dev-layer.md 3.11).
const ROW_KEYS: [&str; 5] = ["cell", "id", "participant", "scores", "seed"];
const OS_CLUTTER: [&str; 3] = [".DS_Store", "Thumbs.db", "desktop.ini"];

// ----------------------------------------------------------------------------------------------------- manifest

/// `submission.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub kind: String,
    pub family: String,
    pub slug: String,
    pub title: String,
    /// The licence the submitter declares for the files: one of LICENCES (CC-BY-4.0, as for results/, or CC0-1.0).
    pub licence: String,
    pub created_utc: String,
    /// `submitted`: the files pass `synaptext check`. `recomputed`: `synaptext recompute --mark` found the comparison
    /// the same from the per-unit scores. `verified` comes later (docs/submit.md).
    pub tier: String,
    pub synaptext_version: String,
    /// The submitter's handle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submitter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bench_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<ProtocolRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<CodeRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<AuditRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProtocolRef {
    pub id: String,
    pub sha256: String,
    pub manifest_sha256: String,
}

/// A dev run's code and lineage.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CodeRef {
    pub method: String,
    pub project: String,
    pub config: String,
    pub run_id: String,
    pub anchor_run_id: String,
    /// `owner/repo@sha` of the pinned upstream code.
    pub upstream: String,
    pub upstream_tree: String,
    #[serde(default)]
    pub protected_declared: Vec<String>,
    /// Whether `fork.patch` is included.
    #[serde(default)]
    pub fork_patch: bool,
    /// Whether `preregistration.json` is included.
    #[serde(default)]
    pub preregistered: bool,
    /// Where the fork can be fetched (its `origin`, or `--fork-url`), as `public_remote` gives it; none for a run
    /// without a fork.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_remote: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_remote: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_commit: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AuditRef {
    pub label: String,
    pub run_id: String,
    pub task: String,
    pub metric: String,
    pub held_out_unit: String,
    /// sha256 of the audit record as `synaptext audit` wrote it, before the redactions.
    pub source_sha256: String,
    /// JSON pointers of the fields emptied (text examples) or cut to a file name (local paths).
    #[serde(default)]
    pub redacted: Vec<String>,
}

// --------------------------------------------------------------------------------------------------------- args

#[derive(clap::Args, Debug)]
pub struct SubmitArgs {
    /// A dev run (`<project>/records/<config>/<run_id>`, or its `test/` dir) or a `synaptext audit` record (.json).
    pub target: PathBuf,
    /// The licence you grant for the files: CC-BY-4.0 (the default, as the bench's own records) or CC0-1.0.
    #[arg(long, default_value = LICENCES[0])]
    pub licence: String,
    /// A one-line title (default: the config, or the audit's label).
    #[arg(long)]
    pub title: Option<String>,
    /// The directory name under results/submissions/<family>/: lower-case letters, digits and '-' (default: from the run).
    #[arg(long)]
    pub slug: Option<String>,
    /// Your handle, shown with the result.
    #[arg(long)]
    pub submitter: Option<String>,
    /// A short note shown with the result (at most 500 characters; no data text).
    #[arg(long)]
    pub notes: Option<String>,
    /// Where the fork can be fetched (default: the fork's `origin` remote).
    #[arg(long)]
    pub fork_url: Option<String>,
    /// Include the fork's diff against the pinned upstream as fork.patch, for review.
    #[arg(long)]
    pub include_diff: bool,
    /// The family an audit submission is filed under (default: audit). A dev run uses its record's family.
    #[arg(long)]
    pub family: Option<String>,
    /// Write the submission here (default: ./submission/<family>/<slug>). It must not exist, or be empty.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// `synaptext submit`.
pub fn cmd(paths: &Paths, a: &SubmitArgs, json_out: bool) -> Result<Doc> {
    if let Some(p) = licence_problem(&a.licence) {
        bail!("--licence: {p}");
    }
    let (dir, m) = if a.target.is_file() {
        let rec = compare::read_json(&a.target)?;
        if rec["kind"] != json!("audit") {
            bail!(
                "{}: a file must be a `synaptext audit` record (kind \"audit\"); for a dev run give its run dir",
                a.target.display()
            );
        }
        let source = std::fs::read(&a.target)?;
        let family = a.family.clone().unwrap_or_else(|| "audit".into());
        if !slug_ok(&family) && !family.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
            bail!("--family {family:?}: lower-case letters, digits, '_' or '-'");
        }
        let slug =
            slug_or_default(a.slug.as_deref(), &format!("{}-{}", str_at(&rec, "/method"), str_at(&rec, "/run_id")))?;
        let out = out_dir(a, &family, &slug)?;
        let base = base_manifest(paths, a, &family, &slug, &str_at(&rec, "/method"));
        let m = package_audit(&paths.repo, &rec, &source, &base, &out)?;
        (out, m)
    } else {
        if a.family.is_some() {
            bail!("--family is for audit records; a dev run is filed under its record's family");
        }
        let inputs = gather_dev(paths, a)?;
        if str_at(&inputs.record, "/family") == crate::zoo::EXAMPLE_FAMILY {
            bail!(
                "{}: a run of the example card {}, a baseline of the bench and not a published method; example runs are \
                 not submitted",
                a.target.display(),
                str_at(&inputs.record, "/method")
            );
        }
        let slug = slug_or_default(
            a.slug.as_deref(),
            &format!("{}-{}", str_at(&inputs.record, "/config"), str_at(&inputs.record, "/run_id")),
        )?;
        let family = str_at(&inputs.record, "/family");
        let out = out_dir(a, &family, &slug)?;
        let base = base_manifest(paths, a, &family, &slug, &str_at(&inputs.record, "/config"));
        let m = package_dev(&paths.repo, &inputs, &base, &out)?;
        (out, m)
    };
    if !json_out {
        println!(
            "wrote {} ({} submission {}/{}); `synaptext check` passes on it. Copy it to results/submissions/{}/{}/ in your fork of \
             the bench and open a pull request (docs/submit.md).",
            dir.display(),
            m.kind,
            m.family,
            m.slug,
            m.family,
            m.slug
        );
    }
    Ok(Doc::ok(json!({
        "command": "submit", "ok": true, "kind": m.kind, "family": m.family, "slug": m.slug,
        "dir": dir.display().to_string(), "tier": m.tier, "files": listed(&dir)?,
    })))
}

/// The fields every manifest shares, before the kind fills in its own.
fn base_manifest(paths: &Paths, a: &SubmitArgs, family: &str, slug: &str, default_title: &str) -> Manifest {
    Manifest {
        schema: SCHEMA.into(),
        kind: String::new(),
        family: family.into(),
        slug: slug.into(),
        title: a.title.clone().unwrap_or_else(|| default_title.to_string()),
        licence: a.licence.clone(),
        created_utc: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        tier: "submitted".into(),
        synaptext_version: env!("CARGO_PKG_VERSION").into(),
        submitter: a.submitter.clone(),
        bench_commit: fork::git(&paths.repo, &["rev-parse", "HEAD"]).ok(),
        notes: a.notes.clone(),
        protocol: None,
        code: None,
        audit: None,
    }
}

fn out_dir(a: &SubmitArgs, family: &str, slug: &str) -> Result<PathBuf> {
    let out = a.out.clone().unwrap_or_else(|| PathBuf::from("submission").join(family).join(slug));
    if out.exists() && std::fs::read_dir(&out).map(|mut d| d.next().is_some()).unwrap_or(true) {
        bail!("{} exists and is not empty; give another --out or --slug", out.display());
    }
    if let Some(p) = place_problem(&out, family, slug) {
        bail!("{p}");
    }
    Ok(out)
}

/// Why a submission `family`/`slug` cannot be written to `out`: inside a checkout's results/submissions/, `synaptext
/// check` refuses a directory that is not the `<family>/<slug>` its submission.toml names. Anywhere else it is free.
fn place_problem(out: &Path, family: &str, slug: &str) -> Option<String> {
    let out = crate::paths::absolute(out);
    let tree = out.ancestors().find(|p| p.join("pipeline/experiments.toml").is_file())?.join(DIR);
    let place = out.strip_prefix(&tree).ok()?;
    (place != Path::new(family).join(slug)).then(|| {
        format!(
            "--out {}: this submission is {family}/{slug}, and `synaptext check` refuses it anywhere in {DIR}/ but in \
             {DIR}/{family}/{slug}. Give the directory's name as --slug (and, for an audit record, its family as \
             --family), or another --out",
            out.display()
        )
    })
}

/// Lower-case letters, digits and '-', 1 to 80 characters, not starting or ending with '-'.
pub fn slug_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 80
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !s.starts_with('-')
        && !s.ends_with('-')
}

fn slug_or_default(given: Option<&str>, from: &str) -> Result<String> {
    if let Some(s) = given {
        if !slug_ok(s) {
            bail!("--slug {s:?}: lower-case letters, digits and '-', at most 80 characters");
        }
        return Ok(s.to_string());
    }
    let mut s: String =
        from.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let s: String = s.trim_matches('-').chars().take(80).collect();
    let s = s.trim_end_matches('-').to_string();
    if !slug_ok(&s) {
        bail!("cannot make a slug from {from:?}; give --slug");
    }
    Ok(s)
}

/// The fork a dev run's code came from, or None for a run of the pinned upstream with knob changes. Such a run's
/// record also names its code directory (`lineage.code.src`, the bench's patched worktree), so the fork is decided by
/// `lineage.code.fork`, as `validate` decides it.
fn fork_src(record: &Value) -> Option<PathBuf> {
    record.pointer("/lineage/code/fork").filter(|f| !f.is_null())?;
    record.pointer("/lineage/code/src").and_then(Value::as_str).map(PathBuf::from)
}

/// The trials of a tune result that ran (or started) but have no start line in the ledger.
fn tune_missing(result: &Value, entries: &[ledger::Entry]) -> Vec<u64> {
    let name = result["tune"].as_str().unwrap_or_default();
    result["trials"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| t["status"] != json!("not_run"))
        .filter_map(|t| t["trial"].as_u64())
        .filter(|k| !ledger::trial_started(entries, name, *k as u32))
        .collect()
}

/// `url` cut around its user part, `<scheme>://<user part>@<host>…`: what precedes the part, the part, and what follows
/// its '@'. None for a URL without one and for git's `git@host:owner/repo` form.
fn user_part(url: &str) -> Option<(&str, &str, &str)> {
    let start = url.find("://")? + 3;
    let end = url[start..].find(['/', '?', '#']).map_or(url.len(), |i| start + i);
    let at = start + url[start..end].rfind('@')?;
    Some((&url[..start], &url[start..at], &url[at + 1..]))
}

/// A git remote as a submission names it: an http(s) URL without its user part, which often holds a token. An ssh
/// remote keeps its login name, without which it cannot be fetched.
fn public_remote(url: &str) -> String {
    match user_part(url) {
        Some((scheme, _, rest)) if ["http://", "https://"].iter().any(|s| scheme.eq_ignore_ascii_case(s)) => {
            format!("{scheme}{rest}")
        }
        _ => url.to_string(),
    }
}

fn str_at(v: &Value, ptr: &str) -> String {
    v.pointer(ptr).and_then(Value::as_str).unwrap_or_default().to_string()
}

// -------------------------------------------------------------------------------------------------- dev: gather

/// Everything a dev submission is made of, read from the project and the workspace.
pub struct DevInputs {
    pub eval_dir: PathBuf,
    pub record: Value,
    pub anchor_dir: PathBuf,
    /// The resolved config the test evaluation read.
    pub resolved: PathBuf,
    /// `{"request", "result", "preregistration"}` of `synaptext compare --split test`, with local dirs made relative.
    pub compare: Value,
    /// The project's state dir (`.bench/`): the ledger, the frozen block, the preregistration.
    pub state: PathBuf,
    pub project: String,
    pub project_remote: Option<String>,
    pub project_commit: Option<String>,
    pub fork_remote: Option<String>,
    /// `git diff --binary synaptext/upstream HEAD` of the fork, with `--include-diff`.
    pub patch: Option<Vec<u8>>,
}

fn gather_dev(paths: &Paths, a: &SubmitArgs) -> Result<DevInputs> {
    let eval_dir = compare::eval_dir(&a.target, "test")?;
    let record = compare::read_json(&eval_dir.join("record.json"))?;
    // the record's own refusals first, before the comparison runs
    let why = dev_refusals(&paths.repo, &record, &eval_dir);
    if !why.is_empty() {
        bail!("cannot submit {}:\n  - {}", eval_dir.display(), why.join("\n  - "));
    }
    let run_dir = eval_dir.parent().context("the evaluation dir has no parent")?.to_path_buf();
    let proj = project::Project::find(&run_dir)?;
    let config = str_at(&record, "/config");
    let run_id = str_at(&record, "/run_id");
    // the resolved config the test evaluation read: its sha256 is the record's lineage.config.resolved_sha256
    let want = str_at(&record, "/lineage/config/resolved_sha256");
    let mut candidates = vec![run_dir.join("resolved.json")];
    if let Ok(runs) = paths.runs() {
        let raw = runs.join("_dev").join(&proj.file.name).join(&config).join(&run_id);
        candidates.push(raw.join("resolved.test.json"));
        candidates.push(raw.join("resolved.json"));
    }
    let resolved = candidates
        .iter()
        .find(|p| std::fs::read(p).map(|b| sha256_hex(&b) == want).unwrap_or(false))
        .cloned()
        .with_context(|| {
            format!(
                "no resolved config with the record's resolved_sha256 {want} (looked at {})",
                candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
            )
        })?;
    // the comparison, run here by the code `synaptext compare` runs
    let (doc, _) = compare::cmd(
        paths,
        &compare::Args { run: eval_dir.clone(), split: "test".into(), against: None, exploratory: false },
    )
    .context("synaptext compare --split test")?;
    let anchor_dir = PathBuf::from(doc.value["against"].as_str().unwrap_or_default());
    let cmp = shared_comparison(&paths.repo, &doc.value);
    let fork_dir = fork_src(&record);
    let mut fork_remote = a.fork_url.clone();
    let mut patch = None;
    match &fork_dir {
        Some(f) => {
            let s = fork::inspect(f)?;
            if !s.clean {
                bail!(
                    "fork {}: uncommitted changes ({}); commit them first",
                    f.display(),
                    fork::dirty_summary(&s.dirty)
                );
            }
            if Some(s.commit.as_str()) != record.pointer("/lineage/code/commit").and_then(Value::as_str) {
                bail!(
                    "fork {}: HEAD {} is not the commit the run used ({})",
                    f.display(),
                    s.commit,
                    record["lineage"]["code"]["commit"]
                );
            }
            if fork_remote.is_none() {
                fork_remote = fork::git(f, &["remote", "get-url", "origin"]).ok().filter(|u| !u.is_empty());
            }
            if a.include_diff {
                let out = std::process::Command::new("git")
                    .arg("-C")
                    .arg(f)
                    .args(["diff", "--binary", fork::upstream_tag(f), "HEAD"])
                    .output()
                    .context("running git diff")?;
                patch = Some(out.stdout);
            }
        }
        None if a.include_diff => {
            bail!("--include-diff: the run has no fork (its code is the pinned upstream with knob changes)")
        }
        None => {}
    }
    Ok(DevInputs {
        eval_dir,
        record,
        anchor_dir,
        resolved,
        compare: cmp,
        state: proj.state(),
        project: proj.file.name.clone(),
        project_remote: fork::git(&proj.dir, &["remote", "get-url", "origin"]).ok().filter(|u| !u.is_empty()),
        project_commit: fork::git(&proj.dir, &["rev-parse", "HEAD"]).ok(),
        fork_remote,
        patch,
    })
}

/// The parts of `synaptext compare`'s document a submission holds, without this machine's paths: the arms' directories
/// become `.` and `anchor`, and the split manifest is named from the checkout's root.
fn shared_comparison(repo: &Path, doc: &Value) -> Value {
    let mut cmp = json!({
        "request": doc["request"], "result": doc["result"], "preregistration": doc["preregistration"],
        "tuning": doc["tuning"],
    });
    relativise(&mut cmp, doc["variant"].as_str().unwrap_or_default(), ".");
    relativise(&mut cmp, doc["against"].as_str().unwrap_or_default(), "anchor");
    if let Some(p) = cmp.pointer_mut("/request/protocol/manifest/path") {
        let path = PathBuf::from(p.as_str().unwrap_or_default());
        let name = || PathBuf::from(path.file_name().unwrap_or_default());
        *p = json!(path.strip_prefix(repo).map(Path::to_path_buf).unwrap_or_else(|_| name()).display().to_string());
    }
    cmp
}

/// Replaces every string equal to `from` (a local directory) with `to`.
fn relativise(v: &mut Value, from: &str, to: &str) {
    if from.is_empty() {
        return;
    }
    match v {
        Value::String(s) if s == from => *s = to.into(),
        Value::Array(a) => a.iter_mut().for_each(|x| relativise(x, from, to)),
        Value::Object(o) => o.values_mut().for_each(|x| relativise(x, from, to)),
        _ => {}
    }
}

// ------------------------------------------------------------------------------------------------- dev: package

/// Why a dev test evaluation cannot be submitted (empty: it can). `synaptext check` applies the same rules to the
/// packaged record.
pub fn dev_refusals(repo: &Path, rec: &Value, eval_dir: &Path) -> Vec<String> {
    let mut why = Vec::new();
    if rec["kind"] != json!("dev") {
        return vec![format!("not a dev record (kind {})", rec["kind"])];
    }
    if rec["split"] != json!("test") {
        why.push(format!(
            "the record is the {} evaluation; submit the test evaluation (`synaptext test`)",
            rec["split"]
        ));
    }
    if rec["smoke"] == json!(true) {
        why.push("a smoke run".into());
    }
    if rec.pointer("/lineage/kind") != Some(&json!("variant")) {
        why.push("not a variant run (an anchor is the method as pinned)".into());
    }
    let guards_ok = rec.pointer("/guards/ok") == Some(&json!(true))
        && rec.pointer("/guards/failed").and_then(Value::as_array).is_some_and(Vec::is_empty);
    if !guards_ok {
        why.push(format!("guards failed: {}", rec.pointer("/guards/failed").unwrap_or(&Value::Null)));
    }
    if !rec["comparison"].as_array().is_some_and(Vec::is_empty) {
        why.push("the record has comparison rows (a dev record has none)".into());
    }
    why.extend(protocol_problems(repo, rec));
    let units = eval_dir.join(rec.pointer("/units/path").and_then(Value::as_str).unwrap_or("units.jsonl.gz"));
    match std::fs::read(&units) {
        Err(_) => why.push(format!("the per-unit sidecar {} is missing", units.display())),
        Ok(b) => {
            if Some(sha256_hex(&b).as_str()) != rec.pointer("/units/sha256").and_then(Value::as_str) {
                why.push(format!("{}: sha256 is not the record's units.sha256", units.display()));
            }
            if b.len() as u64 > MAX_FILE {
                why.push(format!("{}: {} bytes, more than {MAX_FILE}", units.display(), b.len()));
            }
        }
    }
    let code = &rec["lineage"]["code"];
    let strs = |v: &Value| -> BTreeSet<String> {
        v.as_array().into_iter().flatten().filter_map(Value::as_str).map(String::from).collect()
    };
    let undeclared: Vec<String> =
        strs(&code["protected_paths_touched"]).difference(&strs(&code["declared"])).cloned().collect();
    if !undeclared.is_empty() {
        why.push(format!("protected paths edited without a declaration: {undeclared:?}"));
    }
    if rec.pointer("/lineage/config/compare_sha256").and_then(Value::as_str).is_none() {
        why.push("the record has no frozen [compare] block (lineage.config.compare_sha256)".into());
    }
    why
}

/// The protocol the record names: a shared one, current in this checkout; attestation, seeds and required controls.
fn protocol_problems(repo: &Path, rec: &Value) -> Vec<String> {
    let mut why = Vec::new();
    let pid = str_at(rec, "/protocol/id");
    let (p, sha, _) = match resolve::load_protocol(repo, &pid) {
        Ok(x) => x,
        Err(e) => {
            return vec![format!(
                "protocol {pid:?}: {e:#} (only the shared protocols of pipeline/protocols/ are accepted)"
            )]
        }
    };
    if rec.pointer("/protocol/sha256").and_then(Value::as_str) != Some(sha.as_str()) {
        why.push(format!(
            "pipeline/protocols/{pid}.toml has changed since the run (sha256 {sha}); a locked protocol changes only as a new \
             version"
        ));
    }
    if rec.pointer("/protocol/manifest_sha256").and_then(Value::as_str) != Some(p.split.sha256.as_str()) {
        why.push(format!("the record's split manifest sha256 is not protocol {pid}'s ({})", p.split.sha256));
    }
    if let Some(min) = &p.attestation {
        let rank = |l: &str| ATTESTATION.iter().position(|x| *x == l);
        let have = str_at(rec, "/attestation/level");
        if rank(&have).is_none() || rank(&have) < rank(min) {
            why.push(format!("attestation {have:?} is below the protocol's {min:?}"));
        }
    }
    let seeds = rec["seeds"].as_array().map_or(0, Vec::len);
    if (seeds as u64) < u64::from(p.compare.seeds_min) {
        why.push(format!("{seeds} seed(s); the protocol needs at least {}", p.compare.seeds_min));
    }
    // the protocol's prefix (`cls` for classify, `ar` for autoregressive), as the dev record and compare name the cells
    for c in &p.controls.required {
        let cell = format!("{}_{c}", p.cell_prefix());
        if rec["summary"].get(&cell).is_none() {
            why.push(format!("the required control {c} has no cell {cell} in the record's summary"));
        }
    }
    why
}

/// Writes a dev submission to `out`, after the refusal rules, and checks the result as `synaptext check` does. On any
/// refusal or problem nothing is left at `out`.
pub fn package_dev(repo: &Path, inputs: &DevInputs, base: &Manifest, out: &Path) -> Result<Manifest> {
    let rec = &inputs.record;
    let mut why = dev_refusals(repo, rec, &inputs.eval_dir);
    let anchor = compare::read_json(&inputs.anchor_dir.join("record.json"))?;
    if anchor.pointer("/lineage/kind") != Some(&json!("anchor")) || anchor["split"] != json!("test") {
        why.push(format!("{}: not an anchor's test evaluation", inputs.anchor_dir.display()));
    }
    if !inputs.anchor_dir.join("units.jsonl.gz").is_file() {
        why.push(format!("the anchor's per-unit sidecar is missing under {}", inputs.anchor_dir.display()));
    }
    let entries = ledger::read(&inputs.state)?;
    let run_id = str_at(rec, "/run_id");
    let config = str_at(rec, "/config");
    if !entries.iter().any(|e| e.run_id == run_id && e.config == config && e.split == "test" && e.kind == "variant") {
        why.push(format!("the project's test-use ledger has no test use of run {run_id}"));
    }
    let frozen = inputs.state.join(ledger::FROZEN_DIR).join(format!("{config}.json"));
    if !frozen.is_file() {
        why.push(format!("no [compare] block frozen at the first test use ({})", frozen.display()));
    }
    let result = &inputs.compare["result"];
    if result["ok"] != json!(true) {
        why.push(format!("synaptext compare gave no result: {}", result.get("error").unwrap_or(&Value::Null)));
    } else if result["exit_code"] == json!(5) {
        why.push(format!("synaptext compare: the evidence is invalid: {}", result["reasons"]));
    }
    if !why.is_empty() {
        bail!("cannot submit {}:\n  - {}", inputs.eval_dir.display(), why.join("\n  - "));
    }
    // a tuned config: its tune's result, every trial of which the ledger counts
    let resolved: Value = serde_json::from_slice(&std::fs::read(&inputs.resolved)?)?;
    let mut tune_file = None;
    if let Some(name) = resolved["tune"]["name"].as_str() {
        let f = inputs.state.join(tune::DIR).join(name).join(tune::RESULT);
        match std::fs::read(&f) {
            Ok(b) => {
                let r: Value = serde_json::from_slice(&b)?;
                if resolved["tune"]["result_sha256"] != json!(sha256_hex(&b)) {
                    why.push(format!("{}: not the result the config's [tune] block names", f.display()));
                }
                let missing = tune_missing(&r, &entries);
                if !missing.is_empty() {
                    why.push(format!("the ledger lacks the start lines of trial(s) {missing:?} of tune {name}"));
                }
                tune_file = Some(b);
            }
            Err(_) => {
                why.push(format!("the config was chosen by tune {name}, whose result is missing ({})", f.display()))
            }
        }
    }
    // compare.json written before tuning was counted has no count; one that has it must be the ledger's
    if inputs.compare.get("tuning").is_some()
        && inputs.compare["tuning"] != ledger::tuning(&entries, resolved["tune"]["name"].as_str())
    {
        why.push("synaptext compare's tuning count is not the ledger's".into());
    }
    if !why.is_empty() {
        bail!("cannot submit {}:\n  - {}", inputs.eval_dir.display(), why.join("\n  - "));
    }
    let prereg_file = prereg::path(&inputs.state, &config);
    let code = &rec["lineage"]["code"];
    let has_fork = code.get("fork").is_some_and(|f| !f.is_null());
    let mut m = base.clone();
    m.kind = "dev".into();
    m.protocol = Some(ProtocolRef {
        id: str_at(rec, "/protocol/id"),
        sha256: str_at(rec, "/protocol/sha256"),
        manifest_sha256: str_at(rec, "/protocol/manifest_sha256"),
    });
    m.code = Some(CodeRef {
        method: str_at(rec, "/method"),
        project: inputs.project.clone(),
        config,
        run_id,
        anchor_run_id: str_at(&anchor, "/run_id"),
        upstream: str_at(rec, "/lineage/base/upstream"),
        upstream_tree: str_at(rec, "/lineage/base/upstream_tree"),
        protected_declared: code["declared"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect(),
        fork_patch: inputs.patch.is_some(),
        preregistered: prereg_file.is_file(),
        fork_remote: inputs.fork_remote.as_deref().filter(|_| has_fork).map(public_remote),
        fork_head: code["commit"].as_str().filter(|_| has_fork).map(String::from),
        diff_sha256: code["diff_sha256"].as_str().filter(|_| has_fork).map(String::from),
        project_remote: inputs.project_remote.as_deref().map(public_remote),
        project_commit: inputs.project_commit.clone(),
    });
    let units = rec.pointer("/units/path").and_then(Value::as_str).unwrap_or("units.jsonl.gz");
    let mut files: Vec<(String, Vec<u8>)> = vec![
        ("record.json".into(), std::fs::read(inputs.eval_dir.join("record.json"))?),
        ("units.jsonl.gz".into(), std::fs::read(inputs.eval_dir.join(units))?),
        ("anchor/record.json".into(), std::fs::read(inputs.anchor_dir.join("record.json"))?),
        ("anchor/units.jsonl.gz".into(), std::fs::read(inputs.anchor_dir.join("units.jsonl.gz"))?),
        ("resolved.json".into(), std::fs::read(&inputs.resolved)?),
        ("compare.json".into(), (serde_json::to_string_pretty(&inputs.compare)? + "\n").into_bytes()),
        ("ledger.jsonl".into(), std::fs::read(inputs.state.join(ledger::LEDGER))?),
        (FROZEN.into(), std::fs::read(&frozen)?),
    ];
    if prereg_file.is_file() {
        files.push((PREREG.into(), std::fs::read(&prereg_file)?));
    }
    if let Some(p) = &inputs.patch {
        files.push((FORK_PATCH.into(), p.clone()));
    }
    if let Some(b) = tune_file {
        files.push((TUNE_RESULT.into(), b));
    }
    write_submission(repo, &m, files, out)?;
    Ok(m)
}

/// Writes the files, the manifest, the checklist and SHA256SUMS, then runs `validate`; removes `out` again when
/// it finds a problem.
fn write_submission(repo: &Path, m: &Manifest, mut files: Vec<(String, Vec<u8>)>, out: &Path) -> Result<()> {
    files.push((MANIFEST.into(), toml::to_string(m)?.into_bytes()));
    files.push((CHECKLIST.into(), checklist(m).into_bytes()));
    files.sort();
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let mut sums = String::new();
    for (name, bytes) in &files {
        let p = out.join(name);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(&p, bytes).with_context(|| format!("writing {}", p.display()))?;
        sums.push_str(&format!("{}  {name}\n", sha256_hex(bytes)));
    }
    std::fs::write(out.join(SUMS), sums)?;
    let problems = validate(repo, out, Some((&m.family, &m.slug)));
    if !problems.is_empty() {
        let _ = std::fs::remove_dir_all(out);
        bail!("the packaged submission does not pass the checks:\n  - {}", problems.join("\n  - "));
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- audit: package

/// Why an audit record cannot be submitted (empty: it can).
pub fn audit_refusals(rec: &Value) -> Vec<String> {
    if rec["kind"] != json!("audit") {
        return vec![format!("not an audit record (kind {})", rec["kind"])];
    }
    let mut why = Vec::new();
    let checks: BTreeMap<&str, &Value> =
        rec["checks"].as_array().into_iter().flatten().filter_map(|c| c["id"].as_str().map(|id| (id, c))).collect();
    let ran = |id: &str| checks.get(id).is_some_and(|c| matches!(c["status"].as_str(), Some("pass" | "fail" | "warn")));
    if !ran("split_leakage") {
        why.push("the split_leakage check did not run (give the audit the split)".into());
    }
    let null = if rec["task"] == json!("retrieval") { "retrieval_chance" } else { "permutation_null" };
    if !ran(null) {
        why.push(format!("the {null} check did not run"));
    }
    let control = |c: &&str| ran(&format!("control_{c}")) && rec.pointer(&format!("/summary/controls/{c}")).is_some();
    if !AUDIT_CONTROLS.iter().any(&control) {
        why.push(format!("no input control was run (one of {})", AUDIT_CONTROLS.join(", ")));
    } else if rec["task"] == json!("generation") && !GENERATION_CONTROLS.iter().any(control) {
        // `synaptext audit` lists its `input_controls` check only when both are missing, as skipped
        why.push(format!("generation: no {} control was run", GENERATION_CONTROLS.join(" or ")));
    }
    for k in ["run_id", "method", "metric", "held_out_unit"] {
        if rec[k].as_str().is_none_or(str::is_empty) {
            why.push(format!("the record has no {k}"));
        }
    }
    why
}

/// Empties an audit record's text examples (the sentences a generation audit found in both train and test) and cuts
/// local paths to their file names. Returns the JSON pointers it changed.
pub fn redact_audit(rec: &mut Value) -> Vec<String> {
    let mut done = Vec::new();
    let empty = |v: Option<&mut Value>, at: String, done: &mut Vec<String>| {
        if let Some(ex) = v {
            if ex.as_array().is_some_and(|a| !a.is_empty()) {
                *ex = json!([]);
                done.push(at);
            }
        }
    };
    empty(
        rec.pointer_mut("/split_leakage/per_unit/text/examples"),
        "/split_leakage/per_unit/text/examples".into(),
        &mut done,
    );
    if let Some(cs) = rec["checks"].as_array_mut() {
        for (i, c) in cs.iter_mut().enumerate() {
            if c["id"] == json!("sentence_overlap") {
                empty(c.pointer_mut("/detail/examples"), format!("/checks/{i}/detail/examples"), &mut done);
            }
        }
    }
    cut_paths(rec, "", &mut done);
    done
}

fn cut_paths(v: &mut Value, at: &str, done: &mut Vec<String>) {
    match v {
        Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                let here = format!("{at}/{k}");
                match x {
                    Value::String(s)
                        if matches!(k.as_str(), "path" | "file" | "raw_dir" | "dir") && s.contains(['/', '\\']) =>
                    {
                        *s = s.rsplit(['/', '\\']).next().unwrap_or_default().to_string();
                        done.push(here);
                    }
                    _ => cut_paths(x, &here, done),
                }
            }
        }
        Value::Array(a) => {
            for (i, x) in a.iter_mut().enumerate() {
                cut_paths(x, &format!("{at}/{i}"), done);
            }
        }
        _ => {}
    }
}

pub fn package_audit(repo: &Path, rec: &Value, source: &[u8], base: &Manifest, out: &Path) -> Result<Manifest> {
    let why = audit_refusals(rec);
    if !why.is_empty() {
        bail!("cannot submit this audit record:\n  - {}", why.join("\n  - "));
    }
    let mut r = rec.clone();
    let redacted = redact_audit(&mut r);
    let mut m = base.clone();
    m.kind = "audit".into();
    m.audit = Some(AuditRef {
        label: str_at(rec, "/method"),
        run_id: str_at(rec, "/run_id"),
        task: str_at(rec, "/task"),
        metric: str_at(rec, "/metric"),
        held_out_unit: str_at(rec, "/held_out_unit"),
        source_sha256: sha256_hex(source),
        redacted,
    });
    let files = vec![("record.json".to_string(), (serde_json::to_string_pretty(&r)? + "\n").into_bytes())];
    write_submission(repo, &m, files, out)?;
    Ok(m)
}

// ------------------------------------------------------------------------------------------------------ checklist

/// CHECKLIST.md: what `synaptext check` verified, what is self-reported, and what the reviewer looks at. It is generated
/// from the manifest, and `synaptext check` holds the file to it.
pub fn checklist(m: &Manifest) -> String {
    let mut s = format!(
        "# Checklist: {} ({} submission {}/{})\n\nGenerated by `synaptext submit`; `synaptext check` holds this file to \
         submission.toml. Tier: `{}`. Details: docs/submit.md.\n\n## Verified by `synaptext check`\n\n",
        m.title, m.kind, m.family, m.slug, m.tier
    );
    let common = [
        "submission.toml has the schema, a declared licence, and the family and slug of its directory",
        "SHA256SUMS lists every file with its sha256, and no other file is present",
        "no file is larger than 5 MiB",
        "no JSON string is longer than 500 characters, and no data-text key (predictions, references, sentences) holds text",
    ];
    let dev = [
        "record.json is the variant's test evaluation: not a smoke run, guards passed, no comparison rows",
        "its protocol, the protocol's sha256 and its split manifest are the current ones in pipeline/protocols/",
        "its attestation level, seed count and required control cells meet the protocol",
        "units.jsonl.gz and anchor/units.jsonl.gz hash to their records' units.sha256, have units.n rows, and hold ids and numeric scores only",
        "the anchor shares the variant's protocol, label store, environment lock, base tree, seeds and anchor key",
        "resolved.json hashes to the record's resolved_sha256; frozen_compare.json is the [compare] block it was tested under",
        "ledger.jsonl has this run's test use, and its counts are compare.json's test_use",
        "compare.json names these two runs, the test split and the current protocol",
        "preregistration.json, when included, hashes to its sha256, covers the tested [compare] block, and the ledger shows whether it came before the first test use",
        "fork.patch, when included, hashes to the record's diff_sha256",
        "tune_result.json, for a config chosen by a tune, is the result its [tune] block names, the ledger has a start line for each of its trials, and compare.json's tuning count is the ledger's",
    ];
    let audit = [
        "record.json is a `synaptext audit` record with split_leakage, the null and at least one input control run",
        "its text examples are empty and its local paths are file names (the redactions are listed in submission.toml)",
    ];
    let mine: &[&str] = if m.kind == "dev" { &dev } else { &audit };
    for l in common.iter().chain(mine) {
        s.push_str(&format!("- [x] {l}\n"));
    }
    s.push_str("\n## Self-reported\n\n");
    let own: &[&str] = if m.kind == "dev" {
        &[
            "that training and evaluation ran as the record says (code, environment, GPU)",
            "that the test-use ledger is complete: it is cooperative (docs/design/dev-layer.md 3.9)",
            "the fork's change, unless fork.patch is included or the fork can be fetched",
            "the submitter's identity and the right to share these files under the declared licence",
        ]
    } else {
        &[
            "that the predictions, split and controls the audit read are the decoder's own",
            "that record.json is the record `synaptext audit` wrote (source_sha256 is the submitter's file, before redaction)",
            "the submitter's identity and the right to share these files under the declared licence",
        ]
    };
    for l in own {
        s.push_str(&format!("- {l}\n"));
    }
    s.push_str(
        "\n## For the reviewer\n\n- [ ] the title and notes describe the result and carry no data text\n- [ ] the \
         declared licence is acceptable\n",
    );
    if m.kind == "dev" {
        s.push_str("- [ ] the fork's change (fork.patch, or the fork at its head) matches the title\n");
        s.push_str("- [ ] any declared edit of a protected path is justified\n");
    }
    s
}

// ----------------------------------------------------------------------------------------------------- validate

/// `synaptext check`: every `results/submissions/<family>/<slug>/`. Problems are prefixed with the directory.
pub fn check_all(repo: &Path) -> Vec<String> {
    let mut err = Vec::new();
    for fam in entries(&repo.join(DIR)) {
        let f = name(&fam);
        if !fam.is_dir() {
            if f != "README.md" {
                err.push(format!("{DIR}/{f}: only family directories and README.md belong here"));
            }
            continue;
        }
        for sub in entries(&fam) {
            let s = name(&sub);
            if !sub.is_dir() {
                err.push(format!("{DIR}/{f}/{s}: only submission directories belong here"));
                continue;
            }
            err.extend(validate(repo, &sub, Some((&f, &s))).into_iter().map(|p| format!("{DIR}/{f}/{s}: {p}")));
        }
    }
    err
}

/// The problems of one submission directory (empty: it passes). `place` is its (family, slug) directory names.
pub fn validate(repo: &Path, dir: &Path, place: Option<(&str, &str)>) -> Vec<String> {
    let m: Manifest = match std::fs::read_to_string(dir.join(MANIFEST))
        .map_err(anyhow::Error::from)
        .and_then(|t| crate::legacy::from_toml(&t))
    {
        Ok(m) => m,
        Err(e) => return vec![format!("{MANIFEST}: {e:#}")],
    };
    let mut err = manifest_problems(&m, place);
    let present = listed(dir).unwrap_or_default();
    err.extend(file_problems(dir, &m, &present));
    if std::fs::read_to_string(dir.join(CHECKLIST)).ok().as_deref() != Some(checklist(&m).as_str()) {
        err.push(format!("{CHECKLIST} is not the one `synaptext submit` writes for this submission.toml"));
    }
    // no data text in any JSON file
    let mut json: BTreeMap<String, Value> = BTreeMap::new();
    for f in present.iter().filter(|f| f.ends_with(".json")) {
        let parsed = std::fs::read_to_string(dir.join(f))
            .map_err(anyhow::Error::from)
            .and_then(|t| serde_json::from_str::<Value>(&t).map_err(anyhow::Error::from));
        match parsed {
            Ok(v) => {
                text_problems(&v, "", &mut |p| err.push(format!("{f}: {p}")));
                json.insert(f.clone(), v);
            }
            Err(e) => err.push(format!("{f}: not JSON ({e})")),
        }
    }
    match m.kind.as_str() {
        "dev" => err.extend(dev_problems(repo, dir, &m, &json)),
        "audit" => err.extend(audit_problems(&m, &json)),
        _ => {}
    }
    err
}

fn manifest_problems(m: &Manifest, place: Option<(&str, &str)>) -> Vec<String> {
    let mut err = Vec::new();
    if crate::legacy::current(&m.schema) != SCHEMA {
        err.push(format!("schema {:?}, not {SCHEMA:?}", m.schema));
    }
    if !KINDS.contains(&m.kind.as_str()) {
        err.push(format!("kind {:?}: one of {}", m.kind, KINDS.join(", ")));
    }
    if !TIERS.contains(&m.tier.as_str()) {
        err.push(format!("tier {:?}: one of {}", m.tier, TIERS.join(", ")));
    } else if m.tier == "verified" {
        err.push(
            "tier \"verified\": set by a maintainer after a re-run on the bench's hardware, not yet available".into(),
        );
    } else if m.tier == "recomputed" && m.kind != "dev" {
        err.push(format!("tier \"recomputed\": an {} submission holds no per-unit scores to recompute", m.kind));
    }
    if !slug_ok(&m.slug) {
        err.push(format!("slug {:?}: lower-case letters, digits and '-', at most 80 characters", m.slug));
    }
    if let Some((f, s)) = place {
        if m.family != f || m.slug != s {
            err.push(format!("family/slug {}/{} is not its directory {f}/{s}", m.family, m.slug));
        }
    }
    if let Some(p) = licence_problem(&m.licence) {
        err.push(p);
    }
    if m.title.trim().is_empty() || m.title.chars().count() > MAX_TITLE {
        err.push(format!("title: 1 to {MAX_TITLE} characters"));
    }
    if m.notes.as_ref().is_some_and(|n| n.chars().count() > MAX_NOTES) {
        err.push(format!("notes: at most {MAX_NOTES} characters"));
    }
    for (k, v) in [("submitter", &m.submitter), ("bench_commit", &m.bench_commit)] {
        if v.as_ref().is_some_and(|x| x.chars().count() > 200) {
            err.push(format!("{k}: at most 200 characters"));
        }
    }
    if let Some(c) = &m.code {
        for (k, url) in [("fork_remote", &c.fork_remote), ("project_remote", &c.project_remote)] {
            // the URL itself is not printed: the message ends up in logs
            if url.as_deref().and_then(user_part).is_some_and(|(_, user, _)| user.contains(':')) {
                err.push(format!("code.{k}: the URL holds a password; revoke it, and name the remote without it"));
            }
        }
    }
    match m.kind.as_str() {
        "dev" if m.protocol.is_none() || m.code.is_none() || m.audit.is_some() => {
            err.push("a dev submission has [protocol] and [code], and no [audit]".into())
        }
        "audit" if m.audit.is_none() || m.code.is_some() || m.protocol.is_some() => {
            err.push("an audit submission has [audit], and no [code] or [protocol]".into())
        }
        _ => {}
    }
    err
}

/// SHA256SUMS against the files present, the allowed and required files, and the size limit.
fn file_problems(dir: &Path, m: &Manifest, present: &[String]) -> Vec<String> {
    let mut err = Vec::new();
    let sums = std::fs::read_to_string(dir.join(SUMS)).unwrap_or_default();
    if sums.trim().is_empty() {
        err.push(format!("{SUMS} is missing or empty"));
    }
    let mut named = BTreeSet::new();
    for (i, l) in sums.lines().enumerate() {
        let Some((h, n)) = l.split_once("  ") else {
            err.push(format!("{SUMS} line {}: not `<sha256>  <file>`", i + 1));
            continue;
        };
        named.insert(n.to_string());
        match std::fs::read(dir.join(n)) {
            Ok(b) if sha256_hex(&b) == h => {}
            Ok(_) => err.push(format!("{n}: sha256 is not the one in {SUMS}")),
            Err(_) => err.push(format!("{n}: listed in {SUMS} but missing")),
        }
    }
    let (required, optional): (&[&str], &[&str]) =
        if m.kind == "dev" { (&DEV_FILES, &DEV_OPTIONAL) } else { (&AUDIT_FILES, &[]) };
    for f in present.iter().filter(|f| f.as_str() != SUMS) {
        if !named.contains(f) {
            err.push(format!("{f}: not listed in {SUMS}"));
        }
        if !required.contains(&f.as_str()) && !optional.contains(&f.as_str()) {
            err.push(format!("{f}: not a file a {} submission holds", m.kind));
        }
        if std::fs::metadata(dir.join(f)).map(|x| x.len()).unwrap_or(0) > MAX_FILE {
            err.push(format!("{f}: larger than {MAX_FILE} bytes"));
        }
    }
    for f in required.iter().filter(|f| !present.iter().any(|p| p == *f)) {
        err.push(format!("{f}: missing"));
    }
    err
}

/// Data text in a JSON value: over-long strings, and strings under a data-text key.
pub fn text_problems(v: &Value, at: &str, out: &mut dyn FnMut(String)) {
    match v {
        Value::String(s) if s.chars().count() > MAX_STRING => {
            out(format!("{at}: a string of {} characters (at most {MAX_STRING})", s.chars().count()))
        }
        Value::Array(a) => a.iter().enumerate().for_each(|(i, x)| text_problems(x, &format!("{at}/{i}"), out)),
        Value::Object(o) => {
            for (k, x) in o {
                let here = format!("{at}/{k}");
                let texty = match x {
                    Value::String(s) => !s.is_empty(),
                    Value::Array(a) => a.iter().any(Value::is_string),
                    _ => false,
                };
                if texty && TEXT_KEYS.contains(&k.to_ascii_lowercase().as_str()) {
                    out(format!("{here}: a data-text key holds text"));
                }
                text_problems(x, &here, out);
            }
        }
        _ => {}
    }
}

/// The number of rows of a units sidecar, or its first problem. A row holds ids, a seed, a cell and numeric scores
/// only.
pub fn sidecar_rows(bytes: &[u8]) -> std::result::Result<usize, String> {
    let r = std::io::BufReader::new(flate2::read::MultiGzDecoder::new(bytes));
    let mut n = 0;
    for (i, line) in r.lines().enumerate() {
        let at = |m: String| format!("line {}: {m}", i + 1);
        let line = line.map_err(|e| at(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).map_err(|e| at(e.to_string()))?;
        let o = v.as_object().ok_or_else(|| at("not an object".into()))?;
        let mut keys: Vec<&str> = o.keys().map(String::as_str).collect();
        keys.sort_unstable();
        if keys != ROW_KEYS {
            return Err(at(format!("keys {keys:?}, not {ROW_KEYS:?}")));
        }
        for k in ["id", "participant", "cell"] {
            if !o[k].as_str().is_some_and(|s| s.chars().count() <= 200) {
                return Err(at(format!("{k} is not a short string")));
            }
        }
        if !o["seed"].is_i64() && !o["seed"].is_u64() {
            return Err(at("seed is not an integer".into()));
        }
        let scores = o["scores"].as_object().ok_or_else(|| at("scores is not an object".into()))?;
        for (k, s) in scores {
            if !s.as_array().is_some_and(|a| a.iter().all(Value::is_number)) {
                return Err(at(format!("scores.{k} is not a list of numbers")));
            }
        }
        n += 1;
    }
    Ok(n)
}

fn dev_problems(repo: &Path, dir: &Path, m: &Manifest, j: &BTreeMap<String, Value>) -> Vec<String> {
    let mut err = Vec::new();
    let (Some(rec), Some(anc), Some(p), Some(c)) =
        (j.get("record.json"), j.get("anchor/record.json"), &m.protocol, &m.code)
    else {
        return err;
    };
    err.extend(dev_refusals(repo, rec, dir).into_iter().map(|r| format!("record.json: {r}")));
    // the manifest is the record's
    for (k, mine, ptr) in [
        ("protocol.id", &p.id, "/protocol/id"),
        ("protocol.sha256", &p.sha256, "/protocol/sha256"),
        ("protocol.manifest_sha256", &p.manifest_sha256, "/protocol/manifest_sha256"),
        ("code.method", &c.method, "/method"),
        ("code.config", &c.config, "/config"),
        ("code.run_id", &c.run_id, "/run_id"),
        ("code.upstream", &c.upstream, "/lineage/base/upstream"),
        ("code.upstream_tree", &c.upstream_tree, "/lineage/base/upstream_tree"),
    ] {
        if &str_at(rec, ptr) != mine {
            err.push(format!("{MANIFEST} {k} is not record.json's {ptr}"));
        }
    }
    let forked = rec.pointer("/lineage/code/fork").is_some_and(|f| !f.is_null());
    let of = |ptr: &str| rec.pointer(ptr).and_then(Value::as_str).filter(|_| forked).map(String::from);
    if c.fork_head != of("/lineage/code/commit") || c.diff_sha256 != of("/lineage/code/diff_sha256") {
        err.push(format!("{MANIFEST} code.fork_head / code.diff_sha256 are not record.json's lineage.code"));
    }
    if str_at(anc, "/run_id") != c.anchor_run_id {
        err.push(format!("{MANIFEST} code.anchor_run_id is not anchor/record.json's run_id"));
    }
    // units sidecars
    for (rel, r) in [("units.jsonl.gz", rec), ("anchor/units.jsonl.gz", anc)] {
        let Ok(b) = std::fs::read(dir.join(rel)) else { continue };
        if Some(sha256_hex(&b).as_str()) != r.pointer("/units/sha256").and_then(Value::as_str) {
            err.push(format!("{rel}: sha256 is not its record's units.sha256"));
        }
        match sidecar_rows(&b) {
            Ok(n) if Some(n as u64) != r.pointer("/units/n").and_then(Value::as_u64) => {
                err.push(format!("{rel}: {n} rows, not its record's units.n"))
            }
            Ok(_) => {}
            Err(e) => err.push(format!("{rel}: {e}")),
        }
    }
    // the anchor pairs with the variant
    if anc.pointer("/lineage/kind") != Some(&json!("anchor")) || anc["split"] != json!("test") {
        err.push("anchor/record.json: not an anchor's test evaluation".into());
    }
    if anc.pointer("/guards/ok") != Some(&json!(true)) {
        err.push("anchor/record.json: its guards failed".into());
    }
    for ptr in [
        "/protocol/id",
        "/protocol/sha256",
        "/protocol/manifest_sha256",
        "/protocol/labels_sha256",
        "/method_env/lock_sha256",
        "/lineage/base/upstream_tree",
        "/lineage/anchor_key",
        "/seeds",
    ] {
        if rec.pointer(ptr) != anc.pointer(ptr) {
            err.push(format!("anchor/record.json: {ptr} differs from record.json's"));
        }
    }
    // the resolved config and the frozen [compare] block
    let compare_sha = str_at(rec, "/lineage/config/compare_sha256");
    if let Ok(b) = std::fs::read(dir.join("resolved.json")) {
        if sha256_hex(&b) != str_at(rec, "/lineage/config/resolved_sha256") {
            err.push("resolved.json: sha256 is not record.json's lineage.config.resolved_sha256".into());
        }
    }
    if let Some(f) = j.get(FROZEN) {
        let block = serde_json::from_value::<CompareChoice>(f["compare"].clone()).ok();
        let ok = block.is_some_and(|b| resolve::compare_sha(&b) == compare_sha) && f["sha256"] == json!(compare_sha);
        if !ok || f["config"] != rec["config"] {
            err.push(format!("{FROZEN}: not the [compare] block record.json was tested under"));
        }
    }
    // the ledger
    let mut entries: Vec<ledger::Entry> = Vec::new();
    for (i, l) in std::fs::read_to_string(dir.join("ledger.jsonl")).unwrap_or_default().lines().enumerate() {
        if l.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<ledger::Entry>(l) {
            Ok(e) => {
                text_problems(&serde_json::to_value(&e).unwrap_or(Value::Null), &format!("line {}", i + 1), &mut |p| {
                    err.push(format!("ledger.jsonl: {p}"))
                });
                entries.push(e);
            }
            Err(e) => err.push(format!("ledger.jsonl line {}: {e}", i + 1)),
        }
    }
    if !entries.iter().any(|e| e.run_id == c.run_id && e.config == c.config && e.split == "test" && e.kind == "variant")
    {
        err.push(format!("ledger.jsonl: no test use of run {}", c.run_id));
    }
    // the preregistration, and whether the ledger shows it in place at the first test use
    let prereg_state = match j.get(PREREG) {
        None => "none",
        Some(pr) => {
            let mut body = pr.clone();
            if let Some(o) = body.as_object_mut() {
                o.remove("sha256");
                o.remove("frozen_utc");
            }
            let sha = sha256_hex(serde_json::to_string(&body).unwrap_or_default().as_bytes());
            if pr["sha256"] != json!(sha) {
                err.push(format!("{PREREG}: its sha256 is not the sha256 of its statement"));
            }
            if pr["config"] != rec["config"] || pr.pointer("/compare/sha256") != Some(&json!(compare_sha)) {
                err.push(format!("{PREREG}: it does not cover record.json's config and [compare] block"));
            }
            if pr.pointer("/protocol/sha256").and_then(Value::as_str) != Some(p.sha256.as_str()) {
                err.push(format!("{PREREG}: protocol sha256 is not the record's"));
            }
            match ledger::first_test(&entries, &c.config) {
                Some(e) if e.prereg_sha256.as_deref() == Some(sha.as_str()) => "before_first_test_use",
                None => "before_first_test_use",
                Some(_) => "after_first_test_use",
            }
        }
    };
    // a tuned config: the tune's result, its trials in the ledger, and compare's tuning count
    let resolved = j.get("resolved.json").cloned().unwrap_or(Value::Null);
    let tuned = resolved["tune"]["name"].as_str();
    match (tuned, j.get(TUNE_RESULT)) {
        (Some(name), Some(r)) => {
            let sha = std::fs::read(dir.join(TUNE_RESULT)).map(|b| sha256_hex(&b)).unwrap_or_default();
            if resolved["tune"]["result_sha256"] != json!(sha) || r["tune"] != json!(name) {
                err.push(format!("{TUNE_RESULT}: not the result resolved.json's [tune] block names"));
            }
            let missing = tune_missing(r, &entries);
            if !missing.is_empty() {
                err.push(format!("ledger.jsonl: no start line for trial(s) {missing:?} of tune {name}"));
            }
        }
        (Some(name), None) => err.push(format!("{TUNE_RESULT}: missing (the config was chosen by tune {name})")),
        (None, Some(_)) => err.push(format!("{TUNE_RESULT}: included, but resolved.json names no tune")),
        (None, None) => {}
    }
    if let Some(cmp) = j.get("compare.json").filter(|c| c.get("tuning").is_some() || tuned.is_some()) {
        if cmp["tuning"] != ledger::tuning(&entries, tuned) {
            err.push("compare.json: its tuning count is not the ledger's".into());
        }
    }
    if c.preregistered != j.contains_key(PREREG) {
        err.push(format!("{MANIFEST} code.preregistered does not say whether {PREREG} is included"));
    }
    // the comparison
    let counts = ledger::counts(&entries, &c.config, &str_at(rec, "/lineage/anchor_key"));
    if let Some(cmp) = j.get("compare.json") {
        let r = &cmp["result"];
        if r["ok"] != json!(true) || r["exit_code"] == json!(5) {
            err.push("compare.json: not a valid comparison".into());
        }
        if r["split"] != json!("test") || r["exploratory"] != json!(false) {
            err.push("compare.json: not a test-split comparison".into());
        }
        if r.pointer("/arms/variant/run_id").and_then(Value::as_str) != Some(c.run_id.as_str())
            || r.pointer("/arms/against/run_id").and_then(Value::as_str) != Some(c.anchor_run_id.as_str())
        {
            err.push("compare.json: its arms are not record.json and anchor/record.json".into());
        }
        if r.pointer("/protocol/sha256").and_then(Value::as_str) != Some(p.sha256.as_str()) {
            err.push("compare.json: its protocol sha256 is not the record's".into());
        }
        if r["test_use"] != counts {
            err.push(format!("compare.json: test_use {} is not the ledger's counts {counts}", r["test_use"]));
        }
        if cmp.pointer("/preregistration/state").and_then(Value::as_str) != Some(prereg_state) {
            err.push(format!("compare.json: preregistration state is not {prereg_state:?}, as the ledger shows"));
        }
    }
    // fork.patch
    match std::fs::read(dir.join(FORK_PATCH)) {
        Ok(b) => {
            if !c.fork_patch {
                err.push(format!("{FORK_PATCH} is present but {MANIFEST} has code.fork_patch = false"));
            }
            if Some(sha256_hex(&b)) != c.diff_sha256 {
                err.push(format!("{FORK_PATCH}: sha256 is not the record's diff_sha256"));
            }
        }
        Err(_) if c.fork_patch => err.push(format!("{FORK_PATCH} is missing but code.fork_patch = true")),
        Err(_) => {}
    }
    err
}

fn audit_problems(m: &Manifest, j: &BTreeMap<String, Value>) -> Vec<String> {
    let mut err = Vec::new();
    let (Some(rec), Some(a)) = (j.get("record.json"), &m.audit) else { return err };
    err.extend(audit_refusals(rec).into_iter().map(|r| format!("record.json: {r}")));
    for (k, mine, ptr) in [
        ("audit.label", &a.label, "/method"),
        ("audit.run_id", &a.run_id, "/run_id"),
        ("audit.task", &a.task, "/task"),
        ("audit.metric", &a.metric, "/metric"),
        ("audit.held_out_unit", &a.held_out_unit, "/held_out_unit"),
    ] {
        if &str_at(rec, ptr) != mine {
            err.push(format!("{MANIFEST} {k} is not record.json's {ptr}"));
        }
    }
    let left = redact_audit(&mut rec.clone());
    if !left.is_empty() {
        err.push(format!("record.json: text examples or local paths are left at {}", left.join(", ")));
    }
    err
}

// ---------------------------------------------------------------------------------------------------------- files

/// Every file under `dir`, as relative paths with '/', sorted; OS clutter skipped.
pub fn listed(dir: &Path) -> Result<Vec<String>> {
    fn walk(base: &Path, d: &Path, out: &mut Vec<String>) -> Result<()> {
        for p in entries(d) {
            if p.is_dir() {
                walk(base, &p, out)?;
            } else {
                let rel = p.strip_prefix(base).unwrap_or(&p);
                out.push(rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"));
            }
        }
        Ok(())
    }
    if !dir.is_dir() {
        bail!("{} is not a directory", dir.display());
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out)?;
    out.sort();
    Ok(out)
}

fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> =
        std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    v.retain(|p| !OS_CLUTTER.contains(&name(p).as_str()));
    v.sort();
    v
}

fn name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A submission as the pages read it. Directories that do not parse are skipped here; `synaptext check` reports them.
#[derive(Debug, Clone)]
pub struct Entry {
    /// `results/submissions/<family>/<slug>`.
    pub rel: String,
    pub manifest: Manifest,
    pub record: Value,
    pub compare: Option<Value>,
}

/// Every submission, by protocol (audits last), then by time and directory.
pub fn load_all(repo: &Path) -> Vec<Entry> {
    let mut out = Vec::new();
    for fam in entries(&repo.join(DIR)).into_iter().filter(|p| p.is_dir()) {
        for sub in entries(&fam).into_iter().filter(|p| p.is_dir()) {
            let Ok(t) = std::fs::read_to_string(sub.join(MANIFEST)) else { continue };
            let Ok(manifest) = crate::legacy::from_toml::<Manifest>(&t) else { continue };
            let Ok(record) = compare::read_json(&sub.join("record.json")) else { continue };
            out.push(Entry {
                rel: format!("{DIR}/{}/{}", name(&fam), name(&sub)),
                manifest,
                record,
                compare: compare::read_json(&sub.join("compare.json")).ok(),
            });
        }
    }
    out.sort_by_key(|e| {
        (
            e.manifest.kind == "audit",
            e.manifest.protocol.as_ref().map(|p| p.id.clone()).unwrap_or_default(),
            e.manifest.created_utc.clone(),
            e.rel.clone(),
        )
    });
    out
}

#[cfg(test)]
mod tests;
