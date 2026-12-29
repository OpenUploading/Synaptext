//! `synaptext list`: experiments (status, resources, data readiness) and datasets (sources, manifest status).

use crate::config::{Config, Source};
use crate::fetch::manifest::{self, ManifestStatus};
use crate::jobs;
use crate::paths::Paths;
use anyhow::Result;

pub fn cmd_list(paths: &Paths, cfg: &Config) -> Result<()> {
    print!("{}", render(paths, cfg, jobs::running_cores(paths, cfg)));
    Ok(())
}

/// Manifest state of one dataset; `Unknown` when SYNAPTEXT_DATA is not set (e.g. on the Mac).
#[derive(Debug, Clone, PartialEq)]
enum State {
    Unknown,
    Error(String),
    Status(ManifestStatus),
}

impl State {
    fn of(paths: &Paths, dataset: &str) -> Self {
        if paths.data().is_err() {
            return State::Unknown;
        }
        match manifest::status(paths, dataset) {
            Ok(s) => State::Status(s),
            Err(e) => State::Error(format!("{e:#}")),
        }
    }
    /// For the experiments table: "complete", "complete, 3 size-only", "120/150", "no manifest", "?".
    fn short(&self) -> String {
        match self {
            State::Unknown => "?".into(),
            State::Error(_) => "unreadable".into(),
            State::Status(s) if !s.exists => "no manifest".into(),
            State::Status(s) if s.complete() && s.size_only > 0 => format!("complete, {} size-only", s.size_only),
            State::Status(s) if s.complete() => "complete".into(),
            State::Status(s) => format!("{}/{}", s.ok, s.total),
        }
    }
    /// For the datasets table: "ok/total" (with the files verified by size only), "none", "?".
    fn counts(&self) -> String {
        match self {
            State::Unknown => "?".into(),
            State::Error(e) => format!("unreadable: {e}"),
            State::Status(s) if !s.exists => "none".into(),
            State::Status(s) if s.size_only > 0 => format!("{}/{} ({} size-only)", s.ok, s.total, s.size_only),
            State::Status(s) => format!("{}/{}", s.ok, s.total),
        }
    }
}

fn kind(s: &Source) -> &'static str {
    match s {
        Source::S3 { .. } => "s3",
        Source::Osf { .. } => "osf",
        Source::Hf { .. } => "hf",
        Source::Dryad { .. } => "dryad",
        Source::Http { .. } => "http",
    }
}

fn render(paths: &Paths, cfg: &Config, running: Result<u32>) -> String {
    let cpu = &cfg.bench.cpu;
    let states: std::collections::BTreeMap<&str, State> =
        cfg.datasets.keys().map(|d| (d.as_str(), State::of(paths, d))).collect();
    let state = |d: &str| states.get(d).cloned().unwrap_or(State::Error("not in pipeline/datasets/".into()));

    let mut s = String::from("Experiments\n");
    let rows: Vec<Vec<String>> = cfg
        .experiments
        .iter()
        .map(|e| {
            let data: Vec<String> = e.datasets.iter().map(|d| format!("{d} [{}]", state(d).short())).collect();
            vec![
                e.id.clone(),
                short_title(e.name.as_deref().unwrap_or(&e.title)),
                e.status.clone(),
                e.family.clone(),
                format!(
                    "{} ({}x{})",
                    e.cores(cpu).map_or_else(|| "overflow".to_string(), |c| c.to_string()),
                    e.procs,
                    e.cores_per_proc_or(cpu.cores_per_proc)
                ),
                e.gpus.to_string(),
                if data.is_empty() { "-".into() } else { data.join(", ") },
            ]
        })
        .collect();
    s.push_str(&table(&["ID", "TITLE", "STATUS", "FAMILY", "CORES", "GPUS", "DATASETS"], &rows));
    s.push_str(&match running {
        Ok(n) => format!("bench cores in use: {n} of {} (live bench jobs)\n", cfg.bench.cpu.budget_cores),
        Err(e) => format!("bench cores in use: ? ({e:#})\n"),
    });

    s.push_str("\nDatasets\n");
    let rows: Vec<Vec<String>> = cfg
        .datasets
        .values()
        .map(|d| {
            let mut kinds: Vec<&str> = d.sources.iter().map(kind).collect();
            kinds.dedup();
            vec![d.name.clone(), kinds.join("+"), d.dest.clone(), state(&d.name).counts(), d.license.clone()]
        })
        .collect();
    s.push_str(&table(&["NAME", "SOURCES", "DEST", "MANIFEST OK/TOTAL", "LICENSE"], &rows));
    if paths.data().is_err() {
        s.push_str("\n? = SYNAPTEXT_DATA is not set (set it, or SYNAPTEXT_ROOT, to see manifest status)\n");
    }
    s
}

impl State {
    /// `{"state": "unknown" | "unreadable" | "none" | "complete" | "partial", "ok", "total", "size_only", "error"}`.
    fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        match self {
            State::Unknown => json!({"state": "unknown"}),
            State::Error(e) => json!({"state": "unreadable", "error": e}),
            State::Status(s) if !s.exists => json!({"state": "none"}),
            State::Status(s) => json!({
                "state": if s.complete() { "complete" } else { "partial" },
                "ok": s.ok,
                "total": s.total,
                "size_only": s.size_only,
            }),
        }
    }
}

/// `synaptext list --json`.
pub fn json(paths: &Paths, cfg: &Config) -> Result<crate::output::Doc> {
    Ok(crate::output::Doc::ok(json_value(paths, cfg, jobs::running_cores(paths, cfg))))
}

fn json_value(paths: &Paths, cfg: &Config, running: Result<u32>) -> serde_json::Value {
    use serde_json::json;
    let cpu = &cfg.bench.cpu;
    let states: std::collections::BTreeMap<&str, State> =
        cfg.datasets.keys().map(|d| (d.as_str(), State::of(paths, d))).collect();
    let state = |d: &str| states.get(d).cloned().unwrap_or(State::Error("not in pipeline/datasets/".into()));
    let experiments: Vec<_> = cfg
        .experiments
        .iter()
        .map(|e| {
            json!({
                "id": e.id,
                "name": e.name,
                "title": e.title,
                "status": e.status,
                "family": e.family,
                "issue": e.issue,
                "env": e.env,
                "module": e.module,
                "args": e.args,
                "procs": e.procs,
                "cores_per_proc": e.cores_per_proc_or(cpu.cores_per_proc),
                "cores": e.cores(cpu),
                "gpus": e.gpus,
                "gpu_mem_mib": e.gpu_mem_mib,
                "gpu_args": e.gpu_args,
                "methods": e.methods,
                "tolerance_points": e.tolerance_points,
                "datasets": e.datasets.iter().map(|d| json!({"name": d, "manifest": state(d).to_json()})).collect::<Vec<_>>(),
                "finding": e.finding,
            })
        })
        .collect();
    let datasets: Vec<_> = cfg
        .datasets
        .values()
        .map(|d| {
            let mut kinds: Vec<&str> = d.sources.iter().map(kind).collect();
            kinds.dedup();
            json!({
                "name": d.name,
                "description": d.description,
                "license": d.license,
                "dest": d.dest,
                "sources": kinds,
                "manifest": state(&d.name).to_json(),
            })
        })
        .collect();
    let (in_use, err) = match running {
        Ok(n) => (Some(n), None),
        Err(e) => (None, Some(format!("{e:#}"))),
    };
    json!({
        "command": "list",
        "ok": true,
        "workspace": paths.to_json(),
        "experiments": experiments,
        "datasets": datasets,
        "cpu": {"budget_cores": cpu.budget_cores, "in_use": in_use, "in_use_error": err},
    })
}

/// The widest TITLE cell of the experiments table, in characters.
const TITLE_MAX: usize = 40;

/// An experiment's display name (`name` in pipeline/experiments.toml, the name the results pages use; its `title`
/// when it has none), cut to [`TITLE_MAX`] characters with "…" when longer. `--json` gives both `name` and `title`.
fn short_title(name: &str) -> String {
    if name.chars().count() <= TITLE_MAX {
        return name.to_string();
    }
    let cut: String = name.chars().take(TITLE_MAX - 1).collect();
    format!("{}…", cut.trim_end())
}

/// Left-aligned columns separated by two spaces, without trailing whitespace.
fn table(header: &[&str], rows: &[Vec<String>]) -> String {
    let mut w: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            w[i] = w[i].max(c.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let n = cells.len();
        let mut out = String::new();
        for (i, c) in cells.into_iter().enumerate() {
            out.push_str(c);
            if i + 1 < n {
                out.push_str(&" ".repeat(w[i] - c.chars().count() + 2));
            }
        }
        let mut out = out.trim_end().to_string();
        out.push('\n');
        out
    };
    let mut s = line(header.to_vec());
    for r in rows {
        s.push_str(&line(r.iter().map(String::as_str).collect()));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::super::testutil::{fixture, Fixture};
    use super::*;

    const EXPS: &str = r#"
[[experiment]]
id = "E1"
title = "t"
name = "t"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 10
datasets = ["dsa", "dsb"]
methods = ["m"]
tolerance_points = 0.5
status = "done"

[[experiment]]
id = "E2"
title = "t"
name = "t"
family = "fam"
env = "core"
module = "families.fam.run2"
procs = 2
threads = 4
cores_per_proc = 4
gpus = 1
status = "planned"
"#;

    const DSA: &str = "name = \"dsa\"\ndescription = \"d\"\nlicense = \"CC0\"\ndest = \"dsa\"\n\
                       [[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"p/\"\n";
    const DSB: &str = "name = \"dsb\"\ndescription = \"d\"\nlicense = \"CC-BY-4.0\"\ndest = \"b/dsb\"\n\
                       [[source]]\nkind = \"osf\"\nnode = \"abcde\"\nfolder = \"f\"\n\
                       [[source]]\nkind = \"http\"\n[[source.file]]\nurl = \"https://x/y\"\npath = \"y\"\nsize = 3\n";

    fn manifest(f: &Fixture, name: &str, statuses: &[&str]) {
        let p = f.paths.manifest(name).unwrap();
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let mut text = String::from("path\tsize\tmd5\tsha256\turl\tstatus\n");
        for (i, st) in statuses.iter().enumerate() {
            text.push_str(&format!("f{i}\t1\t-\t-\thttps://x\t{st}\n"));
        }
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn lists_experiments_datasets_and_manifest_state() {
        let f = fixture(EXPS, &[("dsa", DSA), ("dsb", DSB)]);
        manifest(&f, "dsa", &["ok", "ok"]);
        manifest(&f, "dsb", &["ok", "missing", "ok"]);
        let out = render(&f.paths, &f.cfg, Ok(6));
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "Experiments");
        assert_eq!(lines[1], "ID  TITLE  STATUS   FAMILY  CORES      GPUS  DATASETS");
        assert_eq!(lines[2], "E1  t      done     fam     20 (10x2)  0     dsa [complete], dsb [2/3]");
        assert_eq!(lines[3], "E2  t      planned  fam     8 (2x4)    1     -");
        assert_eq!(lines[4], "bench cores in use: 6 of 32 (live bench jobs)");
        assert!(out.contains("NAME  SOURCES   DEST   MANIFEST OK/TOTAL  LICENSE\n"), "{out}");
        assert!(out.contains("dsa   s3        dsa    2/2                CC0\n"), "{out}");
        assert!(out.contains("dsb   osf+http  b/dsb  2/3                CC-BY-4.0\n"), "{out}");
        assert!(!out.contains("SYNAPTEXT_DATA is not set"));
    }

    #[test]
    fn missing_manifest_and_unknown_running_cores() {
        let f = fixture(EXPS, &[("dsa", DSA), ("dsb", DSB)]);
        let out = render(&f.paths, &f.cfg, Err(anyhow::anyhow!("SYNAPTEXT_RUNS is not set")));
        assert!(out.contains("dsa [no manifest], dsb [no manifest]"), "{out}");
        assert!(out.contains("bench cores in use: ? (SYNAPTEXT_RUNS is not set)"), "{out}");
        assert!(out.contains("dsa   s3        dsa    none"), "{out}");
    }

    #[test]
    fn json_lists_experiments_datasets_and_manifest_state() {
        let f = fixture(EXPS, &[("dsa", DSA), ("dsb", DSB)]);
        manifest(&f, "dsa", &["ok", "ok"]);
        manifest(&f, "dsb", &["ok", "missing", "ok"]);
        let v = json_value(&f.paths, &f.cfg, Ok(6));
        assert_eq!((v["command"].as_str(), v["ok"].as_bool()), (Some("list"), Some(true)));
        let e1 = &v["experiments"][0];
        assert_eq!((e1["id"].as_str(), e1["cores"].as_u64(), e1["gpus"].as_u64()), (Some("E1"), Some(20), Some(0)));
        assert_eq!(e1["datasets"][0]["manifest"]["state"], "complete");
        assert_eq!(
            e1["datasets"][1]["manifest"],
            serde_json::json!({"state": "partial", "ok": 2, "total": 3, "size_only": 0})
        );
        assert_eq!(v["experiments"][1]["gpus"], 1);
        assert_eq!(v["datasets"][1]["sources"], serde_json::json!(["osf", "http"]));
        assert_eq!(v["datasets"][1]["license"], "CC-BY-4.0");
        assert_eq!(v["cpu"]["in_use"], 6);
        let v = json_value(&f.paths, &f.cfg, Err(anyhow::anyhow!("no registry")));
        assert!(v["cpu"]["in_use"].is_null() && v["cpu"]["in_use_error"] == "no registry");
    }

    #[test]
    fn a_long_title_is_cut_to_the_column_width() {
        assert_eq!(short_title("Held-out unit"), "Held-out unit");
        let long = "Controls: shuffled pairing, held-out participants, set size";
        let cut = short_title(long);
        assert!(cut.chars().count() <= TITLE_MAX && cut.ends_with('…'), "{cut}");
        assert!(long.starts_with(cut.trim_end_matches('…')), "{cut}");
        assert_eq!(short_title(&"é".repeat(TITLE_MAX)), "é".repeat(TITLE_MAX), "counted in characters");
    }

    #[test]
    fn table_pads_by_characters_and_leaves_no_trailing_space() {
        let t = table(&["A", "B"], &[vec!["é".into(), "x".into()], vec!["long".into(), "".into()]]);
        assert_eq!(t, "A     B\né     x\nlong\n");
    }

    #[test]
    fn unknown_and_unreadable_states() {
        assert_eq!((State::Unknown.short(), State::Unknown.counts()), ("?".to_string(), "?".to_string()));
        let e = State::Error("denied".into());
        assert_eq!((e.short(), e.counts()), ("unreadable".to_string(), "unreadable: denied".to_string()));
    }

    #[test]
    fn real_pipeline_counts_measured_cores_per_process() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let paths = Paths::for_tests(repo, tmp.path().to_path_buf());
        let cfg = Config::load(&paths).unwrap();
        let out = render(&paths, &cfg, Ok(0));
        let e11 = out.lines().find(|l| l.starts_with("E1.1 ")).unwrap();
        assert!(e11.contains("30 (10x3)"), "{e11}");
    }
}
