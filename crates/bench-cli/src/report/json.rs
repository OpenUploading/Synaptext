//! `--json` documents of `synaptext check` and `synaptext report` (`synaptext list --json` is in list.rs). Shapes are
//! documented in AGENTS.md and crates/bench-cli/README.md.

use super::check::check_results;
use super::index;
use super::targets;
use super::verdict::{self, Report};
use crate::config::Config;
use crate::output::{Doc, ERROR, OK};
use crate::paths::Paths;
use anyhow::Result;
use serde_json::{json, Value};

/// `synaptext check --json`: the same checks as `synaptext check`; `ok` is false and the exit code 1 when there are errors.
pub fn check(paths: &Paths, cfg: &Config, strict: bool) -> Result<Doc> {
    let (mut errors, mut warnings) = cfg.validate(paths, strict);
    let (n_targets, te, tw) = check_results(&paths.repo, cfg);
    errors.extend(te);
    warnings.extend(tw);
    let ok = errors.is_empty();
    Ok(Doc {
        value: json!({
            "command": "check",
            "ok": ok,
            "strict": strict,
            "workspace": paths.to_json(),
            "experiments": cfg.experiments.len(),
            "datasets": cfg.datasets.len(),
            "targets": n_targets,
            "errors": errors,
            "warnings": warnings,
        }),
        code: if ok { OK } else { ERROR },
    })
}

/// The report rows, optionally only those of one experiment. None when pipeline/published/targets.csv does not exist.
pub fn build(paths: &Paths, cfg: &Config) -> Result<Option<Report>> {
    let tpath = targets::path(&paths.repo);
    if !tpath.exists() {
        return Ok(None);
    }
    Ok(Some(verdict::build(&paths.repo, &cfg.experiments, &targets::load(&tpath)?)?))
}

/// The JSON of a report, its rows filtered to `experiment` when given.
pub fn report_value(paths: &Paths, rep: Option<&Report>, experiment: Option<&str>) -> Result<Value> {
    let Some(rep) = rep else {
        return Ok(
            json!({"summary": Value::Null, "rows": [], "notes": ["pipeline/published/targets.csv does not exist"]}),
        );
    };
    let rows = index::rows(&paths.repo, rep)?;
    let kept: Vec<Value> = rows
        .iter()
        .filter(|r| experiment.is_none() || r.row.experiment.as_deref() == experiment)
        .map(index::row_json)
        .collect();
    let summary = match experiment {
        None => index::summary(rep),
        Some(id) => {
            let only = Report {
                rows: rep.rows.iter().filter(|r| r.experiment.as_deref() == Some(id)).cloned().collect(),
                notes: Vec::new(),
            };
            index::summary(&only)
        }
    };
    Ok(json!({"summary": summary, "rows": kept, "notes": rep.notes}))
}

/// `synaptext report --json`: every comparison with published, measured, gap, tolerance, state, run id and commit.
/// Informational like `synaptext report`: exit 0 whatever the states are.
pub fn report(paths: &Paths, cfg: &Config) -> Result<Doc> {
    let rep = build(paths, cfg)?;
    let mut v = report_value(paths, rep.as_ref(), None)?;
    v["command"] = json!("report");
    v["ok"] = json!(true);
    Ok(Doc::ok(v))
}

#[cfg(test)]
mod tests {
    use super::super::testutil::fixture;
    use super::*;

    const EXPS: &str = "[[experiment]]\nid = \"E1\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"fam\"\nenv = \"core\"\n\
                        module = \"families.fam.run\"\nprocs = 1\nmethods = [\"m\"]\ntolerance_points = 0.5\nsetup_differences = [\"none\"]\nstatus = \"done\"\n\
                        [[experiment]]\nid = \"E2\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"fam\"\nenv = \"core\"\n\
                        module = \"families.fam.run2\"\nprocs = 1\nmethods = [\"m2\"]\ntolerance_points = 0.5\nsetup_differences = [\"none\"]\nstatus = \"ready\"\n";

    fn with_targets() -> super::super::testutil::Fixture {
        let f = fixture(EXPS, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(
            targets::path(repo),
            "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
             a,fam,m,ds,inner,loso,participant,10 participants,0.2520,own_prior,src,\n\
             b,fam,m2,ds,inner,loso,session,10 participants,0.30,own_prior,src,\n",
        )
        .unwrap();
        let d = super::super::records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("20261203T232341Z-h1.json"),
            r#"{"run_id":"20261203T232341Z-h1","bench_commit":"c0ffee1","comparison":[{"target_id":"a","measured":0.2516,"gap_points":-0.04}]}"#,
        )
        .unwrap();
        f
    }

    #[test]
    fn report_json_has_rows_summary_and_filters_by_experiment() {
        let f = with_targets();
        let d = report(&f.paths, &f.cfg).unwrap();
        assert_eq!(d.code, 0);
        let v = d.value;
        assert_eq!((v["command"].as_str(), v["ok"].as_bool()), (Some("report"), Some(true)));
        assert_eq!(v["summary"]["total"], 2);
        assert_eq!(v["summary"]["within_tolerance"], 1);
        assert_eq!(v["summary"]["by_kind"]["own_prior"]["total"], 2);
        assert_eq!(v["summary"]["by_kind"]["published"]["total"], 0);
        assert_eq!(v["rows"][0]["state"], "within_tolerance");
        assert_eq!(v["summary"]["not_run"], 1);
        assert_eq!(v["rows"][0]["target_id"], "a");
        assert_eq!(v["rows"][0]["commit"], "c0ffee1");
        assert_eq!(v["rows"][0]["published"], json!(0.252));
        assert_eq!(v["rows"][0]["measured"], json!(0.2516));

        let rep = build(&f.paths, &f.cfg).unwrap();
        let only = report_value(&f.paths, rep.as_ref(), Some("E2")).unwrap();
        assert_eq!(only["rows"].as_array().unwrap().len(), 1);
        assert_eq!(only["rows"][0]["target_id"], "b");
        assert_eq!(only["summary"]["total"], 1);
    }

    #[test]
    fn report_json_without_targets_is_empty_not_an_error() {
        let f = fixture(EXPS, &[]);
        let v = report(&f.paths, &f.cfg).unwrap().value;
        assert_eq!(v["rows"], json!([]));
        assert_eq!(v["ok"], true);
    }

    #[test]
    fn check_json_lists_errors_and_sets_the_exit_code() {
        let f = with_targets();
        let d = check(&f.paths, &f.cfg, false).unwrap();
        assert_eq!((d.code, d.value["ok"].as_bool()), (0, Some(true)), "{}", d.value);
        assert_eq!(d.value["targets"], 2);
        assert!(d.value["warnings"].is_array());
        assert_eq!(d.value["workspace"]["profile"], "site");

        let bad = fixture(&EXPS.replace("procs = 1\nmethods = [\"m2\"]", "procs = 0\nmethods = [\"m2\"]"), &[]);
        let d = check(&bad.paths, &bad.cfg, false).unwrap();
        assert_eq!((d.code, d.value["ok"].as_bool()), (1, Some(false)));
        assert!(d.value["errors"][0].as_str().unwrap().contains("procs must be positive"), "{}", d.value);
    }
}
