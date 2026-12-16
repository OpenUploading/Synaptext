//! `synaptext report / dashboard / check / list / site`.
//!
//! Owner: teammate R3. `check` wraps `Config::validate` and adds the targets/results checks; `report` joins
//! pipeline/published/targets.csv with the latest non-smoke record under results/<family>/<method>/ and the owning
//! experiment's tolerance_points (or the target's own, from targets.csv); `dashboard` writes results/README.md (measured values only), results/index.* and README.md's results section from it; `list` shows experiments and datasets with manifest and CPU-share state.

mod check;
mod dashboard;
pub(crate) mod device;
mod docs;
mod figure;
pub mod index;
pub mod json;
mod list;
mod markdown;
mod open_problems;
mod plan;
mod provenance;
mod published;
mod readme;
pub(crate) mod records;
pub mod site;
pub(crate) mod targets;
#[cfg(test)]
pub mod testutil;
mod verdict;

pub use check::cmd_check;
pub use dashboard::cmd_dashboard;
pub use list::cmd_list;
pub use list::json as list_json;
pub use site::cmd_site;

use crate::config::Config;
use crate::paths::Paths;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The non-smoke records in one results/<family>/<method>/ directory (empty if it does not exist or cannot be read).
pub fn records_in(dir: &Path) -> Vec<PathBuf> {
    records::all(dir).unwrap_or_default()
}

/// Writes the measured-vs-published Markdown to `out` (or stdout). Informational: exits 0 whatever the
/// states are, and also when pipeline/published/targets.csv does not exist yet.
pub fn cmd_report(paths: &Paths, cfg: &Config, out: Option<&Path>) -> Result<()> {
    let tpath = targets::path(&paths.repo);
    if !tpath.exists() {
        eprintln!(
            "notice: {} does not exist yet, so there is nothing to report. It arrives with the first run PR \
             (one row per published number: target_id,family,method,...); see docs/protocol.md §4.",
            tpath.display()
        );
        return Ok(());
    }
    let targets = targets::load(&tpath)?;
    let rep = verdict::build(&paths.repo, &cfg.experiments, &targets)?;
    let md = markdown::render(&rep);
    match out {
        Some(p) => {
            std::fs::write(p, &md).with_context(|| format!("writing {}", p.display()))?;
            eprintln!("{}; wrote {}", markdown::summary_line(&rep), p.display());
        }
        None => print!("{md}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::testutil::fixture;
    use super::*;

    #[test]
    fn report_without_targets_is_a_notice_not_an_error() {
        let f = fixture("", &[]);
        let out = f.paths.repo.join("report.md");
        cmd_report(&f.paths, &f.cfg, Some(&out)).unwrap();
        assert!(!out.exists());
    }

    #[test]
    fn report_writes_markdown_to_out() {
        let exps = "[[experiment]]\nid = \"E1\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"fam\"\nenv = \"core\"\n\
                    module = \"families.fam.run\"\nprocs = 1\nmethods = [\"m\"]\ntolerance_points = 0.5\nstatus = \"done\"\n";
        let f = fixture(exps, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(
            targets::path(repo),
            "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
             a,fam,m,ds,inner,loso,participant,10 participants,0.2520,own_prior,src,\n",
        )
        .unwrap();
        let d = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("20261203T232341Z-h1.json"),
            r#"{"run_id":"20261203T232341Z-h1","comparison":[{"target_id":"a","measured":0.2516,"gap_points":-0.04}]}"#,
        )
        .unwrap();
        let out = repo.join("report.md");
        cmd_report(&f.paths, &f.cfg, Some(&out)).unwrap();
        let md = std::fs::read_to_string(&out).unwrap();
        assert!(md.contains("| a | E1 | inner | loso | participant | 10 participants | 0.2520 | 0.2516 | -0.04 pts | — | 0.5 pts | within tolerance | 20261203T232341Z-h1 |"), "{md}");
        assert!(md.contains("| within tolerance | 1 |"));
    }
}
