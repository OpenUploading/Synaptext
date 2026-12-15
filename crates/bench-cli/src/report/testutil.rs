//! Shared test fixtures: a synthetic checkout with pipeline/ in a tempdir.

use crate::config::Config;
use crate::paths::Paths;
use tempfile::TempDir;

const BENCH: &str = r#"
[cpu]
budget_cores = 32
threads_per_proc = 2
cores_per_proc = 2
nice = 10
[gpu]
reservations = "/nonexistent/GPU_RESERVATIONS.md"
idle_mib = 1000
approved = [4]
note_tag = "test"
[disk]
min_free_gb = 1
[fetch]
jobs = 4
retries = 1
connect_timeout_s = 1
read_timeout_s = 1
"#;

pub struct Fixture {
    pub _dir: TempDir,
    pub paths: Paths,
    pub cfg: Config,
}

/// A synthetic checkout: pipeline/ from the given experiments and datasets, with families/fam/ present.
pub fn fixture(experiments: &str, datasets: &[(&str, &str)]) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    let p = repo.join("pipeline");
    std::fs::create_dir_all(p.join("datasets")).unwrap();
    std::fs::create_dir_all(repo.join("families").join("fam")).unwrap();
    // The plan (docs/experiments.md) and the results page (results/README.md) live in these.
    std::fs::create_dir_all(repo.join("docs")).unwrap();
    std::fs::create_dir_all(repo.join("results")).unwrap();
    std::fs::write(p.join("bench.toml"), BENCH).unwrap();
    let experiments = if experiments.trim().is_empty() { "experiment = []\n" } else { experiments };
    std::fs::write(p.join("experiments.toml"), experiments).unwrap();
    for (name, body) in datasets {
        std::fs::write(p.join("datasets").join(format!("{name}.toml")), body).unwrap();
    }
    let paths = Paths::for_tests(repo, dir.path().join("root"));
    let cfg = Config::load(&paths).unwrap();
    Fixture { _dir: dir, paths, cfg }
}
