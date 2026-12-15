//! `synaptext setup core`: the workspace and the core Python env (`<workspace>/envs/core`), the env that `audit` and the
//! inner-speech runs use. The same two steps as the start of `measure` (measure::workspace_step and
//! measure::core_env_step, run by measure::execute_steps), without an experiment.
//!
//! Idempotent: a step whose check passes is skipped, so a second call builds nothing. It asks nothing (the core env
//! comes from pypi.org with uv, as in `measure`, which does not ask for it either), so it behaves the same with or
//! without a terminal. Exit 0 when the env imports its packages; 1 when a step failed or uv is missing.
//! With `--json`: one document on stdout, `{"command": "setup", "ok", "env": "core", "python", "steps",
//! "exit_code"}`; the build output goes to stderr.

use crate::config::Config;
use crate::measure::{self, Cmd, Host, RealHost};
use crate::output::{self, Doc};
use crate::paths::Paths;
use anyhow::Result;
use serde_json::json;

/// What `setup` builds.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq)]
pub enum What {
    /// The core Python env: numpy, scipy, scikit-learn, mne, pyriemann, pandas (pyproject.toml), with uv.
    Core,
}

/// The install hint when uv is missing.
pub const NO_UV: &str = "uv is not installed; it builds the core env. Install it (https://docs.astral.sh/uv/), e.g. \
                         `curl -LsSf https://astral.sh/uv/install.sh | sh`, then run `synaptext setup core` again";

/// Runs the steps on `host`; the JSON document and its exit code.
pub fn run(host: &mut dyn Host, paths: &Paths, cfg: &Config, extras: &[String]) -> Result<Doc> {
    let mut steps = vec![measure::workspace_step(paths, cfg)?, measure::core_env_step(paths)?];
    if !extras.is_empty() {
        steps.push(measure::core_extras_step(paths, extras)?);
    }
    let python = paths.python("core")?.display().to_string();
    let env_ready = measure::is_done(host, &steps[1].done);
    let uv = Cmd { program: "uv".into(), args: vec!["--version".into()], env: vec![], env_remove: vec![] };
    if !env_ready && !host.capture(&uv).is_ok_and(|(ok, _)| ok) {
        let doc = json!({
            "command": "setup", "ok": false, "env": "core", "python": python, "steps": [],
            "error": NO_UV, "exit_code": output::ERROR,
        });
        return Ok(Doc { value: doc, code: output::ERROR });
    }
    let o = measure::execute_steps(host, &steps, "core", false);
    let error = o.steps.iter().find_map(|s| s.detail.clone().filter(|_| s.status != "done"));
    let doc = json!({
        "command": "setup",
        "ok": o.code == output::OK,
        "env": "core",
        "extras": extras,
        "python": python,
        "steps": measure::steps_json(&o),
        "error": if o.code == output::OK { None } else { error.or(Some("the core env was not built".into())) },
        "exit_code": o.code,
    });
    Ok(Doc { value: doc, code: o.code })
}

/// `synaptext setup core`. Returns the JSON document in both modes; in text mode it prints the summary and turns a
/// failure into an error.
pub fn cmd(paths: &Paths, cfg: &Config, what: What, extras: &[String], json: bool) -> Result<Doc> {
    let What::Core = what;
    let mut host = RealHost { paths, json };
    let doc = run(&mut host, paths, cfg, extras)?;
    if json {
        return Ok(doc);
    }
    let v = &doc.value;
    for st in v["steps"].as_array().into_iter().flatten() {
        println!("  {:<18} {}", st["status"].as_str().unwrap_or(""), st["id"].as_str().unwrap_or(""));
    }
    if doc.code != output::OK {
        return Err(output::coded(doc.code, v["error"].as_str().unwrap_or("setup failed").to_string()));
    }
    println!("core env ready: {}", v["python"].as_str().unwrap_or("?"));
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    /// A machine with or without uv, whose core env exists once `uv pip install` ran.
    #[derive(Default)]
    struct Fake {
        uv: bool,
        built: bool,
        made: BTreeSet<PathBuf>,
        ran: Vec<String>,
        asked: usize,
        extras: BTreeSet<String>,
    }

    impl Host for Fake {
        fn run(&mut self, c: &Cmd) -> Result<i32> {
            self.ran.push(c.line());
            if c.program == "uv" && c.args.first().map(String::as_str) == Some("pip") {
                self.built = true;
                self.extras.extend(c.args.windows(2).filter(|w| w[0] == "--extra").map(|w| w[1].clone()));
            }
            Ok(0)
        }
        fn capture(&mut self, c: &Cmd) -> Result<(bool, String)> {
            match c.program.as_str() {
                "uv" if self.uv => Ok((true, "uv 0.9\n".into())),
                "uv" => anyhow::bail!("starting uv: No such file or directory"),
                // the import check of an extra passes once that extra was installed
                _ => Ok((
                    self.built
                        && measure::CORE_EXTRAS
                            .iter()
                            .all(|(n, m)| !c.args.iter().any(|a| a.contains(m)) || self.extras.contains(*n)),
                    String::new(),
                )),
            }
        }
        fn manifest_complete(&self, _: &str) -> bool {
            false
        }
        fn exists(&self, p: &Path) -> bool {
            self.made.contains(p) || (self.built && p.ends_with("bin/python"))
        }
        fn make_workspace(&mut self, dirs: &[PathBuf], touch: &[PathBuf]) -> Result<()> {
            self.made.extend(dirs.iter().chain(touch).cloned());
            Ok(())
        }
        fn records(&self, _: &[PathBuf]) -> BTreeSet<PathBuf> {
            BTreeSet::new()
        }
        fn read(&self, _: &Path) -> Option<String> {
            None
        }
        fn write(&mut self, _: &Path, _: &str) -> Result<()> {
            Ok(())
        }
        fn confirm(&mut self, _: &str) -> Option<bool> {
            self.asked += 1;
            None
        }
        fn say(&mut self, _: &str) {}
    }

    fn fixture() -> (tempfile::TempDir, Paths, Config) {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let paths = Paths::for_tests(repo, tmp.path().join("ws"));
        let cfg = Config::load(&paths).unwrap();
        (tmp, paths, cfg)
    }

    fn statuses(d: &Doc) -> Vec<&str> {
        d.value["steps"].as_array().unwrap().iter().map(|s| s["status"].as_str().unwrap()).collect()
    }

    /// The first call builds the env with the commands of `measure`'s env step; the second builds nothing. Neither
    /// asks anything.
    #[test]
    fn setup_core_builds_once_and_then_only_checks() {
        let (_tmp, paths, cfg) = fixture();
        let mut h = Fake { uv: true, ..Fake::default() };
        let d = run(&mut h, &paths, &cfg, &[]).unwrap();
        assert_eq!((d.code, d.value["ok"].as_bool()), (0, Some(true)), "{}", d.value);
        assert_eq!(statuses(&d), ["done", "done"]);
        let measure::Action::Commands(build) = measure::core_env_step(&paths).unwrap().action else { panic!() };
        assert_eq!(h.ran, build.iter().map(Cmd::line).collect::<Vec<_>>(), "the env step of measure");
        assert!(
            h.ran[0].starts_with("uv venv --python 3.11 ") && h.ran[1].starts_with("uv pip install "),
            "{:?}",
            h.ran
        );
        assert!(d.value["python"].as_str().unwrap().ends_with("ws/envs/core/bin/python"), "{}", d.value);

        h.ran.clear();
        let d = run(&mut h, &paths, &cfg, &[]).unwrap();
        assert_eq!(d.code, 0, "{}", d.value);
        assert_eq!(statuses(&d), ["already_done", "already_done"]);
        assert!(h.ran.is_empty(), "{:?}", h.ran);
        assert_eq!(h.asked, 0);
    }

    #[test]
    fn setup_core_without_uv_says_how_to_get_it_and_exits_1() {
        let (_tmp, paths, cfg) = fixture();
        let mut h = Fake::default();
        let d = run(&mut h, &paths, &cfg, &[]).unwrap();
        assert_eq!((d.code, d.value["ok"].as_bool(), d.value["exit_code"].as_i64()), (1, Some(false), Some(1)));
        assert_eq!(d.value["error"], NO_UV);
        assert!(h.ran.is_empty(), "{:?}", h.ran);
        // A built env needs no uv.
        let mut h = Fake { built: true, ..Fake::default() };
        assert_eq!(run(&mut h, &paths, &cfg, &[]).unwrap().code, 0);
    }

    /// An extra is a step of its own after the env: installed once with `--extra`, then only checked by import.
    #[test]
    fn setup_core_adds_an_optional_extra_once() {
        let (_tmp, paths, cfg) = fixture();
        let mut h = Fake { uv: true, built: true, ..Fake::default() };
        let extras = vec!["nibabel".to_string()];
        let d = run(&mut h, &paths, &cfg, &extras).unwrap();
        assert_eq!((d.code, d.value["extras"].clone()), (0, json!(["nibabel"])), "{}", d.value);
        assert_eq!(statuses(&d), ["done", "already_done", "done"]);
        assert!(
            h.ran.iter().any(|l| l.starts_with("uv pip install ") && l.ends_with("--extra nibabel")),
            "{:?}",
            h.ran
        );
        h.ran.clear();
        let d = run(&mut h, &paths, &cfg, &extras).unwrap();
        assert_eq!(statuses(&d), ["already_done", "already_done", "already_done"]);
        assert!(h.ran.is_empty(), "{:?}", h.ran);
        let e = run(&mut h, &paths, &cfg, &["torch".to_string()]).err().unwrap().to_string();
        assert!(e.contains("no core extra \"torch\"") && e.contains("nibabel, h5py"), "{e}");
    }
}
