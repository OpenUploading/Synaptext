//! Which experiments `synaptext measure` can do end to end, and why the others cannot yet.
//!
//! An experiment is wired when every step can be done from this repository on a machine with no site setup, and
//! its status is not `planned`. Two kinds are:
//! * the inner-speech EEG experiments on the core env: the env is built from pypi.org, the data comes from
//!   `synaptext fetch`;
//! * the experiments of a family with `families/<family>/setup.sh` that the script covers. The script follows the
//!   contract in families/SETUP.md: `env`, `data` and `prepare` (each with `--check`), `need` (what the steps need,
//!   one JSON line) and `lock` (maintainers only). `synaptext measure` runs `env`, `data` and `prepare`, each after its
//!   `--check`, and `synaptext doctor` runs the `--check`s; neither calls `lock`. Whether a script covers an experiment
//!   is its own answer: `setup.sh env <id> --check` exits 2 (usage) for one it does not know.
//!
//! A family without `setup.sh` is not wired.

use crate::config::{Config, Experiment};
use crate::paths::Paths;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Packages of the core env, imported to check that it is built (pyproject.toml `dependencies`).
pub const CORE_IMPORTS: &str = "import numpy, scipy, sklearn, mne, pyriemann, joblib, pandas";
/// Python of the core env built by `synaptext measure` (pyproject.toml: requires-python >= 3.10).
pub const CORE_PYTHON: &str = "3.11";
/// The official package index.
pub const PYPI: &str = "https://pypi.org/simple";
/// Variables that would point uv or pip at another package source; removed from the env build's environment so
/// it uses the official sources.
pub const MIRROR_VARS: [&str; 7] = [
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_EXTRA_INDEX_URL",
    "UV_INDEX",
    "UV_PYTHON_INSTALL_MIRROR",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
];

/// Experiments that `synaptext measure` has run end to end on a fresh machine (a new home directory, `env -i`, no
/// `SYNAPTEXT_*` or `BENCH_*` variables, the README's Quick start as written, the CLI from `cargo install`):
/// (experiment, the Azure ML job, the bench commit it ran). `supported` only says the steps are wired; this list says
/// which were actually run, and at which commit: the scripts may have changed since. Add an entry only with the job
/// that ran it.
/// The step script is tests/fresh_measure_azure.sh; earlier runs were E1.1 and E1.5 in job
/// gray_longan_sy8dbr92yd at d8cffb6 and E2.2 in job silly_boot_sgf1gsgxbh at 736afed.
pub const RUN_END_TO_END: [(&str, &str, &str); 3] = [
    ("E1.1", "plum_coat_p8xls0dmr0", "b638b41"),
    ("E1.5", "plum_coat_p8xls0dmr0", "b638b41"),
    ("E2.2", "plum_coat_p8xls0dmr0", "b638b41"),
];

/// The fresh-machine run of `id` through `synaptext measure`, if any: (job, commit).
pub fn run_end_to_end(id: &str) -> Option<(&'static str, &'static str)> {
    RUN_END_TO_END.iter().find(|(e, _, _)| *e == id).map(|(_, job, commit)| (*job, *commit))
}

/// Experiments a family script covers but that `synaptext measure` cannot finish yet, or that have no measured value
/// for it to finish with (E4.10), with the reason. Checked before the status, so an experiment here stays not wired
/// when its status leaves `planned`.
pub const NOT_FINISHABLE: [(&str, &str); 10] = [
    (
        "E4.4",
        "`synaptext run E4.4` runs `--stage all` (train, then eval), which needs the preprocessing and wav2vec feature \
         cache of run_brainmagick.py's CPU-only `--stage prepare`; `setup.sh prepare E4.4` makes only the MEG-MASC \
         completion files, so the run would stop on a missing cache. It is wired together with an end-to-end run",
    ),
    (
        "E4.5",
        "`setup.sh` sets up E4.5 (E4.4's env, data and prepare step), but `synaptext run E4.5` alone runs none of its \
         controls: they are the stages of pipeline/pipelines/e45_brainmagick.toml (five brainmagick trainings with \
         run_brainmagick.py --variant, then run_e45_brainmagick.py's re-scoring) and run_e45_megxl.py, which read \
         E4.4's saved evaluations and preprocessing cache and E4.3's saved test predictions. E4.4 is not finishable \
         yet, and `synaptext measure` has no step that runs an experiment's prerequisites first. It is wired \
         together with E4.4's end-to-end run",
    ),
    (
        "E4.6",
        "`synaptext run E4.6` runs `--stage all` (train, then eval), which needs the preprocessing and wav2vec feature \
         cache of run_brainmagick.py's CPU-only `--stage prepare` (its PREPARED.json); `setup.sh prepare E4.6` runs \
         check_brennan.py and links the recordings only, so the run would stop on a missing cache. It is wired \
         together with an end-to-end run",
    ),
    (
        "E4.10",
        "E4.10 is a memory probe for E4.3 with no published value: its smoke run reports the training peak only, and \
         `synaptext measure` ends in a measured value compared with a published one. `setup.sh prepare E4.10`, then \
         `synaptext run E4.10`, runs the probe itself",
    ),
    (
        "E4.12",
        "`synaptext run E4.12` runs one part of it (--part megxl or simpleb2t) and stops when no part is named: the \
         experiment is the stages of pipeline/pipelines/e412.toml (E4.3's prepare, the window export, nine trainings and \
         a CPU aggregate), and the aggregate re-scores E4.3's saved test predictions. `synaptext measure` has no step \
         that runs an experiment's prerequisites first, and E4.12 has no published value to compare with",
    ),
    (
        "E5.2",
        "`synaptext run E5.2` runs its default stage `all`, which leaves out `models`: S1's word-rate and encoding models \
         are a separate GPU fit (run_tang2023.py --stage models), so decoding would stop on missing files. It is \
         wired together with an end-to-end run",
    ),
    (
        "E5.3",
        "`synaptext run E5.3` runs its default stage `all`, which leaves out `models`: S2's and S3's word-rate and \
         encoding models are a separate GPU fit per subject (run_tang2023.py --subjects S2 --stage models, then S3), \
         so decoding would stop on missing files. It is wired together with an end-to-end run",
    ),
    (
        "E5.4",
        "`synaptext run E5.4` (timepoints.py) recomputes from E5.2's and E5.3's saved decodes and window scores; it decodes \
         nothing, so on a fresh machine it would stop on missing score files until E5.2 and E5.3 have run there. It \
         is wired together with an end-to-end run",
    ),
    (
        "E5.5",
        "`synaptext run E5.5` (run_controls.py) decodes the controlled responses with the subject's word-rate and encoding \
         models and contrasts them with E5.2's or E5.3's scores; the models are a separate GPU fit \
         (run_tang2023.py --stage models), so decoding would stop on missing files. It is wired together with an \
         end-to-end run",
    ),
    (
        "E5.6",
        "`synaptext run E5.6` runs its default stage `all`, which leaves out `models` and `models-imagined`: each \
         subject's word-rate, perceived and imagined encoding models are separate GPU fits (run_tang2023.py \
         --stage models, then --stage models-imagined), so decoding would stop on missing files. It is wired \
         together with an end-to-end run",
    ),
];

fn not_finishable(id: &str) -> Option<&'static str> {
    NOT_FINISHABLE.iter().find(|(e, _)| *e == id).map(|(_, why)| *why)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Support {
    Wired,
    NotWired(String),
}

impl Support {
    /// `run_end_to_end` is true only for an experiment in [`RUN_END_TO_END`], with its job and commit.
    pub fn to_json(&self, id: &str) -> Value {
        let run = run_end_to_end(id).filter(|_| *self == Support::Wired);
        let mut v = json!({
            "supported": *self == Support::Wired,
            "run_end_to_end": run.is_some(),
            "run_end_to_end_job": run.map(|r| r.0),
            "run_end_to_end_commit": run.map(|r| r.1),
        });
        if let Support::NotWired(why) = self {
            v["reason"] = json!(why);
        }
        v
    }
}

/// Whether `synaptext measure` supports `e`, with the reason when it does not. `setup` is what the family's
/// `setup.sh` said about `e` (None when the family has none).
pub fn support(e: &Experiment, setup: Option<&SetupState>) -> Support {
    if let Some(why) = not_finishable(&e.id) {
        return Support::NotWired(why.to_string());
    }
    if e.status == "planned" {
        return Support::NotWired("status is planned: its run is not set up yet (docs/experiments.md)".into());
    }
    if let Some(st) = setup {
        return match &st.env {
            Check::NotCovered(why) => Support::NotWired(format!("{} does not cover {}: {why}", st.script, e.id)),
            _ => Support::Wired,
        };
    }
    match e.family.as_str() {
        "inner_speech_eeg" if e.env == "core" => Support::Wired,
        "inner_speech_eeg" => Support::NotWired(format!(
            "env {} has no setup script or lock file in the repository (only pipeline/experiments.toml names it)",
            e.env
        )),
        other => Support::NotWired(format!(
            "families/{other}/setup.sh does not exist (the entry `synaptext measure` calls: families/SETUP.md)"
        )),
    }
}

/// Arguments `synaptext measure` passes to the run script after `--` (`synaptext run <id> --gpu N -- <these>`): what the
/// experiment's launchers pass (families/reading_eeg/azure_zuco.sh).
/// * The reading-EEG runners (E2.1-E2.6) and inner speech's run_h4.py (E1.6) default to `--device cpu`, which a job
///   granted a card refuses (synaptext/gpu.py `bench_device`): their GPU runs take `--device cuda`. The others need
///   nothing: listening_meg's run_libribrain.py defaults to `--device cuda`, semantic_fmri's run_tang2023.py has no
///   `--device`.
/// * E2.4 and E2.5 train t5-large with `--grad-ckpt t5` (lead ruling): their `gpu_mem_mib` was measured with it, and
///   without it batch 32 runs out of memory at a 24576 MiB cap (pipeline/experiments.toml).
pub fn run_args(e: &Experiment) -> &'static [&'static str] {
    match (e.family.as_str(), e.id.as_str()) {
        ("reading_eeg", "E2.4" | "E2.5") => &["--device", "cuda", "--grad-ckpt", "t5"],
        ("reading_eeg", _) if e.gpus > 0 => &["--device", "cuda"],
        ("inner_speech_eeg", "E1.6") => &["--device", "cuda"],
        _ => &[],
    }
}

/// `families/<family>/setup.sh` when it exists.
pub fn setup_script(repo: &Path, family: &str) -> Option<PathBuf> {
    Some(repo.join("families").join(family).join("setup.sh")).filter(|p| p.is_file())
}

/// The answer of one `setup.sh <step> <id> --check` (families/SETUP.md exit codes).
#[derive(Debug, Clone, PartialEq)]
pub enum Check {
    /// Exit 0.
    Done,
    /// Exit 1.
    NotDone,
    /// Exit 2 with a reason: the script does not know this experiment.
    NotCovered(String),
    /// Exit 3: this machine cannot do the step (missing tool, disk floor, an unsourced site env file).
    Cannot(String),
    /// Anything else (another code, no answer): not known.
    Unknown(String),
}

impl Check {
    pub fn from_exit(code: Option<i32>, reason: Option<String>) -> Self {
        let why = |d: &str| reason.clone().unwrap_or_else(|| d.to_string());
        match code {
            Some(0) => Check::Done,
            Some(1) => Check::NotDone,
            Some(2) if reason.is_some() => Check::NotCovered(why("")),
            Some(3) => Check::Cannot(why("this machine cannot do this step (exit 3)")),
            Some(c) => Check::Unknown(why(&format!("exit {c}"))),
            None => Check::Unknown(why("killed by a signal")),
        }
    }
    pub fn to_json(&self) -> Value {
        match self {
            Check::Done => json!({"state": "done"}),
            Check::NotDone => json!({"state": "not_done"}),
            Check::NotCovered(r) => json!({"state": "not_covered", "reason": r}),
            Check::Cannot(r) => json!({"state": "cannot", "reason": r}),
            Check::Unknown(r) => json!({"state": "unknown", "reason": r}),
        }
    }
}

/// What a family's `setup.sh` says about one experiment: its `env` and `prepare` steps (`--check`).
#[derive(Debug, Clone, PartialEq)]
pub struct SetupState {
    /// The script, relative to the repository (`families/<family>/setup.sh`).
    pub script: String,
    pub env: Check,
    pub prepare: Check,
}

impl SetupState {
    pub fn to_json(&self) -> Value {
        json!({"script": self.script, "env": self.env.to_json(), "prepare": self.prepare.to_json()})
    }
}

/// Asks every family `setup.sh` about the experiments of its family that are not planned (`env` and `prepare`,
/// `--check`). The checks run in the workspace when it exists, so "done" is this machine's; else in a throwaway
/// one, which only answers which experiments a script covers (a check never builds or downloads, but may create
/// cache directories, which must not appear in a home directory that has no workspace yet).
pub fn probe_setup(paths: &Paths, cfg: &Config) -> BTreeMap<String, SetupState> {
    let mut out = BTreeMap::new();
    let todo: Vec<(&Experiment, PathBuf)> = cfg
        .experiments
        .iter()
        .filter(|e| e.status != "planned")
        .filter_map(|e| setup_script(&paths.repo, &e.family).map(|s| (e, s)))
        .collect();
    if todo.is_empty() {
        return out;
    }
    let scratch = std::env::temp_dir().join(format!("synaptext-setup-check-{}", std::process::id()));
    let env: Result<Vec<(String, String)>, String> = if paths.has_workspace() {
        paths.child_env().map_err(|e| format!("{e:#}"))
    } else {
        let r = scratch.join("root");
        let mut v = Vec::new();
        v.extend(crate::env::all("SYNAPTEXT_ROOT", r.display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_DATA", r.join("datasets").display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_RUNS", r.join("runs").display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_PROFILE", paths.profile.as_str()));
        Ok(v)
    };
    let _ = std::fs::create_dir_all(&scratch);
    for (e, script) in todo {
        let rel = script.strip_prefix(&paths.repo).unwrap_or(&script).display().to_string();
        let ask = |step: &str| -> Check {
            let env = match &env {
                Ok(v) => v,
                Err(why) => return Check::Unknown(format!("not checked: {why}")),
            };
            let reason = scratch.join(format!("{}.{step}.reason", e.id));
            let _ = std::fs::remove_file(&reason);
            let st = Command::new("bash")
                .arg(&script)
                .args([step, e.id.as_str(), "--check"])
                .current_dir(&paths.repo)
                .envs(env.iter().map(|(k, v)| (k, v)))
                .envs(crate::env::all("SYNAPTEXT_REASON_FILE", reason.display().to_string()))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let why = std::fs::read_to_string(&reason).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            match st {
                Ok(st) => Check::from_exit(st.code(), why),
                Err(err) => Check::Unknown(format!("could not start bash: {err}")),
            }
        };
        let env_check = ask("env");
        let prepare = if matches!(env_check, Check::NotCovered(_)) { env_check.clone() } else { ask("prepare") };
        out.insert(e.id.clone(), SetupState { script: rel, env: env_check, prepare });
    }
    let _ = std::fs::remove_dir_all(&scratch);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::paths::Paths;

    #[test]
    fn only_experiments_with_a_fresh_machine_job_say_run_end_to_end() {
        let ids: Vec<&str> = RUN_END_TO_END.iter().map(|(e, _, _)| *e).collect();
        assert_eq!(ids, ["E1.1", "E1.5", "E2.2"]);
        // The job and commit come from the list itself, so a new fresh-machine run changes one place.
        let (job, commit) = run_end_to_end("E2.2").expect("E2.2 has a fresh-machine run");
        assert_eq!(
            Support::Wired.to_json("E2.2"),
            json!({"supported": true, "run_end_to_end": true, "run_end_to_end_job": job,
                   "run_end_to_end_commit": commit})
        );
        for id in ["E1.2", "E2.1", "E2.6", "E4.1", "E4.2"] {
            assert_eq!(
                Support::Wired.to_json(id),
                json!({"supported": true, "run_end_to_end": false, "run_end_to_end_job": null,
                       "run_end_to_end_commit": null}),
                "{id}"
            );
        }
        let no = Support::NotWired("why".into()).to_json("E2.2");
        assert_eq!(
            no,
            json!({"supported": false, "run_end_to_end": false, "run_end_to_end_job": null,
                   "run_end_to_end_commit": null, "reason": "why"})
        );
    }

    #[test]
    fn wired_experiments_of_the_real_pipeline() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo, tmp.path().to_path_buf())).unwrap();
        let wired: Vec<&str> =
            cfg.experiments.iter().filter(|e| support(e, None) == Support::Wired).map(|e| e.id.as_str()).collect();
        assert_eq!(wired, ["E1.1", "E1.2", "E1.3", "E1.4", "E1.5", "E1.7", "E1.8"], "without any setup.sh answer");
        for e in cfg.experiments.iter().filter(|e| support(e, None) == Support::Wired) {
            assert_eq!((e.gpus, e.env.as_str()), (0, "core"), "{}", e.id);
        }
        let e16 = cfg.experiment("E1.6").unwrap();
        assert!(
            matches!(support(e16, None), Support::NotWired(r) if r.contains("inner_speech_eeg_cu128 has no setup script"))
        );
    }

    #[test]
    fn a_setup_script_decides_which_experiments_of_its_family_are_wired() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo.clone(), tmp.path().to_path_buf())).unwrap();
        let e22 = cfg.experiment("E2.2").unwrap();
        let st =
            |env: Check| SetupState { script: "families/reading_eeg/setup.sh".into(), env, prepare: Check::NotDone };
        assert_eq!(support(e22, Some(&st(Check::NotDone))), Support::Wired);
        assert_eq!(support(e22, Some(&st(Check::Cannot("no git".into())))), Support::Wired, "the doctor blocks it");
        let not = support(e22, Some(&st(Check::NotCovered("usage: setup.sh env|prepare <E2.2|E2.3>".into()))));
        assert!(
            matches!(&not, Support::NotWired(r) if r.starts_with("families/reading_eeg/setup.sh does not cover E2.2: usage")),
            "{not:?}"
        );
        assert!(setup_script(&repo, "reading_eeg").is_some() && setup_script(&repo, "no_such_family").is_none());
        let mut other = e22.clone();
        other.family = "no_such_family".into();
        assert!(
            matches!(support(&other, None), Support::NotWired(r) if r.starts_with("families/no_such_family/setup.sh does not exist")),
            "a family without setup.sh is not wired"
        );
    }

    #[test]
    fn reading_eeg_gpu_runs_get_device_cuda() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo, tmp.path().to_path_buf())).unwrap();
        for id in ["E2.1", "E2.2", "E2.3", "E2.6"] {
            assert_eq!(run_args(cfg.experiment(id).unwrap()), ["--device", "cuda"], "{id}");
        }
        for id in ["E2.4", "E2.5"] {
            assert_eq!(run_args(cfg.experiment(id).unwrap()), ["--device", "cuda", "--grad-ckpt", "t5"], "{id}");
        }
        assert!(run_args(cfg.experiment("E1.1").unwrap()).is_empty());
        assert_eq!(
            run_args(cfg.experiment("E1.6").unwrap()),
            ["--device", "cuda"],
            "run_h4.py defaults to --device cpu"
        );
        assert!(run_args(cfg.experiment("E4.1").unwrap()).is_empty(), "run_libribrain.py defaults to --device cuda");
        assert!(run_args(cfg.experiment("E5.2").unwrap()).is_empty(), "run_tang2023.py has no --device");
    }

    /// An experiment in NOT_FINISHABLE stays not wired whatever its status and its script say, so the status cleanup
    /// that moves E4.4, E4.6 or E5.3 out of `planned` does not wire a run that would skip a stage.
    #[test]
    fn not_finishable_experiments_stay_not_wired_once_their_status_changes() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo, tmp.path().to_path_buf())).unwrap();
        let ids: Vec<&str> = NOT_FINISHABLE.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, ["E4.4", "E4.5", "E4.6", "E4.10", "E4.12", "E5.2", "E5.3", "E5.4", "E5.5", "E5.6"]);
        for (id, why) in NOT_FINISHABLE {
            let mut e = cfg.experiment(id).unwrap().clone();
            e.status = "ready".into();
            let covered =
                SetupState { script: "families/x/setup.sh".into(), env: Check::NotDone, prepare: Check::NotDone };
            assert_eq!(support(&e, Some(&covered)), Support::NotWired(why.into()), "{id}");
            e.status = "planned".into();
            assert_eq!(support(&e, Some(&covered)), Support::NotWired(why.into()), "{id}: the reason, not the status");
        }
        let mut e = cfg.experiment("E4.1").unwrap().clone();
        e.status = "ready".into();
        let covered = SetupState { script: "families/x/setup.sh".into(), env: Check::NotDone, prepare: Check::Done };
        assert_eq!(support(&e, Some(&covered)), Support::Wired, "a covered experiment outside the list is wired");
    }

    #[test]
    fn check_answers_follow_the_setup_exit_codes() {
        let r = || Some("why".to_string());
        assert_eq!(Check::from_exit(Some(0), None), Check::Done);
        assert_eq!(Check::from_exit(Some(1), None), Check::NotDone);
        assert_eq!(Check::from_exit(Some(2), r()), Check::NotCovered("why".into()));
        assert!(matches!(Check::from_exit(Some(2), None), Check::Unknown(_)), "2 without a reason: a shell error");
        assert_eq!(Check::from_exit(Some(3), r()), Check::Cannot("why".into()));
        assert!(matches!(Check::from_exit(None, None), Check::Unknown(_)));
    }

    /// The real family scripts answer as families/SETUP.md says: each covers the experiments of its family, and in an
    /// empty workspace no family env is done (or the machine lacks a tool: exit 3), except for the experiments that
    /// run on the core env (inner speech's E1.1-E1.5, E1.7 and E1.8), whose script has no env of its own to make and
    /// answers done. Nor is any prepare step done, except for the experiments in `NOTHING_TO_PREPARE` and those of
    /// inner speech, whose script answers done because there is nothing to make. An experiment a script does not know
    /// gets its usage line. Planned experiments and families without a script are not asked. Runs bash; the scratch
    /// workspace keeps the home directory untouched.
    #[test]
    fn the_family_scripts_cover_their_experiments() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut paths = Paths::for_tests(repo, tmp.path().join("ws"));
        paths.profile = crate::profile::Profile::Local;
        let mut cfg = Config::load(&paths).unwrap();
        let mut unknown = cfg.experiment("E2.2").unwrap().clone();
        unknown.id = "E2.99".into();
        cfg.experiments.push(unknown);
        // A planned experiment in a family that has a script, so the case is there whatever experiments.toml plans.
        let mut planned = cfg.experiment("E4.1").unwrap().clone();
        planned.id = "E4.98".into();
        planned.status = "planned".into();
        cfg.experiments.push(planned);
        let got = probe_setup(&paths, &cfg);
        // families/listening_meg/setup.sh, header: "prepare ... E4.1, E4.2: nothing." Pinned both ways: if one of them
        // gains a prepare step, or another experiment's prepare says done in an empty workspace, this test fails.
        const NOTHING_TO_PREPARE: [&str; 2] = ["E4.1", "E4.2"];
        for id in [
            "E2.1", "E2.2", "E2.3", "E2.4", "E2.5", "E2.6", "E4.1", "E4.2", "E4.5", "E5.2", "E5.3", "E5.4", "E5.5",
            "E5.6",
        ] {
            // E4.5, E5.2-E5.6: their script covers them, but `synaptext measure` cannot finish them yet (NOT_FINISHABLE)
            let wired = not_finishable(id).map_or(Support::Wired, |w| Support::NotWired(w.into()));
            let st = &got[id];
            assert!(matches!(&st.env, Check::NotDone | Check::Cannot(_)), "{id}: {st:?}");
            if NOTHING_TO_PREPARE.contains(&id) {
                assert_eq!(st.prepare, Check::Done, "{id} has nothing to prepare: {st:?}");
            } else {
                assert!(matches!(&st.prepare, Check::NotDone | Check::Cannot(_)), "{id}: {st:?}");
            }
            assert_eq!(support(cfg.experiment(id).unwrap(), Some(st)), wired, "{id}");
        }
        assert_eq!(got["E4.1"].script, "families/listening_meg/setup.sh");
        assert!(matches!(&got["E2.99"].env, Check::NotCovered(r) if r.contains("usage")), "{:?}", got["E2.99"]);
        assert_eq!(got["E2.99"].prepare, got["E2.99"].env, "prepare is not asked once env says not covered");
        // Every experiment planned at test time (from experiments.toml, and E4.98 above), not a fixed id that a
        // finished run would move out of `planned`.
        let planned: Vec<&str> =
            cfg.experiments.iter().filter(|e| e.status == "planned").map(|e| e.id.as_str()).collect();
        assert!(planned.contains(&"E4.98"), "{planned:?}");
        for id in &planned {
            assert!(!got.contains_key(*id), "{id} is planned: planned experiments are not asked");
        }
        assert_eq!(got["E1.1"].script, "families/inner_speech_eeg/setup.sh");
        for id in ["E1.1", "E1.2", "E1.3", "E1.4", "E1.5", "E1.7", "E1.8"] {
            assert_eq!(
                (&got[id].env, &got[id].prepare),
                (&Check::Done, &Check::Done),
                "{id}: the core env, nothing to set up"
            );
        }
        assert!(matches!(&got["E1.6"].env, Check::NotDone | Check::Cannot(_)), "{:?}", got["E1.6"]);
        assert_eq!(got["E1.6"].prepare, Check::Done, "E1.6 has nothing to prepare");
        let mut wired: Vec<&str> = cfg
            .experiments
            .iter()
            .filter(|e| support(e, got.get(&e.id)) == Support::Wired)
            .map(|e| e.id.as_str())
            .collect();
        wired.sort();
        assert_eq!(
            wired,
            [
                "E1.1", "E1.2", "E1.3", "E1.4", "E1.5", "E1.6", "E1.7", "E1.8", "E10.1", "E10.2", "E2.1", "E2.2",
                "E2.3", "E2.4", "E2.5", "E2.6", "E4.1", "E4.2", "E4.3", "E9.1", "E9.3"
            ],
            "the supported list in crates/bench-cli/README.md"
        );
    }
}
