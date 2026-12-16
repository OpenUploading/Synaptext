//! A researcher's project (docs/design/dev-layer.md 2.0, 2.1): `bench-project.toml`, `configs/*.toml`, an optional `fork/`,
//! `records/` and the state directory `.bench/` (resolved configs, the test-use ledger, frozen comparison choices).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const PROJECT_FILE: &str = "bench-project.toml";
pub const STATE_DIR: &str = ".bench";
pub const RECORDS_DIR: &str = "records";
pub const CONFIGS_DIR: &str = "configs";
/// The measurement seeds of E2.2, E2.3 and E2.5: anchor and variant pair by seed.
pub const DEFAULT_SEEDS: [i64; 3] = [312, 1312, 2312];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectFile {
    pub name: String,
    /// The bench commit the project was made with (informational).
    #[serde(default)]
    pub bench: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Project {
    pub dir: PathBuf,
    pub file: ProjectFile,
}

impl Project {
    /// The project around `start`: the nearest directory at or above it with `bench-project.toml`.
    pub fn find(start: &Path) -> Result<Project> {
        let abs = std::fs::canonicalize(start).with_context(|| format!("{} not found", start.display()))?;
        let mut d = if abs.is_dir() { Some(abs.as_path()) } else { abs.parent() };
        while let Some(p) = d {
            let f = p.join(PROJECT_FILE);
            if f.is_file() {
                let text = std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?;
                let file: ProjectFile = toml::from_str(&text).with_context(|| format!("parsing {}", f.display()))?;
                if !segment(&file.name) {
                    bail!(
                        "{}: name {:?} must be one path segment of letters, digits, '.', '-' or '_'",
                        f.display(),
                        file.name
                    );
                }
                return Ok(Project { dir: p.to_path_buf(), file });
            }
            d = p.parent();
        }
        bail!(
            "no {PROJECT_FILE} at or above {}; make a project with `synaptext dev new <dir> --from <method>`",
            abs.display()
        )
    }

    pub fn state(&self) -> PathBuf {
        self.dir.join(STATE_DIR)
    }
}

/// A dev config (docs/design/dev-layer.md 2.1): the base method, the protocol and the delta.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DevConfig {
    pub base: String,
    pub protocol: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub code: Code,
    /// Card knob name -> value; anything unset keeps the measurement value.
    #[serde(default)]
    pub knobs: BTreeMap<String, toml::Value>,
    #[serde(default)]
    pub run: Run,
    #[serde(default)]
    pub checkpoints: Checkpoints,
    #[serde(default)]
    pub compare: CompareChoice,
    /// Written by `synaptext tune` only: a trial of a tune, or the config a tune chose (`dev/tune.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tune: Option<TuneBlock>,
}

/// Where a tuned config came from. A trial (`trial`) is trained by `synaptext tune` and never tested; the chosen config
/// (`chosen`, `result_sha256`) is retrained at the card's seeds and tested after `synaptext dev prereg`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TuneBlock {
    /// The tune's name (its space file's stem).
    pub name: String,
    /// The sha256 of the space file the tune was locked to.
    pub space_sha256: String,
    /// This config is trial `trial` of the tune.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial: Option<u32>,
    /// This config holds the knobs of trial `chosen`, the tune's choice on val.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<u32>,
    /// The sha256 of the tune's result.json that made the choice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_sha256: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Code {
    /// The fork's directory, relative to the project; unset runs the pinned upstream tree.
    #[serde(default)]
    pub fork: Option<String>,
    /// `<module>.<symbol>` (a card hook) -> `<module>:<symbol>` in the run's source tree.
    #[serde(default)]
    pub replace: BTreeMap<String, String>,
    /// Protected paths the fork edits on purpose (docs/design/dev-layer.md 3.3).
    #[serde(default)]
    pub declare: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub seeds: Vec<i64>,
}

impl Default for Run {
    fn default() -> Self {
        Run { seeds: DEFAULT_SEEDS.to_vec() }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Checkpoints {
    /// best | all (M1a: test evaluates the kept best checkpoint, so `none` is refused).
    pub keep: String,
}

impl Default for Checkpoints {
    fn default() -> Self {
        Checkpoints { keep: "best".into() }
    }
}

/// The comparison choice, frozen at the config's first test evaluation (docs/design/dev-layer.md 3.9).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CompareChoice {
    /// `anchor` (M1a); `zoo:<method>@<protocol>` and `records/<…>` come later.
    pub against: String,
    /// One of the protocol's primary metrics; default the protocol's headline.
    #[serde(default)]
    pub headline: Option<String>,
}

impl Default for CompareChoice {
    fn default() -> Self {
        CompareChoice { against: "anchor".into(), headline: None }
    }
}

/// A config read from its file, with its project.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub project: Project,
    pub path: PathBuf,
    /// The file name without `.toml`: the config's name in run dirs, records and the ledger.
    pub name: String,
    pub cfg: DevConfig,
}

pub fn load_config(path: &Path) -> Result<Loaded> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let cfg: DevConfig = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if path.extension().and_then(|e| e.to_str()) != Some("toml") || !segment(&name) || name == "anchor" {
        bail!(
            "{}: a config is <name>.toml, name of letters, digits, '.', '-' or '_' (and not \"anchor\")",
            path.display()
        );
    }
    let project = Project::find(path)?;
    let path = std::fs::canonicalize(path)?;
    Ok(Loaded { project, path, name, cfg })
}

/// One path segment that is also a valid part of a job id.
pub fn segment(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

/// The config `synaptext dev new` writes: the card's measurement recipe under the protocol, with the delta empty.
/// `seeds` are the card's measurement seeds (`DEFAULT_SEEDS` when the card names none).
pub fn starter_config(method: &str, protocol: &str, fork: bool, hooks: &[String], seeds: &[i64]) -> String {
    let seeds = if seeds.is_empty() { &DEFAULT_SEEDS[..] } else { seeds };
    let mut s = format!(
        "# A dev config (docs/design/dev-layer.md 2.1). With nothing below changed this is the measurement recipe of {method}\n\
         # under {protocol}: `synaptext train` on it runs what the anchor runs, on your fork's code when [code] fork is set.\n\
         base = \"{method}\"\n\
         protocol = \"{protocol}\"\n\
         description = \"\"\n\n[code]\n"
    );
    if fork {
        s.push_str(
            "fork = \"fork\"                  # the fork `synaptext dev new --fork` made; commit your changes there\n",
        );
    } else {
        s.push_str(
            "# fork = \"fork\"                # a fork of the pinned upstream tree (`synaptext dev new --fork`)\n",
        );
    }
    match hooks.first() {
        Some(h) => s.push_str(&format!(
            "replace = {{}}                    # e.g. {{ \"{h}\" = \"{}:MyClass\" }} (the card's hooks.replace)\n",
            h.rsplit_once('.').map_or("module", |(m, _)| m)
        )),
        None => s.push_str("replace = {}\n"),
    }
    s.push_str(
        "declare = []                    # protected paths your fork edits on purpose\n\n\
         [knobs]                         # names from the card; anything unset keeps the measurement value\n\n\
         [run]\n",
    );
    s.push_str(&format!("seeds = {seeds:?}           # the measurement seeds, so anchor and variant pair by seed\n\n"));
    s.push_str(
        "[checkpoints]\nkeep = \"best\"                   # best | all\n\n\
         [compare]                       # frozen at the first test evaluation\nagainst = \"anchor\"\n",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_starter_config_parses_and_has_an_empty_delta() {
        for fork in [false, true] {
            let text = starter_config(
                "wang_bart",
                "zuco1-srnrtsr-disjoint@1",
                fork,
                &["model_decoding.BrainTranslator".into()],
                &[],
            );
            let c: DevConfig = toml::from_str(&text).unwrap();
            assert_eq!(c.base, "wang_bart");
            assert_eq!(c.code.fork.is_some(), fork);
            assert!(c.code.replace.is_empty() && c.knobs.is_empty() && c.code.declare.is_empty());
            assert_eq!(c.run.seeds, DEFAULT_SEEDS.to_vec());
            assert_eq!((c.checkpoints.keep.as_str(), c.compare.against.as_str()), ("best", "anchor"));
        }
        let text = starter_config("libribrain_speech", "libribrain-speech-ses12@1", true, &[], &[0, 1, 2]);
        let c: DevConfig = toml::from_str(&text).unwrap();
        assert_eq!(c.run.seeds, vec![0, 1, 2], "a card's measurement seeds go to the starter config");
    }

    #[test]
    fn configs_and_projects_are_found_and_checked() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("proj");
        std::fs::create_dir_all(p.join("configs")).unwrap();
        std::fs::write(p.join(PROJECT_FILE), "name = \"proj\"\n").unwrap();
        let c = p.join("configs").join("wang_x.toml");
        std::fs::write(&c, starter_config("wang_bart", "zuco1-srnrtsr-disjoint@1", false, &[], &[])).unwrap();
        let l = load_config(&c).unwrap();
        assert_eq!((l.name.as_str(), l.project.file.name.as_str()), ("wang_x", "proj"));
        std::fs::write(p.join("configs").join("anchor.toml"), "base = \"x\"\nprotocol = \"y\"\n").unwrap();
        assert!(load_config(&p.join("configs").join("anchor.toml")).is_err(), "anchor is the anchor's name");
        std::fs::write(p.join("configs").join("bad.toml"), "base = \"x\"\nprotocol = \"y\"\ntypo = 1\n").unwrap();
        assert!(load_config(&p.join("configs").join("bad.toml")).is_err(), "unknown keys are refused");
        let lone = d.path().join("lone.toml");
        std::fs::write(&lone, "base = \"x\"\nprotocol = \"y\"\n").unwrap();
        assert!(format!("{:#}", load_config(&lone).unwrap_err()).contains(PROJECT_FILE));
    }
}
