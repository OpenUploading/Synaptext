//! `synaptext data add|check|list|show` (docs/data.md; design docs/design/extensibility.md, X1): the data contract for
//! recordings of one's own. The work is `python -m synaptext.datacard` in the core env, as `synaptext audit`'s is; this
//! module resolves the workspace and the interpreter, passes the arguments through, and prints the document
//! (`--json`) or its lines. Exit codes are Python's: 0 ok (warnings allowed), 1 refused or an error, 3 a reader's
//! module is missing.

use crate::audit::{resolve_python, resolve_workspace, spawn_retrying};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use clap::builder::PossibleValuesParser;
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const MODALITIES: [&str; 6] = ["eeg", "meg", "ieeg", "ecog", "fmri", "emg"];
pub const TASKS: [&str; 6] = ["words", "sentences", "phonemes", "speech", "classes", "stories"];
pub const ACCESS: [&str; 3] = ["public", "on-request", "private"];

#[derive(Args)]
pub struct DataArgs {
    #[command(subcommand)]
    pub cmd: DataCmd,
    /// Python with the core env's packages (default: $SYNAPTEXT_PYTHON, else <workspace>/envs/core/bin/python).
    #[arg(long, global = true)]
    pub python: Option<PathBuf>,
}

#[derive(Subcommand)]
pub enum DataCmd {
    /// Describe a directory of recordings (BIDS, or the minimal layout: recordings.tsv and events TSVs) as a dataset:
    /// a card, a files manifest with sha256, a recordings table, an item index and a local label store, under
    /// <workspace>/datasets/local/<name>/. The recordings are read, never copied. Refuses, writing nothing, when a rule
    /// of `data check` fails.
    Add(Box<AddArgs>),
    /// Check a dataset: its tables against the card, its files against the manifest (size and time; --deep re-hashes
    /// and reads every header again), the card's [about] table, and every rule (docs/data.md §4).
    Check {
        /// `local:<name>` or `<name>`.
        dataset: String,
        /// Re-hash every file and read the recordings again; the tables must come out the same.
        #[arg(long)]
        deep: bool,
    },
    /// The datasets under <workspace>/datasets/local/.
    List,
    /// One dataset's card.
    Show {
        /// `local:<name>` or `<name>`.
        dataset: String,
    },
    /// Write a synthetic dataset to try the toolkit on (never real recordings), ready for `data add`. `eeg-classes`:
    /// EEG in the minimal layout, 2 participants x 3 runs of 16 one-second items of two classes, the first class
    /// carrying a 10 Hz rhythm (the first dev run of docs/research.md).
    Example {
        /// Which synthetic dataset to write.
        #[arg(value_parser = PossibleValuesParser::new(EXAMPLES))]
        example: String,
        /// The directory to write it into; it must be empty or absent.
        dir: PathBuf,
    },
}

/// The synthetic datasets of `synaptext data example`.
pub const EXAMPLES: [&str; 1] = ["eeg-classes"];

#[derive(Args)]
pub struct AddArgs {
    /// The directory: BIDS (dataset_description.json at the top) or the minimal layout (recordings.tsv at the top).
    pub dir: PathBuf,
    /// The kind of recording: picks the reader and how channels and sampling rates are read (docs/data.md).
    #[arg(long, value_parser = PossibleValuesParser::new(MODALITIES))]
    pub modality: String,
    /// What an item's label is: a word, a sentence, a phoneme, speech or not, a class, a story.
    #[arg(long, value_parser = PossibleValuesParser::new(TASKS))]
    pub task: String,
    /// The dataset's name (its id is local:<name>): 1-64 of a-z, 0-9, '_' or '-'.
    #[arg(long)]
    pub name: String,
    /// How the directory is laid out; auto: BIDS when dataset_description.json is at the top, minimal when
    /// recordings.tsv is.
    #[arg(long, default_value = "auto", value_parser = PossibleValuesParser::new(["auto", "bids", "minimal"]))]
    pub layout: String,
    /// Licence of the recordings ("none" keeps the dataset from ever being shared). Required.
    #[arg(long)]
    pub licence: Option<String>,
    /// Who may obtain the recordings. Required; `synaptext submit` refuses runs on a private dataset.
    #[arg(long, value_parser = PossibleValuesParser::new(ACCESS))]
    pub access: Option<String>,
    /// What the participants' consent covers. Required unless --access public.
    #[arg(long)]
    pub consent_note: Option<String>,
    /// A human-readable title for the card's [about] table (default: --name).
    #[arg(long)]
    pub title: Option<String>,
    /// Where the recordings come from, e.g. a URL or a DOI, for the card's [about] table.
    #[arg(long)]
    pub source: Option<String>,
    /// How to cite the recordings, for the card's [about] table.
    #[arg(long)]
    pub citation: Option<String>,
    /// The events column that holds the label (default: the first of label, word, sentence, text, value,
    /// trial_type).
    #[arg(long)]
    pub label_column: Option<String>,
    /// Keep only the event rows whose value in this column is one of --item-value.
    #[arg(long)]
    pub item_column: Option<String>,
    /// A value of --item-column to keep (repeat for more); rows with any other value are left out.
    #[arg(long = "item-value")]
    pub item_values: Vec<String>,
    /// An events column to keep as a grouping column of the index (repeat; default: story, sentence, trial and
    /// block where present). Values that are not short codes are kept as hashes.
    #[arg(long = "group")]
    pub groups: Vec<String>,
    /// The recordings' preprocessing, when the files do not say (for example maxfilter-sss).
    #[arg(long)]
    pub preprocessing: Option<String>,
    /// Add it again over an existing dataset of the same name.
    #[arg(long)]
    pub replace: bool,
    /// Read and check everything; write nothing.
    #[arg(long)]
    pub dry_run: bool,
}

pub fn name(cmd: &DataCmd) -> &'static str {
    match cmd {
        DataCmd::Add(_) => "data add",
        DataCmd::Check { .. } => "data check",
        DataCmd::List => "data list",
        DataCmd::Show { .. } => "data show",
        DataCmd::Example { .. } => "data example",
    }
}

fn absolute(p: &Path, cwd: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

/// The arguments of `python -m synaptext.datacard` (the module runs from the checkout, so paths are made absolute
/// against the caller's directory).
pub fn argv(cmd: &DataCmd, workspace: &Path, cwd: &Path) -> Vec<String> {
    let mut v: Vec<String> = vec!["-m".into(), "synaptext.datacard".into()];
    let opt = |v: &mut Vec<String>, flag: &str, val: &Option<String>| {
        if let Some(x) = val {
            v.extend([flag.to_string(), x.clone()]);
        }
    };
    match cmd {
        DataCmd::Add(a) => {
            v.extend(["add".into(), absolute(&a.dir, cwd).display().to_string()]);
            v.extend(["--modality".into(), a.modality.clone(), "--task".into(), a.task.clone()]);
            v.extend(["--name".into(), a.name.clone(), "--layout".into(), a.layout.clone()]);
            opt(&mut v, "--licence", &a.licence);
            opt(&mut v, "--access", &a.access);
            opt(&mut v, "--consent-note", &a.consent_note);
            opt(&mut v, "--title", &a.title);
            opt(&mut v, "--source", &a.source);
            opt(&mut v, "--citation", &a.citation);
            opt(&mut v, "--label-column", &a.label_column);
            opt(&mut v, "--item-column", &a.item_column);
            opt(&mut v, "--preprocessing", &a.preprocessing);
            for x in &a.item_values {
                v.extend(["--item-value".into(), x.clone()]);
            }
            for x in &a.groups {
                v.extend(["--group".into(), x.clone()]);
            }
            if a.replace {
                v.push("--replace".into());
            }
            if a.dry_run {
                v.push("--dry-run".into());
            }
        }
        DataCmd::Check { dataset, deep } => {
            v.extend(["check".into(), dataset.clone()]);
            if *deep {
                v.push("--deep".into());
            }
        }
        DataCmd::List => v.push("list".into()),
        DataCmd::Show { dataset } => v.extend(["show".into(), dataset.clone()]),
        DataCmd::Example { example, dir } => {
            v.extend(["example".into(), example.clone(), absolute(dir, cwd).display().to_string()]);
        }
    }
    v.extend(["--workspace".into(), workspace.display().to_string()]);
    v
}

/// `synaptext protocol new`: a local protocol from a dataset (docs/protocols-local.md; design docs/design/extensibility.md §3).
#[derive(Args, Clone, Debug)]
pub struct ProtocolNewArgs {
    /// The dataset, `local:<name>` or `<name>` (`synaptext data list`).
    #[arg(long)]
    pub data: String,
    /// The unit no value of which is in two roles.
    #[arg(long, value_parser = PossibleValuesParser::new(SPLITTERS), required_unless_present = "splitter")]
    pub held_out: Option<String>,
    /// A plugin splitter, `<plugin>:<name>@<n>` (`synaptext plugins list --kind splitter`, docs/plugins.md); it holds
    /// out its own unit, a grouping column of the dataset's index.
    #[arg(long)]
    pub splitter: Option<String>,
    /// A value of the held-out unit that goes to test (repeat): a participant or session code, `<session>/<run>`,
    /// a story. The values not given to --test or --val go to train.
    #[arg(long)]
    pub test: Vec<String>,
    /// A value of the held-out unit that goes to val (repeat).
    #[arg(long)]
    pub val: Vec<String>,
    /// Instead of --test/--val: percentages train,val,test of the items, reached by whole held-out values in a
    /// seeded random order (e.g. 80,10,10).
    #[arg(long, conflicts_with_all = ["test", "val"])]
    pub fractions: Option<String>,
    /// The seed of the random order --fractions uses; the same seed gives the same split.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// The protocol template (pipeline/protocols/templates/, or a plugin's `<plugin>:<name>@<n>`); default: the one for the
    /// dataset's task.
    #[arg(long)]
    pub template: Option<String>,
    /// The protocol's name (its id is local:<name>@<version>); default <dataset>-<held-out>.
    #[arg(long)]
    pub name: Option<String>,
    /// The version; default: the next one (a protocol is locked, so a different split is a new version).
    #[arg(long)]
    pub version: Option<u32>,
    /// Build and check the split; write nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Python with the core env's packages (default: $SYNAPTEXT_PYTHON, else <workspace>/envs/core/bin/python).
    #[arg(long)]
    pub python: Option<PathBuf>,
}

pub const SPLITTERS: [&str; 6] = ["participant", "session", "run", "story", "sentence", "trial"];

/// The arguments of `python -m synaptext.datacard protocol-new`.
/// `project` is the directory the command runs in, whose `synaptext-plugins.toml` is read (docs/plugins.md).
pub fn protocol_argv(a: &ProtocolNewArgs, workspace: &Path, repo: &Path, project: &Path) -> Vec<String> {
    let mut v: Vec<String> = vec!["-m".into(), "synaptext.datacard".into(), "protocol-new".into()];
    v.extend(["--data".into(), a.data.clone()]);
    for (flag, val) in [("--held-out", &a.held_out), ("--splitter", &a.splitter)] {
        if let Some(x) = val {
            v.extend([flag.to_string(), x.clone()]);
        }
    }
    for x in &a.test {
        v.extend(["--test".into(), x.clone()]);
    }
    for x in &a.val {
        v.extend(["--val".into(), x.clone()]);
    }
    for (flag, val) in [("--fractions", &a.fractions), ("--template", &a.template), ("--name", &a.name)] {
        if let Some(x) = val {
            v.extend([flag.to_string(), x.clone()]);
        }
    }
    v.extend(["--seed".into(), a.seed.to_string()]);
    if let Some(n) = a.version {
        v.extend(["--version".into(), n.to_string()]);
    }
    if a.dry_run {
        v.push("--dry-run".into());
    }
    for (flag, p) in [("--repo", repo), ("--workspace", workspace), ("--project", project)] {
        v.extend([flag.to_string(), p.display().to_string()]);
    }
    v
}

/// The workspace, as `synaptext audit` resolves it.
pub fn workspace(paths: &Paths) -> Result<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    resolve_workspace(paths.root().ok(), home.as_deref())
}

/// Runs the module; its document (the last non-empty line of stdout) and exit code.
fn run(paths: &Paths, a: &DataArgs) -> Result<(Value, i32)> {
    let ws = workspace(paths)?;
    let cwd = std::env::current_dir().context("the current directory")?;
    run_module(paths, a.python.as_deref(), argv(&a.cmd, &ws, &cwd))
}

pub fn run_module(paths: &Paths, python_flag: Option<&Path>, args: Vec<String>) -> Result<(Value, i32)> {
    let ws = workspace(paths)?;
    let python = resolve_python(
        python_flag,
        std::env::var_os("SYNAPTEXT_PYTHON").filter(|v| !v.is_empty()).map(PathBuf::from),
        Some(&ws),
        &paths.repo,
    )?;
    let module = args.iter().skip_while(|a| *a != "-m").nth(1).cloned().unwrap_or_default();
    let out = spawn_retrying(
        Command::new(&python)
            .args(args)
            .current_dir(&paths.repo)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit()),
    )
    .with_context(|| format!("starting {}", python.display()))?
    .wait_with_output()
    .context("waiting for Python")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let doc: Option<Value> =
        stdout.lines().rev().find(|l| !l.trim().is_empty()).and_then(|l| serde_json::from_str(l).ok());
    match doc {
        Some(d) => {
            let code = d["exit_code"].as_i64().map_or(1, |c| c as i32);
            Ok((d, code))
        }
        None => bail!(
            "python -m {module} exited {} without a result (messages above); interpreter {}",
            out.status.code().map_or("by a signal".to_string(), |c| c.to_string()),
            python.display()
        ),
    }
}

pub fn cmd(paths: &Paths, a: DataArgs, as_json: bool) -> Result<()> {
    let name = name(&a.cmd);
    let r = run(paths, &a);
    print_doc(name, r, as_json)
}

/// `synaptext protocol new`.
pub fn protocol_new(paths: &Paths, a: &ProtocolNewArgs, as_json: bool) -> Result<()> {
    let r = workspace(paths).and_then(|ws| {
        let cwd = std::env::current_dir().context("the current directory")?;
        run_module(paths, a.python.as_deref(), protocol_argv(a, &ws, &paths.repo, &cwd))
    });
    print_doc("protocol new", r, as_json)
}

pub fn print_doc(name: &str, r: Result<(Value, i32)>, as_json: bool) -> Result<()> {
    let (doc, code) = match r {
        Ok(r) => r,
        Err(e) if as_json => crate::output::emit(name, Err(e)),
        Err(e) => return Err(e),
    };
    if as_json {
        let mut doc = doc;
        doc.as_object_mut().map(|m| m.remove("lines"));
        println!("{}", serde_json::to_string_pretty(&crate::output::versioned(doc))?);
    } else {
        for l in doc["lines"].as_array().into_iter().flatten() {
            println!("{}", l.as_str().unwrap_or_default());
        }
        if doc["lines"].is_null() {
            println!("{}", json!(doc));
        }
    }
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct T {
        #[command(subcommand)]
        cmd: DataCmd,
    }

    fn parse(args: &[&str]) -> DataCmd {
        T::try_parse_from(std::iter::once("data").chain(args.iter().copied())).unwrap().cmd
    }

    /// Python's UTF-8 mode: the document comes out in UTF-8, in every locale.
    #[test]
    fn the_child_writes_utf8() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let py = d.path().join("python");
        std::fs::write(&py, "#!/bin/sh\necho '{\"exit_code\": 0, \"utf8\": \"'\"$PYTHONUTF8\"'\"}'\n").unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let paths = Paths::discover(Some(repo)).unwrap();
        let (doc, code) = run_module(&paths, Some(&py), vec!["-m".into(), "synaptext.datacard".into()]).unwrap();
        assert_eq!((doc["utf8"].as_str(), code), (Some("1"), 0));
    }

    #[test]
    fn add_passes_every_flag_and_an_absolute_directory() {
        let c = parse(&[
            "add",
            "rec",
            "--modality",
            "meg",
            "--task",
            "words",
            "--name",
            "labmeg",
            "--licence",
            "CC-BY-4.0",
            "--access",
            "private",
            "--consent-note",
            "lab",
            "--item-column",
            "trial_type",
            "--item-value",
            "word",
            "--group",
            "story",
            "--replace",
        ]);
        let v = argv(&c, Path::new("/ws"), Path::new("/home/u"));
        let s = v.join(" ");
        assert!(
            s.starts_with("-m synaptext.datacard add /home/u/rec --modality meg --task words --name labmeg"),
            "{s}"
        );
        for part in [
            "--licence CC-BY-4.0",
            "--access private",
            "--consent-note lab",
            "--item-column trial_type",
            "--item-value word",
            "--group story",
            "--replace",
        ] {
            assert!(s.contains(part), "{part}: {s}");
        }
        assert!(s.ends_with("--workspace /ws"), "{s}");
        assert!(!s.contains("--dry-run") && !s.contains("--title"), "{s}");
    }

    #[test]
    fn unknown_modality_task_or_access_is_a_usage_error() {
        for bad in [
            ["add", "d", "--modality", "mri", "--task", "words", "--name", "x"],
            ["add", "d", "--modality", "meg", "--task", "word", "--name", "x"],
        ] {
            assert!(T::try_parse_from(std::iter::once("data").chain(bad)).is_err(), "{bad:?}");
        }
        let bad = ["data", "add", "d", "--modality", "meg", "--task", "words", "--name", "x", "--access", "open"];
        assert!(T::try_parse_from(bad).is_err());
    }

    #[derive(Parser)]
    struct PN {
        #[command(flatten)]
        a: ProtocolNewArgs,
    }

    #[test]
    fn protocol_new_passes_its_flags() {
        let a = PN::try_parse_from([
            "new",
            "--data",
            "local:rd",
            "--held-out",
            "session",
            "--test",
            "ses-5",
            "--val",
            "ses-4",
            "--name",
            "x",
        ])
        .unwrap()
        .a;
        let s = protocol_argv(&a, Path::new("/ws"), Path::new("/repo"), Path::new("/here")).join(" ");
        assert!(s.starts_with("-m synaptext.datacard protocol-new --data local:rd --held-out session"), "{s}");
        for part in [
            "--test ses-5",
            "--val ses-4",
            "--name x",
            "--seed 0",
            "--repo /repo",
            "--workspace /ws",
            "--project /here",
        ] {
            assert!(s.contains(part), "{part}: {s}");
        }
        assert!(!s.contains("--fractions") && !s.contains("--version") && !s.contains("--dry-run"), "{s}");
        // --fractions excludes --test and --val; the held-out unit is one of the splitters.
        assert!(PN::try_parse_from([
            "new",
            "--data",
            "a",
            "--held-out",
            "session",
            "--fractions",
            "80,10,10",
            "--test",
            "x"
        ])
        .is_err());
        assert!(PN::try_parse_from(["new", "--data", "a", "--held-out", "subject"]).is_err());
        // A plugin splitter stands in for --held-out; one of the two is needed.
        let p = PN::try_parse_from(["new", "--data", "a", "--splitter", "example:block@1", "--fractions", "60,20,20"])
            .unwrap()
            .a;
        let s = protocol_argv(&p, Path::new("/ws"), Path::new("/repo"), Path::new("/here")).join(" ");
        assert!(s.contains("--splitter example:block@1") && !s.contains("--held-out"), "{s}");
        assert!(PN::try_parse_from(["new", "--data", "a", "--fractions", "60,20,20"]).is_err());
    }

    #[test]
    fn check_list_and_show() {
        let ws = Path::new("/ws");
        let cwd = Path::new("/");
        assert_eq!(
            argv(&parse(&["check", "local:a", "--deep"]), ws, cwd)[2..],
            ["check", "local:a", "--deep", "--workspace", "/ws"]
        );
        assert_eq!(argv(&parse(&["list"]), ws, cwd)[2..], ["list", "--workspace", "/ws"]);
        assert_eq!(argv(&parse(&["show", "a"]), ws, cwd)[2..], ["show", "a", "--workspace", "/ws"]);
        assert_eq!(
            argv(&parse(&["example", "eeg-classes", "synth"]), ws, cwd)[2..],
            ["example", "eeg-classes", "/synth", "--workspace", "/ws"]
        );
        assert!(T::try_parse_from(["data", "example", "meg-words", "x"]).is_err(), "an unknown example");
        assert_eq!(name(&parse(&["show", "a"])), "data show");
    }
}
