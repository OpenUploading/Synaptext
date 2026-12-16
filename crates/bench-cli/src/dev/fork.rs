//! Forks of a card's upstream tree (docs/design/dev-layer.md 3.6): a git repository whose tag `synaptext/upstream` is the pinned
//! commit with the card's patch series applied, on a branch `dev` the researcher commits to. The tag's tree must be
//! the card's `upstream_tree`, so a run names its code as "the measured tree plus these commits".

use crate::protocol::sha256_hex;
use crate::zoo::{Card, Upstream};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const UPSTREAM_TAG: &str = "synaptext/upstream";
pub const PRISTINE_TAG: &str = "synaptext/pristine";
pub const BRANCH: &str = "dev";

/// The one upstream source tree of a card (M1a cards have exactly one) and its pin from the family's upstream.lock.
/// What an example card's pin names as its source: the bench's own code.
pub const BENCH_SOURCE: &str = "synaptext";

pub struct Pin {
    pub upstream: Upstream,
    /// The full commit sha.
    pub commit: String,
    /// The clone's directory name under `<workspace>/upstream/`.
    pub clone_dir: String,
}

impl Pin {
    pub fn of(repo: &Path, card: &Card) -> Result<Pin> {
        let upstream = match card.upstream.values().collect::<Vec<_>>().as_slice() {
            [u] => (*u).clone(),
            _ => bail!(
                "card {} has {} upstream trees; the dev layer runs cards with one (M1a)",
                card.id,
                card.upstream.len()
            ),
        };
        let lock = repo.join("families").join(&card.family).join("upstream.lock");
        let text = std::fs::read_to_string(&lock).with_context(|| format!("reading {}", lock.display()))?;
        for line in text.lines().map(str::trim).filter(|l| !l.starts_with('#')) {
            let mut w = line.split_whitespace();
            if let (Some(pin), Some(dir)) = (w.next(), w.next()) {
                if let Some((key, sha)) = pin.split_once('@') {
                    if key == upstream.lock_key {
                        return Ok(Pin { upstream, commit: sha.to_string(), clone_dir: dir.to_string() });
                    }
                }
            }
        }
        bail!("{} pins no {}", lock.display(), upstream.lock_key)
    }

    /// The pin of an example card (`status = "example"`), whose code is the bench's own: its tree is the sha256 of the
    /// driver module's file, so an edit to the example's code is a new anchor key.
    pub fn bench(repo: &Path, card: &Card) -> Result<Pin> {
        let d = card.driver.as_ref().with_context(|| format!("example card {} has no [driver]", card.id))?;
        let file = repo.join(format!("{}.py", d.module.replace('.', "/")));
        let bytes = std::fs::read(&file).with_context(|| format!("reading {} (the driver)", file.display()))?;
        let tree = sha256_hex(&bytes);
        let upstream = Upstream {
            lock_key: BENCH_SOURCE.into(),
            series: vec![],
            upstream_tree: tree.clone(),
            licence: "Apache-2.0".into(),
        };
        Ok(Pin { upstream, commit: tree, clone_dir: String::new() })
    }

    /// `<owner>/<repo>@<short sha>`, as records name the upstream.
    pub fn label(&self) -> String {
        format!("{}@{}", self.upstream.lock_key, &self.commit[..self.commit.len().min(7)])
    }

    pub fn url(&self) -> String {
        format!("https://github.com/{}.git", self.upstream.lock_key)
    }
}

pub fn git(dir: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .with_context(|| format!("running git {} in {}", args.join(" "), dir.display()))?;
    if !out.status.success() {
        bail!("git {} in {}: {}", args.join(" "), dir.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
}

/// The directory an anchor runs from, under the workspace's `upstream/`: the pinned clone, or, for a card with a patch
/// series, the measurement path's worktree `_patched/<clone>` (families/<family>/patch_series.sh), which holds the pinned
/// commit with the series staged. So an anchor runs the code our measured runs ran.
pub fn anchor_dir(workspace: &Path, pin: &Pin) -> PathBuf {
    let up = workspace.join("upstream");
    if pin.upstream.series.is_empty() {
        up.join(&pin.clone_dir)
    } else {
        up.join("_patched").join(&pin.clone_dir)
    }
}

/// The tree an anchor's source holds, to compare with the card's `upstream_tree`. A pristine clone: its HEAD's tree. A
/// patched worktree: the tree of its index, refused when HEAD is not the pinned commit or a tracked file differs from
/// the index. Like patch_series.sh's `series_check`, this writes nothing into the clone or the worktree: the index is
/// copied (its mtime kept, so git still distrusts entries written in the same second) and the objects `write-tree`
/// makes go to a scratch folder that is removed afterwards.
pub fn anchor_tree(dir: &Path, pin: &Pin) -> Result<String> {
    if pin.upstream.series.is_empty() {
        return git(dir, &["rev-parse", "HEAD^{tree}"]);
    }
    let head = git(dir, &["rev-parse", "HEAD"])?;
    if head != pin.commit {
        bail!("{} is at {head}, not the pinned {}", dir.display(), pin.commit);
    }
    let abs = |p: String| if Path::new(&p).is_absolute() { PathBuf::from(p) } else { dir.join(p) };
    let index = abs(git(dir, &["rev-parse", "--git-path", "index"])?);
    let objects = abs(git(dir, &["rev-parse", "--git-common-dir"])?).join("objects");
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let scratch = std::env::temp_dir().join(format!("synaptext-anchor-tree-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(scratch.join("objects")).with_context(|| format!("creating {}", scratch.display()))?;
    let result = (|| -> Result<String> {
        let copy = scratch.join("index");
        let st = Command::new("cp").arg("-p").arg(&index).arg(&copy).status().context("running cp -p")?;
        if !st.success() {
            bail!("copying {} failed", index.display());
        }
        let run = |args: &[&str]| {
            Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .env("GIT_INDEX_FILE", &copy)
                .env("GIT_OBJECT_DIRECTORY", scratch.join("objects"))
                .env("GIT_ALTERNATE_OBJECT_DIRECTORIES", &objects)
                .output()
                .with_context(|| format!("running git {} in {}", args.join(" "), dir.display()))
        };
        if !run(&["diff", "--quiet"])?.status.success() {
            bail!("{}: a tracked file differs from the staged patch series (rebuild it with setup.sh)", dir.display());
        }
        let out = run(&["write-tree"])?;
        if !out.status.success() {
            bail!("git write-tree in {}: {}", dir.display(), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    })();
    let _ = std::fs::remove_dir_all(&scratch);
    result
}

/// git with a neutral committer identity, for the commits `synaptext` itself makes (the patch series).
fn git_as_bench(dir: &Path, args: &[&str]) -> Result<String> {
    let mut all =
        vec!["-c", "user.name=synaptext", "-c", "user.email=synaptext@localhost", "-c", "commit.gpgsign=false"];
    all.extend_from_slice(args);
    git(dir, &all)
}

/// Makes `dest` a fork of the card's upstream tree. The source is the workspace's pinned clone when it holds the
/// commit, else GitHub. Refuses an existing non-empty `dest`, and removes `dest` again when the tree check fails.
pub fn create(repo: &Path, workspace: Option<&Path>, card: &Card, dest: &Path) -> Result<serde_json::Value> {
    let pin = Pin::of(repo, card)?;
    if dest.exists() && std::fs::read_dir(dest)?.next().is_some() {
        bail!("{} exists and is not empty", dest.display());
    }
    let local = workspace.map(|w| w.join("upstream").join(&pin.clone_dir));
    let source = match &local {
        Some(l) if git(l, &["cat-file", "-e", &format!("{}^{{commit}}", pin.commit)]).is_ok() => {
            l.display().to_string()
        }
        _ => pin.url(),
    };
    let parent = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let st = Command::new("git")
        .args(["clone", "--quiet", "--no-checkout", &source])
        .arg(dest)
        .status()
        .context("running git clone")?;
    if !st.success() {
        bail!("git clone {source} failed");
    }
    let made = (|| -> Result<serde_json::Value> {
        git(dest, &["checkout", "--quiet", "-b", BRANCH, &pin.commit])?;
        git(dest, &["tag", PRISTINE_TAG, &pin.commit])?;
        for patch in &pin.upstream.series {
            let p = repo.join(patch);
            git(dest, &["apply", "--index", &p.display().to_string()])?;
            git_as_bench(dest, &["commit", "--quiet", "-m", &format!("synaptext: patch series: {patch}")])?;
        }
        let tree = git(dest, &["rev-parse", "HEAD^{tree}"])?;
        if tree != pin.upstream.upstream_tree {
            bail!(
                "the fork's tree {tree} is not the card's upstream_tree {} ({} with its patch series)",
                pin.upstream.upstream_tree,
                pin.label()
            );
        }
        git(dest, &["tag", UPSTREAM_TAG, "HEAD"])?;
        let _ = git(dest, &["remote", "rename", "origin", "upstream"]);
        Ok(serde_json::json!({
            "dir": dest.display().to_string(), "source": source, "upstream": pin.label(), "branch": BRANCH,
            "tags": [PRISTINE_TAG, UPSTREAM_TAG], "upstream_tree": tree,
        }))
    })();
    if made.is_err() {
        let _ = std::fs::remove_dir_all(dest);
    }
    made
}

/// What a run needs to know about a fork's code.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub dir: PathBuf,
    pub commit: String,
    /// The tree of the upstream tag ([`upstream_tag`]).
    pub upstream_tree: String,
    /// No uncommitted change to tracked files and no untracked file outside .gitignore.
    pub clean: bool,
    /// The `git status --porcelain` lines that make the tree unclean (empty when `clean`).
    pub dirty: Vec<String>,
    /// Files changed between the upstream tag and HEAD.
    pub changed: Vec<String>,
    /// sha256 of `git diff --binary <upstream tag> HEAD`.
    pub diff_sha256: String,
    pub commits: usize,
}

/// The fork's upstream tag: [`UPSTREAM_TAG`], or its older id (src/legacy.rs) in a fork made before the rename.
pub fn upstream_tag(dir: &Path) -> &'static str {
    let has = |t: &str| git(dir, &["rev-parse", "-q", "--verify", &format!("refs/tags/{t}")]).is_ok();
    match crate::legacy::older(UPSTREAM_TAG) {
        Some(old) if !has(UPSTREAM_TAG) && has(old) => old,
        _ => UPSTREAM_TAG,
    }
}

pub fn inspect(dir: &Path) -> Result<State> {
    if git(dir, &["rev-parse", "--git-dir"]).is_err() {
        bail!("{} is not a git repository (make a fork with `synaptext dev new --fork`)", dir.display());
    }
    let tag = upstream_tag(dir);
    let upstream_tree = git(dir, &["rev-parse", &format!("{tag}^{{tree}}")]).with_context(|| {
        format!("{} has no tag {UPSTREAM_TAG}: not a fork `synaptext dev new --fork` made", dir.display())
    })?;
    let commit = git(dir, &["rev-parse", "HEAD"])?;
    let porcelain = git(dir, &["status", "--porcelain"])?;
    let unclean: Vec<String> = dirty(&porcelain).into_iter().map(String::from).collect();
    let clean = unclean.is_empty();
    let changed: Vec<String> =
        git(dir, &["diff", "--name-only", tag, "HEAD"])?.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    let diff = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["diff", "--binary", tag, "HEAD"])
        .output()
        .context("running git diff")?;
    let commits = git(dir, &["rev-list", "--count", &format!("{tag}..HEAD")])?.parse().unwrap_or(0);
    Ok(State {
        dir: dir.to_path_buf(),
        commit,
        upstream_tree,
        clean,
        dirty: unclean,
        changed,
        diff_sha256: sha256_hex(&diff.stdout),
        commits,
    })
}

/// The lines of `git status --porcelain` that make a tree unclean: all of them except untracked Python bytecode
/// caches, which running the code writes into the tree (`?? __pycache__/`, `?? x.pyc`); they are never code.
pub fn dirty(porcelain: &str) -> Vec<&str> {
    porcelain
        .lines()
        .filter(|l| !l.is_empty())
        .filter(|l| {
            let untracked_cache = l.strip_prefix("?? ").is_some_and(|p| {
                let p = p.trim_matches('"');
                p.ends_with("__pycache__/") || p.ends_with(".pyc")
            });
            !untracked_cache
        })
        .collect()
}

/// The first lines of `git status --porcelain` that make a fork unclean, for a refusal to name them: at most ten, then
/// how many more.
pub fn dirty_summary(lines: &[String]) -> String {
    const SHOWN: usize = 10;
    let mut s: Vec<String> = lines.iter().take(SHOWN).map(|l| format!("`{l}`")).collect();
    if lines.len() > SHOWN {
        s.push(format!("and {} more", lines.len() - SHOWN));
    }
    s.join(", ")
}

/// The changed files that are protected paths (a path, or a file under a protected directory).
pub fn protected_touched(changed: &[String], protected: &[String]) -> Vec<String> {
    let mut out: Vec<String> = changed
        .iter()
        .filter(|c| protected.iter().any(|p| *c == p || c.starts_with(&format!("{}/", p.trim_end_matches('/')))))
        .cloned()
        .collect();
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_untracked_bytecode_caches_are_ignored() {
        let st = "?? __pycache__/\n?? util/__pycache__/\n?? a.pyc\n M data.py\n?? new.py\n";
        assert_eq!(dirty(st), vec![" M data.py", "?? new.py"]);
        assert!(dirty("").is_empty());
    }

    #[test]
    fn protected_paths_match_files_and_directories() {
        let changed = vec!["data.py".to_string(), "model_decoding.py".into(), "util/x.py".into(), "data.py.bak".into()];
        let prot = vec!["data.py".to_string(), "eval_decoding.py".into(), "util/".into()];
        assert_eq!(protected_touched(&changed, &prot), vec!["data.py".to_string(), "util/x.py".into()]);
    }

    fn sh(dir: &Path, args: &[&str]) {
        git_as_bench(dir, args).unwrap();
    }

    /// A fixture upstream repository, a card pinning it, and a fork made from it by `create` (local source).
    #[test]
    fn a_fork_is_made_tree_checked_and_inspected() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().join("ws");
        let up = ws.join("upstream").join("o__r");
        std::fs::create_dir_all(&up).unwrap();
        sh(&up, &["init", "-q"]);
        std::fs::write(up.join("data.py"), "x = 1\n").unwrap();
        std::fs::write(up.join("model_decoding.py"), "class BrainTranslator: pass\n").unwrap();
        sh(&up, &["add", "."]);
        sh(&up, &["commit", "-qm", "upstream"]);
        let sha = git(&up, &["rev-parse", "HEAD"]).unwrap();
        let tree = git(&up, &["rev-parse", "HEAD^{tree}"]).unwrap();
        let repo = d.path().join("repo");
        std::fs::create_dir_all(repo.join("families/fam")).unwrap();
        std::fs::write(repo.join("families/fam/upstream.lock"), format!("# pins\no/r@{sha}  o__r\n")).unwrap();
        let card_toml = |tree: &str| {
            format!(
                "id = \"m\"\nfamily = \"fam\"\ntitle = \"t\"\npaper = \"p\"\nadapter_api = 1\nmeasured_in = [\"E1\"]\n\
                 [upstream.u]\nlock_key = \"o/r\"\nupstream_tree = \"{tree}\"\nlicence = \"none\"\n\
                 [env]\nname = \"e\"\nlock = \"l.txt\"\nsetup = [\"s\", \"E1\"]\npython = \"3.8\"\ntorch = \"1.9\"\n\
                 [controls]\nzero = \"zero@1\"\n[protocols]\nallowed = [\"p@1\"]\ndefault = \"p@1\"\n\
                 [resources]\ngpus_per_seed = 1\ngpu_mem_mib = 1\n"
            )
        };
        let card: Card = toml::from_str(&card_toml(&tree)).unwrap();
        let fork = d.path().join("proj").join("fork");
        let made = create(&repo, Some(&ws), &card, &fork).unwrap();
        assert_eq!(made["source"], up.display().to_string());
        let s = inspect(&fork).unwrap();
        assert_eq!(
            (s.upstream_tree.as_str(), s.commit.as_str(), s.clean, s.commits),
            (tree.as_str(), sha.as_str(), true, 0)
        );
        assert!(s.changed.is_empty());
        assert_eq!(git(&fork, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap(), BRANCH);

        std::fs::create_dir_all(fork.join("__pycache__")).unwrap();
        std::fs::write(fork.join("__pycache__/data.cpython-38.pyc"), "b").unwrap();
        assert!(inspect(&fork).unwrap().clean, "bytecode caches a run writes are not changes");
        std::fs::write(fork.join("new_module.py"), "y = 1\n").unwrap();
        assert!(!inspect(&fork).unwrap().clean, "an untracked source file");
        std::fs::remove_file(fork.join("new_module.py")).unwrap();
        std::fs::write(fork.join("data.py"), "x = 2\n").unwrap();
        assert!(!inspect(&fork).unwrap().clean, "an uncommitted edit");
        sh(&fork, &["commit", "-qam", "edit the loader"]);
        let s = inspect(&fork).unwrap();
        assert_eq!((s.clean, s.commits, s.changed.clone()), (true, 1, vec!["data.py".to_string()]));
        assert_ne!(s.diff_sha256, sha256_hex(b""));

        let other: Card = toml::from_str(&card_toml(&"0".repeat(40))).unwrap();
        let bad = d.path().join("proj").join("fork2");
        assert!(format!("{:#}", create(&repo, Some(&ws), &other, &bad).unwrap_err()).contains("upstream_tree"));
        assert!(!bad.exists(), "a fork whose tree does not match is removed");
        assert!(create(&repo, Some(&ws), &card, &fork).is_err(), "an existing fork is never overwritten");
    }

    /// A card with a patch series: its anchor runs from the staged worktree under `_patched/`, whose index tree is the
    /// card's tree, the same tree a fork gets by committing the series; nothing is written into the clone.
    #[test]
    fn a_patched_anchor_is_the_staged_worktree_and_its_tree_is_the_forks() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().join("ws");
        let up = ws.join("upstream").join("o__r");
        std::fs::create_dir_all(&up).unwrap();
        sh(&up, &["init", "-q"]);
        std::fs::write(up.join("hpo.py"), "a = 1\n").unwrap();
        sh(&up, &["add", "."]);
        sh(&up, &["commit", "-qm", "upstream"]);
        let sha = git(&up, &["rev-parse", "HEAD"]).unwrap();
        let repo = d.path().join("repo");
        std::fs::create_dir_all(repo.join("families/fam/patches")).unwrap();
        std::fs::write(repo.join("families/fam/upstream.lock"), format!("o/r@{sha}  o__r\n")).unwrap();
        let patch = "diff --git a/hpo.py b/hpo.py\n--- a/hpo.py\n+++ b/hpo.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n";
        std::fs::write(repo.join("families/fam/patches/p.diff"), patch).unwrap();
        let wt = ws.join("upstream/_patched/o__r");
        sh(&up, &["worktree", "add", "-q", "--detach", &wt.display().to_string(), &sha]);
        sh(&wt, &["apply", "--index", &repo.join("families/fam/patches/p.diff").display().to_string()]);
        let objects_before = git(&up, &["count-objects"]).unwrap();
        let card_toml = |tree: &str| {
            format!(
                "id = \"m\"\nfamily = \"fam\"\ntitle = \"t\"\npaper = \"p\"\nadapter_api = 1\nmeasured_in = [\"E1\"]\n\
                 [upstream.u]\nlock_key = \"o/r\"\nseries = [\"families/fam/patches/p.diff\"]\nupstream_tree = \"{tree}\"\n\
                 licence = \"none\"\n[env]\nname = \"e\"\nlock = \"l.txt\"\nsetup = [\"s\", \"E1\"]\npython = \"3.10\"\n\
                 torch = \"2.7\"\n[controls]\nnoise = \"n@1\"\n[protocols]\nallowed = [\"p@1\"]\ndefault = \"p@1\"\n\
                 [resources]\ngpus_per_seed = 1\ngpu_mem_mib = 1\n"
            )
        };
        let probe: Card = toml::from_str(&card_toml(&"0".repeat(40))).unwrap();
        let pin = Pin::of(&repo, &probe).unwrap();
        assert_eq!(anchor_dir(&ws, &pin), wt);
        let tree = anchor_tree(&wt, &pin).unwrap();
        assert_ne!(tree, git(&up, &["rev-parse", "HEAD^{tree}"]).unwrap(), "the staged series changes the tree");
        assert_eq!(git(&up, &["count-objects"]).unwrap(), objects_before, "nothing is written into the clone");

        let card: Card = toml::from_str(&card_toml(&tree)).unwrap();
        let fork = d.path().join("proj/fork");
        create(&repo, Some(&ws), &card, &fork).unwrap();
        assert_eq!(inspect(&fork).unwrap().upstream_tree, tree, "the fork commits the series: the same tree");

        std::fs::write(wt.join("hpo.py"), "a = 3\n").unwrap();
        assert!(format!("{:#}", anchor_tree(&wt, &pin).unwrap_err()).contains("differs from the staged patch series"));
        let unpatched: Card =
            toml::from_str(&card_toml(&tree).replace("series = [\"families/fam/patches/p.diff\"]\n", "")).unwrap();
        assert_eq!(anchor_dir(&ws, &Pin::of(&repo, &unpatched).unwrap()), up, "no series: the pinned clone");
    }

    /// Runs `restore_git_modes` of scripts/azure/git_modes.sh on `runs`, as entry.sh does after restoring run state;
    /// returns what it logged.
    fn restore_git_modes(runs: &Path) -> String {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/azure/git_modes.sh");
        let out = Command::new("bash")
            .args([
                "-c",
                r#"set -euo pipefail; log() { printf '%s\n' "$*"; }; source "$1"; restore_git_modes "$2""#,
                "_",
            ])
            .arg(&script)
            .arg(runs)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    }

    /// Seen in run 3 of the first M4 slice (docs/design/dev-layer.md, section 6):
    /// a dev project's fork goes to the state mount and back between two attempts of a job (sync.sh:
    /// `rsync -r`, which keeps no modes; entry.sh: `cp -r`), and git reads a changed executable bit as an uncommitted
    /// change, so `synaptext submit` refused the fork. The dev_m4a sequence makes the fork (`dev new --fork`) and
    /// commits nothing (an empty delta). After the round trip, the mode restore puts back the index's executable bits
    /// and logs each path; a content change, or a lost file, still makes the fork unclean.
    #[test]
    fn a_fork_is_clean_after_the_state_round_trip_and_the_mode_restore() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().join("ws");
        let up = ws.join("upstream").join("o__r");
        std::fs::create_dir_all(&up).unwrap();
        sh(&up, &["init", "-q"]);
        sh(&up, &["config", "core.fileMode", "true"]);
        std::fs::write(up.join("data.py"), "x = 1\n").unwrap();
        std::fs::write(up.join("model_decoding.py"), "class BrainTranslator: pass\n").unwrap();
        std::fs::write(up.join("run.sh"), "#!/bin/sh\n").unwrap();
        mode(&up.join("run.sh"), 0o755);
        sh(&up, &["add", "."]);
        sh(&up, &["commit", "-qm", "upstream"]);
        let tree = git(&up, &["rev-parse", "HEAD^{tree}"]).unwrap();
        let sha = git(&up, &["rev-parse", "HEAD"]).unwrap();
        let repo = d.path().join("repo");
        std::fs::create_dir_all(repo.join("families/fam")).unwrap();
        std::fs::write(repo.join("families/fam/upstream.lock"), format!("o/r@{sha}  o__r\n")).unwrap();
        let card: Card = toml::from_str(&format!(
            "id = \"m\"\nfamily = \"fam\"\ntitle = \"t\"\npaper = \"p\"\nadapter_api = 1\nmeasured_in = [\"E1\"]\n\
             [upstream.u]\nlock_key = \"o/r\"\nupstream_tree = \"{tree}\"\nlicence = \"none\"\n\
             [env]\nname = \"e\"\nlock = \"l.txt\"\nsetup = [\"s\", \"E1\"]\npython = \"3.8\"\ntorch = \"1.9\"\n\
             [controls]\nzero = \"zero@1\"\n[protocols]\nallowed = [\"p@1\"]\ndefault = \"p@1\"\n\
             [resources]\ngpus_per_seed = 1\ngpu_mem_mib = 1\n"
        ))
        .unwrap();
        let runs = d.path().join("node1/runs");
        let fork = runs.join("_dev_projects/m4a/fork");
        create(&repo, Some(&ws), &card, &fork).unwrap();
        assert_eq!(git(&fork, &["ls-files", "-s", "run.sh"]).unwrap().split(' ').next(), Some("100755"));
        assert!(inspect(&fork).unwrap().clean, "the fresh fork");

        // one attempt's runs/ to the mount and the next attempt's back: every file with the mount's mode
        let mut n = 1;
        let round_trip = |from: &Path, n: &mut i32| -> PathBuf {
            *n += 1;
            let to = d.path().join(format!("node{n}/runs"));
            std::fs::create_dir_all(&to).unwrap();
            let st = Command::new("cp").arg("-r").arg(format!("{}/.", from.display())).arg(&to).status().unwrap();
            assert!(st.success());
            let f = to.join("_dev_projects/m4a/fork");
            mode(&f.join("data.py"), 0o777);
            mode(&f.join("model_decoding.py"), 0o777);
            mode(&f.join("run.sh"), 0o644);
            to
        };
        let runs2 = round_trip(&runs, &mut n);
        let fork2 = runs2.join("_dev_projects/m4a/fork");
        let s = inspect(&fork2).unwrap();
        assert!(!s.clean && s.dirty.len() == 3, "the round trip alone changes three modes: {:?}", s.dirty);
        assert!(dirty_summary(&s.dirty).contains("` M run.sh`"), "{}", dirty_summary(&s.dirty));
        let log = restore_git_modes(&runs2);
        for line in [
            "data.py set not executable (index 100644)",
            "model_decoding.py set not executable (index 100644)",
            "run.sh set executable (index 100755)",
            "3 file mode(s) restored from the index, 0 tracked file(s) missing",
        ] {
            assert!(log.contains(line), "{line:?} not in:\n{log}");
        }
        let s = inspect(&fork2).unwrap();
        assert!(s.clean && s.dirty.is_empty(), "after the restore: {:?}", s.dirty);
        assert_eq!(s.commit, sha, "HEAD is the commit the run used");
        assert!(restore_git_modes(&runs2).contains("0 file mode(s) restored"), "a second restore changes nothing");

        // a content change made before the round trip is still a change after the restore
        std::fs::write(fork.join("data.py"), "x = 2\n").unwrap();
        let runs3 = round_trip(&runs, &mut n);
        restore_git_modes(&runs3);
        let s = inspect(&runs3.join("_dev_projects/m4a/fork")).unwrap();
        assert_eq!(s.dirty, vec![" M data.py".to_string()], "only the content change is left");

        // a tracked file the round trip lost is logged and still makes the fork unclean
        std::fs::write(fork.join("data.py"), "x = 1\n").unwrap();
        let runs4 = round_trip(&runs, &mut n);
        let fork4 = runs4.join("_dev_projects/m4a/fork");
        std::fs::remove_file(fork4.join("model_decoding.py")).unwrap();
        let log = restore_git_modes(&runs4);
        assert!(log.contains("missing tracked file model_decoding.py"), "{log}");
        assert_eq!(inspect(&fork4).unwrap().dirty, vec![" D model_decoding.py".to_string()]);
    }

    #[test]
    fn a_refusal_names_at_most_ten_unclean_lines() {
        let lines: Vec<String> = (0..12).map(|i| format!(" M f{i}.py")).collect();
        let s = dirty_summary(&lines);
        assert!(s.starts_with("` M f0.py`, ` M f1.py`") && s.contains("` M f9.py`") && !s.contains("f10"), "{s}");
        assert!(s.ends_with("and 2 more"), "{s}");
        assert_eq!(dirty_summary(&lines[..1]), "` M f0.py`");
    }
}
