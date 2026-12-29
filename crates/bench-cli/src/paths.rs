//! Where things live: the repository checkout and the workspace (datasets, runs, envs, caches).
//!
//! The workspace roots come from `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA` and `SYNAPTEXT_RUNS`, which a site's env file sets. When
//! `SYNAPTEXT_ROOT` is unset, the workspace defaults to `~/.synaptext`, with `<workspace>/datasets` and
//! `<workspace>/runs`, so nobody needs site knowledge to start. `synaptext/paths.py` applies the same rules.
//!
//! The repository home (pipeline/, families/, synaptext/ ...) is found in this order (docs/design/dev-layer.md §6,
//! "Packaging"): `--repo`; `$SYNAPTEXT_REPO`; the nearest directory above the current one with pipeline/experiments.toml
//! (a checkout); then the snapshot packaged with this binary by the `synaptext` wheel (packaging/synaptext/), which
//! is copied once to `<workspace>/home/<version>-<commit>/` and used from there, so the user's pip env is never
//! written to and runs started from it have a stable home.

use crate::profile::Profile;
use anyhow::{bail, Context, Result};
use std::path::{Component, Path, PathBuf};
use std::sync::Once;

/// Default workspace directory, under the home directory.
pub const DEFAULT_WORKSPACE: &str = ".synaptext";

/// The default workspace under `home`: `~/.synaptext`. `synaptext/paths.py` and `families/lib/workspace.sh` apply the
/// same rule.
pub fn default_workspace(home: &Path) -> PathBuf {
    home.join(DEFAULT_WORKSPACE)
}

/// Where a workspace path came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// Set in the environment.
    Env,
    /// Derived: the default workspace, or `<SYNAPTEXT_ROOT>/datasets` and `<SYNAPTEXT_ROOT>/runs`.
    Default,
}

impl Origin {
    pub fn as_str(self) -> &'static str {
        match self {
            Origin::Env => "env",
            Origin::Default => "default",
        }
    }
}

/// The resolved workspace roots, or why there are none.
#[derive(Debug, Clone, PartialEq)]
pub struct Workspace {
    pub root: Option<(PathBuf, Origin)>,
    pub data: Option<(PathBuf, Origin)>,
    pub runs: Option<(PathBuf, Origin)>,
    /// Set when no default could be used: the message every workspace command fails with.
    pub missing: Option<String>,
}

/// Pure resolution, separated for tests. `var` reads an environment variable (empty counts as unset), `home` is
/// the home directory.
pub fn resolve_workspace(var: &dyn Fn(&str) -> Option<PathBuf>, home: Option<&Path>) -> Workspace {
    let (root, missing) = match (var("SYNAPTEXT_ROOT"), home) {
        (Some(r), _) => (Some((r, Origin::Env)), None),
        (None, Some(h)) => (Some((default_workspace(h), Origin::Default)), None),
        (None, None) => (
            None,
            Some("SYNAPTEXT_ROOT is not set and there is no home directory for the default workspace; set SYNAPTEXT_ROOT".into()),
        ),
    };
    let under = |var_name: &str, sub: &str| match var(var_name) {
        Some(p) => Some((p, Origin::Env)),
        None => root.as_ref().map(|(r, _)| (r.join(sub), Origin::Default)),
    };
    Workspace { data: under("SYNAPTEXT_DATA", "datasets"), runs: under("SYNAPTEXT_RUNS", "runs"), root, missing }
}

/// `p` as an absolute path: a relative one is taken from the current directory. The CLI starts its child processes in the
/// checkout, where a relative path would name another file. Symlinks stay as they are: a venv's `bin/python` is one, and
/// following it would leave the venv.
pub fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        return p.to_path_buf();
    }
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The snapshot directory, relative to the install prefix of the binary (`<prefix>/bin/synaptext`): where the wheel's
/// `.data/data/` files land (packaging/synaptext/).
pub const SNAPSHOT_DIR: &str = "share/synaptext/snapshot";
/// Where a packaged snapshot is copied, under the workspace root.
pub const HOME_DIR: &str = "home";
/// Written last into a copied snapshot: its presence means the copy is complete.
const COMPLETE: &str = ".synaptext-complete";

/// Where the repository home came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoOrigin {
    /// `--repo`.
    Flag,
    /// `$SYNAPTEXT_REPO`.
    Env,
    /// A directory above the current one with pipeline/experiments.toml.
    Checkout,
    /// The snapshot packaged with this binary, copied under the workspace.
    Snapshot,
}

impl RepoOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            RepoOrigin::Flag => "flag",
            RepoOrigin::Env => "env",
            RepoOrigin::Checkout => "checkout",
            RepoOrigin::Snapshot => "snapshot",
        }
    }
}

/// The packaged snapshot next to `exe` (`<prefix>/bin/synaptext` -> `<prefix>/share/synaptext/snapshot`), following
/// symlinks (`uv tool install` links the binary into another directory); None when there is none.
pub fn packaged_snapshot(exe: &Path) -> Option<PathBuf> {
    let exe = std::fs::canonicalize(exe).ok()?;
    let dir = exe.parent()?.parent()?.join(SNAPSHOT_DIR);
    dir.join("pipeline").join("experiments.toml").is_file().then_some(dir)
}

/// The name of a snapshot's copy: this binary's version and the snapshot's `COMMIT`.
pub fn snapshot_id(snapshot: &Path) -> Result<String> {
    let commit = std::fs::read_to_string(snapshot.join("COMMIT"))
        .with_context(|| format!("{} has no COMMIT file", snapshot.display()))?;
    let commit = commit.trim();
    if commit.is_empty() || !commit.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.') {
        bail!("{}: COMMIT must be one commit id", snapshot.display());
    }
    Ok(format!("{}-{commit}", env!("CARGO_PKG_VERSION")))
}

/// Copies `snapshot` to `<root>/home/<id>/` unless a complete copy is there; the copy's path and whether it was
/// made now. The copy goes to a temporary directory first and is renamed into place, so a copy interrupted half
/// way is never used, and two processes starting at once both end with the same complete copy.
pub fn unpack_snapshot(snapshot: &Path, root: &Path) -> Result<(PathBuf, bool)> {
    let id = snapshot_id(snapshot)?;
    let home = root.join(HOME_DIR);
    let dest = home.join(&id);
    if dest.join(COMPLETE).is_file() {
        return Ok((dest, false));
    }
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let tmp = home.join(format!(".{id}.tmp-{}", std::process::id()));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp)?;
    }
    copy_tree(snapshot, &tmp).with_context(|| format!("copying {} to {}", snapshot.display(), tmp.display()))?;
    std::fs::write(tmp.join(COMPLETE), format!("{id}\n"))?;
    if dest.exists() && !dest.join(COMPLETE).is_file() {
        // An incomplete copy from a run that was stopped before it renamed (an older layout): replace it.
        std::fs::remove_dir_all(&dest)?;
    }
    match std::fs::rename(&tmp, &dest) {
        Ok(()) => Ok((dest, true)),
        // Another process renamed its complete copy first.
        Err(_) if dest.join(COMPLETE).is_file() => {
            std::fs::remove_dir_all(&tmp)?;
            Ok((dest, false))
        }
        Err(e) => Err(e).with_context(|| format!("moving {} to {}", tmp.display(), dest.display())),
    }
}

/// Copies a directory tree: directories, regular files with their permissions, and symlinks as symlinks.
fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            std::os::unix::fs::symlink(std::fs::read_link(&src)?, &dst)?;
        } else if kind.is_dir() {
            copy_tree(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// Where `discover` looks, separated for tests.
pub struct HomeSearch<'a> {
    pub flag: Option<PathBuf>,
    pub env: Option<PathBuf>,
    pub cwd: &'a Path,
    /// This binary, for its packaged snapshot.
    pub exe: Option<&'a Path>,
    pub ws: &'a Workspace,
}

/// The repository home and where it came from; with the packaged snapshot, also whether it was copied now.
pub fn find_home(s: &HomeSearch) -> Result<(PathBuf, RepoOrigin, bool)> {
    if let Some(r) = &s.flag {
        return Ok((r.clone(), RepoOrigin::Flag, false));
    }
    if let Some(r) = &s.env {
        return Ok((r.clone(), RepoOrigin::Env, false));
    }
    if let Some(r) = find_repo(s.cwd) {
        return Ok((r, RepoOrigin::Checkout, false));
    }
    let not_found = format!(
        "no pipeline/experiments.toml above {}; run inside the repository, pass --repo or set SYNAPTEXT_REPO",
        s.cwd.display()
    );
    let Some(snapshot) = s.exe.and_then(packaged_snapshot) else { bail!("{not_found}") };
    let Some((root, _)) = &s.ws.root else {
        bail!(
            "{not_found}, or give the packaged snapshot a workspace: {}",
            s.ws.missing.clone().unwrap_or_else(|| "SYNAPTEXT_ROOT is not set".into())
        )
    };
    let (dest, made) = unpack_snapshot(&snapshot, root)?;
    Ok((dest, RepoOrigin::Snapshot, made))
}

/// Repository checkout plus the workspace roots.
#[derive(Debug, Clone)]
pub struct Paths {
    pub repo: PathBuf,
    /// Where `repo` came from: --repo, SYNAPTEXT_REPO, a checkout around the current directory, or the packaged snapshot.
    pub repo_origin: RepoOrigin,
    pub ws: Workspace,
    /// Which resource rules apply (profile.rs: `local` unless SYNAPTEXT_PROFILE names another).
    pub profile: Profile,
}

static ANNOUNCE: Once = Once::new();

impl Paths {
    pub fn discover(repo_override: Option<PathBuf>) -> Result<Self> {
        let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = var("HOME");
        let ws = resolve_workspace(&var, home.as_deref());
        let cwd = std::env::current_dir()?;
        let exe = std::env::current_exe().ok();
        let search =
            HomeSearch { flag: repo_override, env: var("SYNAPTEXT_REPO"), cwd: &cwd, exe: exe.as_deref(), ws: &ws };
        let (repo, repo_origin, made) = find_home(&search)?;
        // the variables are absolute already (env::adopt_absolute_paths); --repo may not be
        let repo = absolute(&repo);
        if !repo.join("pipeline").join("experiments.toml").is_file() {
            let how = match repo_origin {
                RepoOrigin::Env => "SYNAPTEXT_REPO names",
                _ => "pass --repo",
            };
            bail!("{} has no pipeline/experiments.toml; {how} a checkout", repo.display());
        }
        if made {
            eprintln!("synaptext: copied the packaged snapshot to {} (its home from now on)", repo.display());
        }
        let env = |k: &str| std::env::var(k).ok();
        let profile = Profile::select(env("SYNAPTEXT_PROFILE").as_deref(), &cwd)?;
        profile.check(&repo)?;
        Ok(Self { repo, repo_origin, ws, profile })
    }

    #[cfg(test)]
    pub fn for_tests(repo: PathBuf, root: PathBuf) -> Self {
        let e = |p: PathBuf| Some((p, Origin::Env));
        Self {
            repo,
            repo_origin: RepoOrigin::Checkout,
            ws: Workspace { data: e(root.join("datasets")), runs: e(root.join("runs")), root: e(root), missing: None },
            profile: Profile::Site,
        }
    }

    fn need(&self, v: &Option<(PathBuf, Origin)>, name: &str) -> Result<PathBuf> {
        match v {
            Some((p, o)) => {
                if *o == Origin::Default {
                    self.announce();
                }
                Ok(p.clone())
            }
            None => Err(anyhow::anyhow!("{}", self.ws.missing.clone().unwrap_or_else(|| format!("{name} is not set")))),
        }
    }
    /// Says once per process, on stderr, which workspace paths are in use: called by every path lookup that falls
    /// back to a default, and by commands that always name their workspace (`synaptext measure`).
    pub fn announce(&self) {
        ANNOUNCE.call_once(|| eprintln!("{}", self.workspace_line()));
    }
    /// One line naming the workspace paths in use and where they came from.
    pub fn workspace_line(&self) -> String {
        let show = |p: &Option<(PathBuf, Origin)>| match p {
            Some((p, o)) => format!("{} ({})", p.display(), o.as_str()),
            None => "(unset)".into(),
        };
        format!(
            "workspace: root {}, datasets {}, runs {}; profile {}",
            show(&self.ws.root),
            show(&self.ws.data),
            show(&self.ws.runs),
            self.profile.as_str()
        )
    }
    /// True when there is a workspace to inspect: SYNAPTEXT_ROOT is set, or the default workspace exists.
    pub fn has_workspace(&self) -> bool {
        match &self.ws.root {
            Some((_, Origin::Env)) => true,
            Some((p, Origin::Default)) => p.is_dir(),
            None => false,
        }
    }
    pub fn root(&self) -> Result<PathBuf> {
        self.need(&self.ws.root, "SYNAPTEXT_ROOT")
    }
    pub fn data(&self) -> Result<PathBuf> {
        self.need(&self.ws.data, "SYNAPTEXT_DATA")
    }
    pub fn runs(&self) -> Result<PathBuf> {
        self.need(&self.ws.runs, "SYNAPTEXT_RUNS")
    }
    /// The workspace variables a child process needs to see the same workspace and profile: the resolved
    /// roots (also the defaulted ones) and SYNAPTEXT_PROFILE, each also under its older name (`BENCH_*`) until
    /// that name is removed (env.rs).
    pub fn child_env(&self) -> Result<Vec<(String, String)>> {
        let mut v = Vec::new();
        v.extend(crate::env::all("SYNAPTEXT_ROOT", self.root()?.display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_DATA", self.data()?.display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_RUNS", self.runs()?.display().to_string()));
        v.extend(crate::env::all("SYNAPTEXT_PROFILE", self.profile.as_str()));
        Ok(v)
    }
    /// The workspace as JSON: each root with its origin (`env` or `default`), the profile, and why there is no
    /// workspace if there is none.
    pub fn to_json(&self) -> serde_json::Value {
        let one = |p: &Option<(PathBuf, Origin)>| match p {
            Some((p, o)) => serde_json::json!({"path": p.display().to_string(), "origin": o.as_str()}),
            None => serde_json::Value::Null,
        };
        let f = self.profile.bench_toml(&self.repo);
        let rules = f.strip_prefix(&self.repo).unwrap_or(&f).display().to_string();
        serde_json::json!({
            "repo": self.repo.display().to_string(),
            "repo_origin": self.repo_origin.as_str(),
            "root": one(&self.ws.root),
            "data": one(&self.ws.data),
            "runs": one(&self.ws.runs),
            "profile": self.profile.as_str(),
            "resource_rules": rules,
            "missing": self.ws.missing,
        })
    }
    pub fn env_summary(&self) -> String {
        let show = |p: &Option<(PathBuf, Origin)>| match p {
            Some((p, Origin::Env)) => p.display().to_string(),
            Some((p, Origin::Default)) => format!("{} (default)", p.display()),
            None => "(unset)".into(),
        };
        format!(
            "repo              {}\nSYNAPTEXT_ROOT    {}\nSYNAPTEXT_DATA    {}\nSYNAPTEXT_RUNS    {}\nprofile           {}",
            self.repo.display(),
            show(&self.ws.root),
            show(&self.ws.data),
            show(&self.ws.runs),
            self.profile.describe(&self.repo)
        )
    }
    /// Manifests live in our own space, never inside a dataset directory (some of those are read-only
    /// symlinks to other projects' data).
    pub fn manifest(&self, dataset: &str) -> Result<PathBuf> {
        Ok(self.data()?.join("_manifests").join(format!("{dataset}.tsv")))
    }
    pub fn jobs_dir(&self) -> Result<PathBuf> {
        Ok(self.runs()?.join("_jobs"))
    }
    pub fn python(&self, env: &str) -> Result<PathBuf> {
        Ok(self.root()?.join("envs").join(env).join("bin").join("python"))
    }
}

/// The nearest directory at or above `start` with pipeline/experiments.toml.
fn find_repo(start: &Path) -> Option<PathBuf> {
    start.ancestors().find(|p| p.join("pipeline").join("experiments.toml").is_file()).map(Path::to_path_buf)
}

/// A relative path with only normal components: no root, no `..`, no `.`. Used for every path that comes
/// from a manifest or a remote listing before it is joined under a dataset directory.
pub fn safe_relative(p: &str) -> Result<PathBuf> {
    // Check the raw segments: Path::components() silently drops interior "." segments.
    let bad_segment = p.split('/').any(|s| s.is_empty() || s == "." || s == "..");
    let path = Path::new(p);
    if p.is_empty() || bad_segment || path.components().any(|c| !matches!(c, Component::Normal(_))) {
        bail!("unsafe relative path {p:?}: must not be absolute or contain empty, '.' or '..' segments");
    }
    Ok(path.to_path_buf())
}

/// True if `p` (after resolving symlinks of its longest existing ancestor) lies under `root`.
pub fn resolves_under(p: &Path, root: &Path) -> bool {
    let mut probe = p.to_path_buf();
    let mut tail = Vec::new();
    while !probe.exists() {
        match (probe.file_name().map(|s| s.to_os_string()), probe.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                probe = parent.to_path_buf();
            }
            _ => return false,
        }
    }
    let (Ok(base), Ok(root)) = (probe.canonicalize(), root.canonicalize()) else { return false };
    let full = tail.iter().rev().fold(base, |acc, c| acc.join(c));
    full.starts_with(root)
}

/// `p` (absolute) as a path relative to the test process's current directory, for tests of relative arguments.
#[cfg(test)]
pub fn relative(p: &Path) -> PathBuf {
    let cwd = std::env::current_dir().unwrap();
    let up: PathBuf = cwd.components().filter(|c| matches!(c, Component::Normal(_))).map(|_| "..").collect();
    up.join(p.strip_prefix("/").unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_path_is_made_absolute_and_a_symlink_stays() {
        let t = tempfile::tempdir().unwrap();
        let t = std::fs::canonicalize(t.path()).unwrap();
        std::fs::write(t.join("python3.11"), "").unwrap();
        std::os::unix::fs::symlink(t.join("python3.11"), t.join("python")).unwrap();
        let link = t.join("python");
        assert!(relative(&link).is_relative() && relative(&link).exists());
        let a = absolute(&relative(&link));
        assert!(a.is_absolute() && a.ends_with("python"), "{}", a.display());
        assert_eq!(std::fs::canonicalize(&a).unwrap(), t.join("python3.11"));
        assert_eq!(absolute(&link), link, "an absolute path is unchanged");
        assert_eq!(absolute(Path::new("/w//x/./y/")).as_os_str(), "/w//x/./y/", "as given");
    }

    #[test]
    fn rejects_escaping_paths() {
        for bad in ["", "/etc/passwd", "../x", "a/../b", "./a", "a/./b"] {
            assert!(safe_relative(bad).is_err(), "{bad:?} accepted");
        }
        assert_eq!(safe_relative("sub-01/ses-01/x.fif").unwrap(), PathBuf::from("sub-01/ses-01/x.fif"));
        assert!(safe_relative("task1- SR/Matlab files/resultsZAB_SR.mat").is_ok());
    }

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<PathBuf> {
        let m: Vec<(String, PathBuf)> = pairs.iter().map(|(k, v)| (k.to_string(), PathBuf::from(v))).collect();
        move |k: &str| m.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    #[test]
    fn default_workspace_is_under_home_when_nothing_is_set() {
        let w = resolve_workspace(&vars(&[]), Some(Path::new("/home/u")));
        assert_eq!(w.root, Some((PathBuf::from("/home/u/.synaptext"), Origin::Default)));
        assert_eq!(w.data, Some((PathBuf::from("/home/u/.synaptext/datasets"), Origin::Default)));
        assert_eq!(w.runs, Some((PathBuf::from("/home/u/.synaptext/runs"), Origin::Default)));
        assert_eq!(w.missing, None);
    }

    #[test]
    fn site_variables_win_and_are_unchanged() {
        let v = vars(&[
            ("SYNAPTEXT_ROOT", "/data/B"),
            ("SYNAPTEXT_DATA", "/data/B/datasets"),
            ("SYNAPTEXT_RUNS", "/data/B/runs"),
        ]);
        let w = resolve_workspace(&v, Some(Path::new("/root")));
        assert_eq!(w.root, Some((PathBuf::from("/data/B"), Origin::Env)));
        assert_eq!(w.data, Some((PathBuf::from("/data/B/datasets"), Origin::Env)));
        assert_eq!(w.runs, Some((PathBuf::from("/data/B/runs"), Origin::Env)));
        // SYNAPTEXT_ROOT alone: data and runs go under it.
        let w = resolve_workspace(&vars(&[("SYNAPTEXT_ROOT", "/w")]), Some(Path::new("/h")));
        assert_eq!(w.data, Some((PathBuf::from("/w/datasets"), Origin::Default)));
        assert_eq!(w.runs, Some((PathBuf::from("/w/runs"), Origin::Default)));
    }

    #[test]
    fn no_home_and_no_root_is_a_missing_workspace() {
        let w = resolve_workspace(&vars(&[]), None);
        assert!(w.root.is_none() && w.missing.unwrap().contains("no home directory"));
    }

    #[test]
    fn symlink_out_of_root_is_detected() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("root");
        let other = t.path().join("other");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::os::unix::fs::symlink(&other, root.join("link")).unwrap();
        assert!(resolves_under(&root.join("own/new/file"), &root));
        assert!(!resolves_under(&root.join("link/file"), &root));
    }

    /// An install prefix as the wheel lays it out: `<prefix>/bin/synaptext` and the snapshot under share/.
    fn installed(prefix: &Path, commit: &str) -> PathBuf {
        let snap = prefix.join(SNAPSHOT_DIR);
        std::fs::create_dir_all(snap.join("pipeline")).unwrap();
        std::fs::create_dir_all(snap.join("families/x")).unwrap();
        std::fs::write(snap.join("pipeline/experiments.toml"), "").unwrap();
        std::fs::write(snap.join("families/x/setup.sh"), "#!/bin/sh\n").unwrap();
        std::os::unix::fs::symlink("setup.sh", snap.join("families/x/link.sh")).unwrap();
        std::fs::write(snap.join("COMMIT"), format!("{commit}\n")).unwrap();
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        std::fs::write(prefix.join("bin/synaptext"), "").unwrap();
        prefix.join("bin/synaptext")
    }

    fn ws_at(root: &Path) -> Workspace {
        Workspace { root: Some((root.to_path_buf(), Origin::Env)), data: None, runs: None, missing: None }
    }

    #[test]
    fn the_home_is_the_flag_then_the_repo_variable_then_a_checkout_then_the_packaged_snapshot() {
        let t = tempfile::tempdir().unwrap();
        let exe = installed(&t.path().join("venv"), "abc1234");
        let checkout = t.path().join("checkout");
        std::fs::create_dir_all(checkout.join("pipeline")).unwrap();
        std::fs::create_dir_all(checkout.join("sub/dir")).unwrap();
        std::fs::write(checkout.join("pipeline/experiments.toml"), "").unwrap();
        let elsewhere = t.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let ws = ws_at(&t.path().join("ws"));
        let s = |flag: Option<&str>, env: Option<&str>, cwd: &Path| {
            let search = HomeSearch {
                flag: flag.map(PathBuf::from),
                env: env.map(PathBuf::from),
                cwd,
                exe: Some(exe.as_path()),
                ws: &ws,
            };
            let (p, o, _) = find_home(&search).unwrap();
            (p, o)
        };
        let inner = checkout.join("sub/dir");
        assert_eq!(s(Some("/f"), Some("/e"), &inner), (PathBuf::from("/f"), RepoOrigin::Flag));
        assert_eq!(s(None, Some("/e"), &inner), (PathBuf::from("/e"), RepoOrigin::Env));
        assert_eq!(s(None, None, &inner), (checkout.clone(), RepoOrigin::Checkout));
        let want = t.path().join("ws/home").join(format!("{}-abc1234", env!("CARGO_PKG_VERSION")));
        assert_eq!(s(None, None, &elsewhere), (want, RepoOrigin::Snapshot));
    }

    #[test]
    fn the_packaged_snapshot_is_copied_once_with_its_files_and_links() {
        let t = tempfile::tempdir().unwrap();
        let prefix = t.path().join("venv");
        let exe = installed(&prefix, "abc1234");
        // `uv tool install` links the binary from another directory: the snapshot is found through the link.
        std::fs::create_dir_all(t.path().join("bin")).unwrap();
        std::os::unix::fs::symlink(&exe, t.path().join("bin/synaptext")).unwrap();
        let snap = packaged_snapshot(&t.path().join("bin/synaptext")).unwrap();
        assert_eq!(snap, std::fs::canonicalize(prefix.join(SNAPSHOT_DIR)).unwrap());
        let root = t.path().join("ws");
        let (dest, made) = unpack_snapshot(&snap, &root).unwrap();
        assert!(made);
        assert!(dest.join("pipeline/experiments.toml").is_file());
        assert_eq!(std::fs::read_link(dest.join("families/x/link.sh")).unwrap(), PathBuf::from("setup.sh"));
        assert_eq!(std::fs::read_to_string(dest.join("COMMIT")).unwrap(), "abc1234\n");
        // A second start uses the copy and copies nothing; a changed file in the copy stays.
        std::fs::write(dest.join("pipeline/experiments.toml"), "changed").unwrap();
        assert_eq!(unpack_snapshot(&snap, &root).unwrap(), (dest.clone(), false));
        assert_eq!(std::fs::read_to_string(dest.join("pipeline/experiments.toml")).unwrap(), "changed");
        // No temporary directory is left behind.
        let left: Vec<_> = std::fs::read_dir(root.join(HOME_DIR)).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left.len(), 1, "{left:?}");
        // Another commit gets a copy of its own.
        std::fs::write(snap.join("COMMIT"), "def5678\n").unwrap();
        let (other, made) = unpack_snapshot(&snap, &root).unwrap();
        assert!(made && other != dest);
    }

    #[test]
    fn without_a_snapshot_or_a_workspace_the_error_says_what_to_do() {
        let t = tempfile::tempdir().unwrap();
        let bare = t.path().join("bare/bin/synaptext");
        std::fs::create_dir_all(bare.parent().unwrap()).unwrap();
        std::fs::write(&bare, "").unwrap();
        let ws = ws_at(&t.path().join("ws"));
        let search = HomeSearch { flag: None, env: None, cwd: t.path(), exe: Some(bare.as_path()), ws: &ws };
        let e = find_home(&search).unwrap_err().to_string();
        assert!(e.contains("pass --repo or set SYNAPTEXT_REPO"), "{e}");
        let exe = installed(&t.path().join("venv"), "abc1234");
        let none = Workspace { root: None, data: None, runs: None, missing: Some("source the site env".into()) };
        let search = HomeSearch { flag: None, env: None, cwd: t.path(), exe: Some(exe.as_path()), ws: &none };
        let e = find_home(&search).unwrap_err().to_string();
        assert!(e.contains("source the site env"), "{e}");
        // A COMMIT that is not one id is refused before anything is copied.
        std::fs::write(t.path().join("venv").join(SNAPSHOT_DIR).join("COMMIT"), "../x\n").unwrap();
        let search = HomeSearch { flag: None, env: None, cwd: t.path(), exe: Some(exe.as_path()), ws: &ws };
        assert!(find_home(&search).is_err());
        assert!(!t.path().join("ws").join(HOME_DIR).exists());
    }
}
