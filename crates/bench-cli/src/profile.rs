//! Which resource rules apply. The built-in `local` profile (`pipeline/profiles/local.toml`) is the default; a site
//! opts in to its own rules with `SYNAPTEXT_PROFILE=<name|path>`.
//!
//! A site profile holds the limits of a machine shared with other people: a CPU budget for all bench jobs, a disk floor,
//! the reservations file its users share. Those limits mean nothing on someone else's machine, where they would only
//! block (a 150 GiB floor on a laptop, notes appended to a file that does not exist). Setting `SYNAPTEXT_ROOT` says where
//! the workspace is, not whose rules apply, so it does not select a profile. The value of `SYNAPTEXT_PROFILE`:
//!
//! * unset or empty, or `local`: `pipeline/profiles/local.toml`;
//! * a name (`[a-z0-9][a-z0-9_-]*`): `pipeline/profiles/<name>.toml`;
//! * `site`: `pipeline/bench.toml`, an example for a server shared with other people;
//! * a path (it contains `/` or ends in `.toml`): that file. A relative path is taken from the directory `synaptext` was
//!   started in and passed on to child processes as an absolute path.
//!
//! `BENCH_PROFILE`, its older name, is read when `SYNAPTEXT_PROFILE` is unset (env.rs), and child processes get the
//! profile under both names until the older one is removed. Every profile has the same keys and the same gates (module,
//! env, CPU budget, disk floor, data manifests, GPU idle/not-full rules); only the numbers differ. A relative
//! `gpu.reservations` path is taken relative to the workspace root, so the local notes stay in the workspace.

use anyhow::{bail, Result};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Profile {
    /// pipeline/profiles/local.toml: one person's machine. The default.
    Local,
    /// pipeline/profiles/<name>.toml.
    Named(String),
    /// pipeline/bench.toml: the example for a shared server.
    Site,
    /// A file named by its absolute path.
    File(PathBuf),
}

impl Profile {
    /// `value` is SYNAPTEXT_PROFILE (its older name BENCH_PROFILE is adopted at start, env.rs); `cwd` resolves a
    /// relative path.
    pub fn select(value: Option<&str>, cwd: &Path) -> Result<Self> {
        let var = "SYNAPTEXT_PROFILE";
        let Some(spec) = value.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string) else {
            return Ok(Profile::Local);
        };
        match spec.as_str() {
            "local" => Ok(Profile::Local),
            "site" => Ok(Profile::Site),
            s if is_path(s) => {
                let p = Path::new(s);
                Ok(Profile::File(if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) }))
            }
            s if is_name(s) => Ok(Profile::Named(s.to_string())),
            s => bail!(
                "{var}={s:?}: give `local`, a profile name (pipeline/profiles/<name>.toml) or a path to a .toml file"
            ),
        }
    }
    /// The value a child process gets, which selects the same profile again.
    pub fn as_str(&self) -> Cow<'_, str> {
        match self {
            Profile::Local => "local".into(),
            Profile::Site => "site".into(),
            Profile::Named(n) => n.as_str().into(),
            Profile::File(p) => p.to_string_lossy(),
        }
    }
    /// The file holding this profile's resource rules.
    pub fn bench_toml(&self, repo: &Path) -> PathBuf {
        match self {
            Profile::Local => local_toml(repo),
            Profile::Named(n) => repo.join("pipeline").join("profiles").join(format!("{n}.toml")),
            Profile::Site => repo.join("pipeline").join("bench.toml"),
            Profile::File(p) => p.clone(),
        }
    }
    /// The profile and its file, the file relative to the checkout when it is inside it.
    pub fn describe(&self, repo: &Path) -> String {
        match self {
            Profile::File(p) => p.display().to_string(),
            _ => {
                let f = self.bench_toml(repo);
                format!("{} ({})", self.as_str(), f.strip_prefix(repo).unwrap_or(&f).display())
            }
        }
    }
    /// Refuses a profile whose file is missing, naming the variable to change.
    pub fn check(&self, repo: &Path) -> Result<()> {
        let f = self.bench_toml(repo);
        if !f.is_file() {
            bail!(
                "resource profile {:?}: no file {}; set SYNAPTEXT_PROFILE to an existing profile",
                self.as_str(),
                f.display()
            );
        }
        Ok(())
    }
}

/// Whether a value of SYNAPTEXT_PROFILE names a file, not a profile.
pub fn is_path(s: &str) -> bool {
    s.contains('/') || s.ends_with(".toml")
}

fn is_name(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|f| f.is_ascii_lowercase() || f.is_ascii_digit())
        && c.all(|x| x.is_ascii_lowercase() || x.is_ascii_digit() || x == '_' || x == '-')
}

pub fn local_toml(repo: &Path) -> PathBuf {
    repo.join("pipeline").join("profiles").join("local.toml")
}

/// A relative reservations path is relative to the workspace root (the local profile keeps its notes there).
pub fn resolve_reservations(p: &Path, root: Option<&Path>) -> PathBuf {
    match root {
        Some(r) if p.is_relative() => r.join(p),
        _ => p.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sel(value: Option<&str>) -> Result<Profile> {
        Profile::select(value, Path::new("/cwd"))
    }

    #[test]
    fn no_profile_variable_means_local_whatever_the_workspace() {
        // SYNAPTEXT_ROOT is not an argument: setting it cannot change the profile.
        assert_eq!(sel(None).unwrap(), Profile::Local);
        assert_eq!(sel(Some("")).unwrap(), Profile::Local);
        assert_eq!(sel(Some("  ")).unwrap(), Profile::Local);
        assert_eq!(sel(Some("local")).unwrap(), Profile::Local);
    }

    #[test]
    fn a_site_opts_in_by_name_or_path() {
        assert_eq!(sel(Some("site")).unwrap(), Profile::Site);
        assert_eq!(sel(Some("gpu-box_2")).unwrap(), Profile::Named("gpu-box_2".into()));
        assert_eq!(sel(Some("/etc/synaptext/rules.toml")).unwrap(), Profile::File("/etc/synaptext/rules.toml".into()));
        assert_eq!(sel(Some("sites/a.toml")).unwrap(), Profile::File("/cwd/sites/a.toml".into()));
        assert_eq!(sel(Some("a.toml")).unwrap(), Profile::File("/cwd/a.toml".into()));
        for bad in ["Site", "my site", "-x", "x!"] {
            let e = sel(Some(bad)).unwrap_err().to_string();
            assert!(e.starts_with("SYNAPTEXT_PROFILE="), "{e}");
        }
    }

    #[test]
    fn each_profile_names_its_file_and_selects_itself_again() {
        let repo = Path::new("/r");
        let cases = [
            (Profile::Local, "/r/pipeline/profiles/local.toml"),
            (Profile::Named("x".into()), "/r/pipeline/profiles/x.toml"),
            (Profile::Site, "/r/pipeline/bench.toml"),
            (Profile::File("/o/p.toml".into()), "/o/p.toml"),
        ];
        for (p, file) in cases {
            assert_eq!(p.bench_toml(repo), PathBuf::from(file));
            assert_eq!(sel(Some(&p.as_str())).unwrap(), p, "the child env selects the same profile");
        }
        assert_eq!(Profile::Local.describe(repo), "local (pipeline/profiles/local.toml)");
        assert_eq!(Profile::File("/o/p.toml".into()).describe(repo), "/o/p.toml");
    }

    #[test]
    fn a_missing_profile_file_is_refused() {
        let t = tempfile::tempdir().unwrap();
        let e = Profile::Named("nope".into()).check(t.path()).unwrap_err().to_string();
        assert!(e.contains("pipeline/profiles/nope.toml") && e.contains("SYNAPTEXT_PROFILE"), "{e}");
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        Profile::Local.check(&repo).unwrap();
    }

    #[test]
    fn relative_reservations_go_under_the_workspace() {
        let root = Path::new("/w");
        assert_eq!(
            resolve_reservations(Path::new("GPU_RESERVATIONS.md"), Some(root)),
            PathBuf::from("/w/GPU_RESERVATIONS.md")
        );
        assert_eq!(
            resolve_reservations(Path::new("/srv/GPU_RESERVATIONS.md"), Some(root)),
            PathBuf::from("/srv/GPU_RESERVATIONS.md")
        );
        assert_eq!(resolve_reservations(Path::new("x.md"), None), PathBuf::from("x.md"));
    }

    fn parse(p: &Path) -> crate::config::BenchConfig {
        toml::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    #[test]
    fn the_local_profile_in_the_repository_parses_with_the_site_schema() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let b = parse(&local_toml(&repo));
        assert!(b.gpu.reservations.as_ref().unwrap().is_relative(), "local notes stay in the workspace");
        assert!(b.cpu.budget_cores >= 30, "E1.1 (30 cores) must fit the local budget");
        assert!(b.gpu.share.is_some(), "the not-full rules stay on");
    }

    #[test]
    fn the_cloud_node_profile_parses_and_names_no_person() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let b = parse(&repo.join("scripts/azure/bench.azure.toml"));
        assert_eq!(b.gpu.note_tag, "synaptext");
        assert_eq!(parse(&local_toml(&repo)).gpu.note_tag, "synaptext");
    }

    #[test]
    fn the_site_profile_is_an_example_that_names_no_reservations_file() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let b = parse(&repo.join("pipeline/bench.toml"));
        assert_eq!(b.gpu.reservations, None, "a lab sets its own file");
        assert_eq!(b.gpu.note_tag, "synaptext");
        assert!(b.gpu.share.is_some());
    }
}
