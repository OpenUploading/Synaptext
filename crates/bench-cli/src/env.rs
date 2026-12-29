//! Environment variable names. The CLI's variables are `SYNAPTEXT_*` (the Synaptext rename, 2026-12-11). Each
//! has one older name, `BENCH_*`, which keeps working until a later change removes it.
//!
//! * The variables the CLI reads ([`READ`]) are taken under the older name when the new one is unset or empty. At
//!   start, [`adopt_old_names`] copies each such value to the new name and says so in one line on stderr, so every
//!   read in the code uses the `SYNAPTEXT_*` name. It also copies each new name to the older one, so a process the CLI
//!   starts (a run script, a family `setup.sh` or Python code of an older branch) sees the same value under both.
//! * A variable that holds a path ([`PATHS`]) is made absolute at start ([`adopt_absolute_paths`]): the CLI and every
//!   process it starts, most of them in the checkout, then name the same place.
//! * The variables the CLI sets for the processes it starts ([`SET_FOR_CHILDREN`] and the workspace roots) are set
//!   under both names; [`all`] builds them.
//!
//! The mapping is documented once, in crates/bench-cli/README.md ("Names").

use std::path::Path;

/// The prefix of the CLI's variables.
pub const PREFIX: &str = "SYNAPTEXT_";
/// The older prefix: an unset `SYNAPTEXT_<NAME>` is read from `BENCH_<NAME>` when that is set.
pub const OLD_PREFIX: &str = "BENCH_";

/// The variables the CLI reads from its own environment.
pub const READ: [&str; 6] = [
    "SYNAPTEXT_ROOT",
    "SYNAPTEXT_DATA",
    "SYNAPTEXT_RUNS",
    "SYNAPTEXT_PROFILE",
    "SYNAPTEXT_GPU_APPROVED",
    "SYNAPTEXT_PYTHON",
];

/// The variables the CLI reads that hold a path. SYNAPTEXT_PROFILE may hold a name: it is one of them only when its value
/// is a path (`profile::is_path`).
pub const PATHS: [&str; 5] =
    ["SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS", "SYNAPTEXT_REPO", "SYNAPTEXT_PYTHON"];

/// The variables the CLI sets only for the processes it starts.
pub const SET_FOR_CHILDREN: [&str; 8] = [
    "SYNAPTEXT_BIN",
    "SYNAPTEXT_JOBS",
    "SYNAPTEXT_MIN_FREE_GB",
    "SYNAPTEXT_REASON_FILE",
    "SYNAPTEXT_YES",
    "SYNAPTEXT_JOB_ID",
    "SYNAPTEXT_GPU_GRANTED",
    "SYNAPTEXT_GPU_MEM_MIB",
];

/// A `SYNAPTEXT_<NAME>` variable under its two names, newest first: `[SYNAPTEXT_X, BENCH_X]`.
pub fn names(name: &str) -> [String; 2] {
    let rest = name.strip_prefix(PREFIX).unwrap_or_else(|| panic!("{name} is not a {PREFIX}* variable"));
    [name.to_string(), format!("{OLD_PREFIX}{rest}")]
}

/// A variable for a child process under both names: `[(SYNAPTEXT_X, v), (BENCH_X, v)]`.
pub fn all(name: &str, value: impl Into<String>) -> [(String, String); 2] {
    let v = value.into();
    names(name).map(|n| (n, v.clone()))
}

/// What [`adopt_old_names`] changes, computed from `get` (a variable's value; empty counts as unset): the variables
/// to set, and the note for stderr when an older name was used.
pub fn plan(get: &dyn Fn(&str) -> Option<String>) -> (Vec<(String, String)>, Option<String>) {
    let get = |k: &str| get(k).filter(|v| !v.is_empty());
    let mut set = Vec::new();
    let mut used = Vec::new();
    for new in READ {
        let [_, old] = names(new);
        let value = match get(new) {
            Some(v) => v,
            None => match get(&old) {
                Some(v) => {
                    used.push(format!("{old} as {new}"));
                    set.push((new.to_string(), v.clone()));
                    v
                }
                None => continue,
            },
        };
        if get(&old).as_deref() != Some(value.as_str()) {
            set.push((old, value));
        }
    }
    let note = (!used.is_empty()).then(|| {
        format!(
            "note: read {}; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release",
            used.join(", ")
        )
    });
    (set, note)
}

/// Applies [`plan`] to this process's environment and prints its note. Called first thing in `main`, before any
/// thread starts.
pub fn adopt_old_names() {
    let (set, note) = plan(&|k| std::env::var(k).ok());
    for (k, v) in set {
        std::env::set_var(k, v);
    }
    if let Some(n) = note {
        eprintln!("{n}");
    }
}

/// The variables of [`PATHS`] that hold a relative path in `get`, with that path taken from the current directory, under
/// each name they are read by.
pub fn absolute_paths(get: &dyn Fn(&str) -> Option<String>) -> Vec<(String, String)> {
    let mut set = Vec::new();
    let profile =
        get("SYNAPTEXT_PROFILE").is_some_and(|v| crate::profile::is_path(v.trim())).then_some("SYNAPTEXT_PROFILE");
    for name in PATHS.into_iter().chain(profile) {
        // `Profile::select` trims its value; the other paths are taken as given.
        let value = get(name).map(|v| if name == "SYNAPTEXT_PROFILE" { v.trim().to_string() } else { v });
        let Some(v) = value.filter(|v| !v.is_empty() && Path::new(v).is_relative()) else { continue };
        let v = crate::paths::absolute(Path::new(&v)).display().to_string();
        if READ.contains(&name) {
            set.extend(all(name, v));
        } else {
            set.push((name.to_string(), v));
        }
    }
    set
}

/// Applies [`absolute_paths`] to this process's environment. Called in `main` after [`adopt_old_names`], before any
/// thread starts.
pub fn adopt_absolute_paths() {
    for (k, v) in absolute_paths(&|k| std::env::var(k).ok()) {
        std::env::set_var(k, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn run(vars: &[(&str, &str)]) -> (BTreeMap<String, String>, Option<String>) {
        let m: BTreeMap<String, String> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let (set, note) = plan(&|k| m.get(k).cloned());
        (set.into_iter().collect(), note)
    }

    #[test]
    fn the_older_name_is_read_as_the_new_one_with_one_note() {
        let (set, note) = run(&[("BENCH_ROOT", "/w"), ("BENCH_RUNS", "/w/runs"), ("SYNAPTEXT_DATA", "/d")]);
        assert_eq!(set["SYNAPTEXT_ROOT"], "/w");
        assert_eq!(set["SYNAPTEXT_RUNS"], "/w/runs");
        assert_eq!(set["BENCH_DATA"], "/d", "a child still reading the older name sees the value too");
        let note = note.expect("a note");
        assert!(!note.contains('\n'), "one line: {note}");
        assert_eq!(
            note,
            "note: read BENCH_ROOT as SYNAPTEXT_ROOT, BENCH_RUNS as SYNAPTEXT_RUNS; set the SYNAPTEXT_* names, the \
             BENCH_* names are deprecated, to be removed in a later minor release"
        );
    }

    #[test]
    fn the_new_name_wins_without_a_note() {
        let (set, note) = run(&[("SYNAPTEXT_ROOT", "/new"), ("BENCH_ROOT", "/bench")]);
        assert_eq!(note, None, "the new name wins and needs no note");
        assert!(!set.contains_key("SYNAPTEXT_ROOT"));
        assert_eq!(set["BENCH_ROOT"], "/new", "children see the value that was read");
        // Already the same under both names, or none set: nothing to do.
        assert_eq!(run(&[("SYNAPTEXT_RUNS", "/r"), ("BENCH_RUNS", "/r")]), (BTreeMap::new(), None));
        assert_eq!(run(&[]), (BTreeMap::new(), None));
    }

    #[test]
    fn an_empty_value_counts_as_unset() {
        let (set, note) = run(&[("SYNAPTEXT_PYTHON", ""), ("BENCH_PYTHON", "/py")]);
        assert_eq!(set["SYNAPTEXT_PYTHON"], "/py");
        assert!(note.unwrap().contains("BENCH_PYTHON as SYNAPTEXT_PYTHON"));
        assert_eq!(run(&[("SYNAPTEXT_ROOT", ""), ("BENCH_ROOT", "")]), (BTreeMap::new(), None));
    }

    #[test]
    fn a_relative_path_is_taken_from_the_current_directory_under_both_names() {
        let vars = [
            ("SYNAPTEXT_ROOT", "ws"),
            ("SYNAPTEXT_DATA", "/d"),
            ("SYNAPTEXT_RUNS", ""),
            ("SYNAPTEXT_REPO", "../bench"),
            ("SYNAPTEXT_PYTHON", "venv/bin/python"),
            ("SYNAPTEXT_PROFILE", "site"),
        ];
        let get = |k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        let set: BTreeMap<String, String> = absolute_paths(&get).into_iter().collect();
        let cwd = std::env::current_dir().unwrap();
        let at = |p: &str| cwd.join(p).display().to_string();
        assert_eq!(
            set.keys().map(String::as_str).collect::<Vec<_>>(),
            ["BENCH_PYTHON", "BENCH_ROOT", "SYNAPTEXT_PYTHON", "SYNAPTEXT_REPO", "SYNAPTEXT_ROOT"],
            "an absolute path, an empty value and a profile name stay as they are"
        );
        assert_eq!((&set["SYNAPTEXT_ROOT"], &set["BENCH_ROOT"]), (&at("ws"), &at("ws")));
        assert_eq!((&set["SYNAPTEXT_REPO"], &set["SYNAPTEXT_PYTHON"]), (&at("../bench"), &at("venv/bin/python")));
        // A profile given as a path is one: `synaptext mcp` starts the CLI in the checkout.
        let cases = [
            ("mine.toml", Some("mine.toml")),
            ("../p/mine", Some("../p/mine")),
            (" p/mine.toml", Some("p/mine.toml")),
            (" /p/mine.toml", None),
            ("mine", None),
        ];
        for (value, want) in cases {
            let get = |k: &str| (k == "SYNAPTEXT_PROFILE").then(|| value.to_string());
            let set: BTreeMap<String, String> = absolute_paths(&get).into_iter().collect();
            assert_eq!(set.get("SYNAPTEXT_PROFILE"), want.map(at).as_ref(), "{value}");
            assert_eq!(set.get("BENCH_PROFILE"), want.map(at).as_ref(), "{value}");
        }
    }

    #[test]
    fn every_variable_has_one_older_name_and_all_gives_both() {
        for new in READ.iter().chain(SET_FOR_CHILDREN.iter()) {
            let [n, b] = names(new);
            assert_eq!(&n, new);
            assert_eq!(b.strip_prefix("BENCH_"), new.strip_prefix(PREFIX), "{new}");
        }
        assert_eq!(
            all("SYNAPTEXT_JOB_ID", "J1"),
            [("SYNAPTEXT_JOB_ID".to_string(), "J1".to_string()), ("BENCH_JOB_ID".to_string(), "J1".to_string())]
        );
    }
}
