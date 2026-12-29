//! The stability class of every command and flag of `synaptext` (docs/stability.md): what a release keeps working
//! ([`Class::Stable`]), what may change in any release ([`Class::Experimental`]), what is for the bench's own use
//! ([`Class::Internal`]) and what is being retired ([`Class::Deprecated`]). [`mark`] shows the class in `--help`.
//!
//! The tests below fail when a command or a flag has no class here, when a class here names nothing the CLI has, when
//! AGENTS.md names a stable item it should not or misses one it should, and when docs/stability.md's tables of
//! experimental and internal items differ from these tables.

use clap::Command;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// Kept from one release to the next; changed only as docs/stability.md says. AGENTS.md names it.
    Stable,
    /// Offered and documented, but may change or go in any release. `--help` shows `[experimental]`.
    Experimental,
    /// For the bench's own scripts and processes; hidden or marked `[internal]` in `--help`.
    Internal,
    /// Being retired: still works, prints a note naming its replacement (docs/stability.md, "Deprecation").
    Deprecated,
}

impl Class {
    #[cfg(test)]
    fn as_str(self) -> &'static str {
        match self {
            Class::Stable => "stable",
            Class::Experimental => "experimental",
            Class::Internal => "internal",
            Class::Deprecated => "deprecated",
        }
    }

    /// The mark `--help` puts before the item's text; none for a stable item.
    fn tag(self) -> Option<&'static str> {
        match self {
            Class::Stable => None,
            Class::Experimental => Some("[experimental]"),
            Class::Internal => Some("[internal]"),
            Class::Deprecated => Some("[deprecated]"),
        }
    }
}

use Class::{Deprecated as D, Experimental as E, Internal as I, Stable as S};

/// Every command and subcommand, by its path (`data add`), hidden ones included.
pub const COMMANDS: &[(&str, Class)] = &[
    ("check", S),
    ("list", S),
    ("fetch", S),
    ("run", S),
    ("pipeline", S),
    ("pipeline run", I),
    ("pipeline check", S),
    ("status", S),
    ("stop", S),
    ("report", S),
    ("dashboard", S),
    ("site", E),
    ("audit", S),
    ("data", S),
    ("data add", S),
    ("data check", S),
    ("data list", S),
    ("data show", S),
    ("data example", S),
    ("plugins", S),
    ("plugins list", S),
    ("plugins check", S),
    ("mcp", S),
    ("doctor", S),
    ("setup", S),
    ("measure", S),
    ("reproduce", D),
    ("method", S),
    ("method new", S),
    ("method check", S),
    ("zoo", S),
    ("zoo list", S),
    ("zoo show", S),
    ("protocol", S),
    ("protocol list", S),
    ("protocol show", S),
    ("protocol new", S),
    ("protocol export", S),
    ("dev", S),
    ("dev new", S),
    ("dev check", S),
    ("dev setup", S),
    ("dev prereg", S),
    ("dev drift", S),
    ("train", S),
    ("test", S),
    ("tune", E),
    ("tune new", E),
    ("tune run", E),
    ("tune show", E),
    ("compare", S),
    ("submit", S),
    ("recompute", S),
    ("_supervise", I),
    ("_mcp_task", I),
    ("_span_edits", I),
    ("_span_edits apply", I),
    ("_span_edits clean", I),
    ("_span_edits from-patch", I),
];

/// Every flag, by the path of the command that defines it ("" for the global ones) and its long name. A global flag
/// is listed once, at the command that defines it (`data`'s `--python` covers `data add`, `data check`, ...).
pub const FLAGS: &[(&str, &str, Class)] = &[
    ("", "repo", S),
    ("", "json", S),
    ("check", "strict", E),
    ("fetch", "verify-only", E),
    ("fetch", "dry-run", S),
    ("fetch", "include", E),
    ("fetch", "dest", E),
    ("fetch", "jobs", E),
    ("fetch", "rehash", E),
    ("run", "gpu", S),
    ("run", "dry-run", S),
    ("run", "foreground", E),
    ("run", "procs", E),
    ("status", "all", E),
    ("stop", "grace", S),
    ("report", "out", E),
    ("dashboard", "out", E),
    ("dashboard", "check", S),
    ("site", "out", E),
    ("audit", "example", S),
    ("audit", "out", E),
    ("audit", "n-perm", E),
    ("audit", "seed", E),
    ("audit", "alpha", E),
    ("audit", "n-refit", E),
    ("audit", "distinct-warn", E),
    ("audit", "no-text", S),
    ("audit", "python", E),
    ("audit", "gpu", S),
    ("audit", "dry-run", E),
    ("audit", "export", S),
    ("audit", "record", S),
    ("audit", "json", S),
    ("data", "python", E),
    ("data add", "modality", S),
    ("data add", "task", S),
    ("data add", "name", S),
    ("data add", "layout", E),
    ("data add", "licence", S),
    ("data add", "access", S),
    ("data add", "consent-note", S),
    ("data add", "title", E),
    ("data add", "source", E),
    ("data add", "citation", E),
    ("data add", "label-column", E),
    ("data add", "item-column", E),
    ("data add", "item-value", E),
    ("data add", "group", E),
    ("data add", "preprocessing", E),
    ("data add", "replace", E),
    ("data add", "dry-run", S),
    ("data check", "deep", S),
    ("plugins", "python", E),
    ("plugins list", "kind", S),
    ("mcp", "allow-launch", S),
    ("mcp", "timeout-s", E),
    ("setup", "extra", S),
    ("measure", "gpu", S),
    ("measure", "yes", S),
    ("reproduce", "gpu", D),
    ("reproduce", "yes", D),
    ("method new", "family", S),
    ("method new", "from", S),
    ("method new", "experiment", E),
    ("method new", "title", E),
    ("method new", "display-name", E),
    ("method new", "paper", E),
    ("method new", "dataset", E),
    ("method new", "env", E),
    ("method new", "upstream", E),
    ("method new", "target", S),
    ("method new", "n", E),
    ("method new", "source", E),
    ("method new", "held-out-unit", E),
    ("method new", "dry-run", S),
    ("protocol new", "data", S),
    ("protocol new", "held-out", S),
    ("protocol new", "splitter", S),
    ("protocol new", "test", S),
    ("protocol new", "val", S),
    ("protocol new", "fractions", S),
    ("protocol new", "seed", E),
    ("protocol new", "template", S),
    ("protocol new", "name", E),
    ("protocol new", "version", E),
    ("protocol new", "dry-run", E),
    ("protocol new", "python", E),
    ("protocol export", "dataset", S),
    ("protocol export", "name", S),
    ("protocol export", "dry-run", S),
    ("dev new", "from", S),
    ("dev new", "fork", S),
    ("dev new", "protocol", S),
    ("dev check", "static", E),
    ("dev check", "anchor", S),
    ("dev prereg", "hypothesis", S),
    ("dev prereg", "direction", S),
    ("train", "anchor", S),
    ("train", "gpu", S),
    ("train", "resume", E),
    ("train", "run-id", S),
    ("train", "dry-run", E),
    ("test", "run", S),
    ("test", "anchor", S),
    ("test", "split", E),
    ("test", "gpu", S),
    ("tune new", "name", E),
    ("tune run", "gpu", E),
    ("tune run", "dry-run", E),
    ("tune run", "allow-failed", E),
    ("compare", "split", S),
    ("compare", "against", E),
    ("compare", "exploratory", E),
    ("submit", "licence", S),
    ("submit", "title", E),
    ("submit", "slug", E),
    ("submit", "submitter", E),
    ("submit", "notes", E),
    ("submit", "fork-url", E),
    ("submit", "include-diff", E),
    ("submit", "family", E),
    ("submit", "out", S),
    ("recompute", "mark", S),
    ("_span_edits apply", "to", I),
    ("_span_edits apply", "check", I),
    ("_span_edits clean", "upstream", I),
    ("_span_edits from-patch", "upstream", I),
    ("_span_edits from-patch", "add-dir", I),
    ("_span_edits from-patch", "before", I),
];

pub fn command_class(path: &str) -> Option<Class> {
    COMMANDS.iter().find(|(p, _)| *p == path).map(|(_, c)| *c)
}

pub fn flag_class(path: &str, long: &str) -> Option<Class> {
    FLAGS.iter().find(|(p, l, _)| *p == path && *l == long).map(|(_, _, c)| *c)
}

fn join(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path} {name}")
    }
}

fn tagged(tag: &str, text: Option<String>) -> String {
    match text {
        Some(t) if !t.is_empty() => format!("{tag} {t}"),
        _ => tag.to_string(),
    }
}

/// Puts each item's mark before its text in `--help`: `[experimental]`, `[internal]` or `[deprecated]`. A stable
/// item, and an item with no class (which the tests below refuse), is left as it is.
pub fn mark(cmd: Command) -> Command {
    mark_at(cmd, "")
}

fn mark_at(mut cmd: Command, path: &str) -> Command {
    let longs: Vec<(String, String)> = cmd
        .get_arguments()
        .filter_map(|a| a.get_long().map(|l| (a.get_id().as_str().to_string(), l.to_string())))
        .collect();
    for (id, long) in longs {
        if let Some(tag) = flag_class(path, &long).and_then(Class::tag) {
            cmd = cmd.mut_arg(id, |a| {
                let help = tagged(tag, a.get_help().map(|s| s.to_string()));
                let long_help = a.get_long_help().map(|s| tagged(tag, Some(s.to_string())));
                let a = a.help(help);
                match long_help {
                    Some(l) => a.long_help(l),
                    None => a,
                }
            });
        }
    }
    let names: Vec<String> = cmd.get_subcommands().map(|s| s.get_name().to_string()).collect();
    for name in names {
        let sub = join(path, &name);
        cmd = cmd.mut_subcommand(&name, |s| {
            let s = match command_class(&sub).and_then(Class::tag) {
                Some(tag) => {
                    let about = tagged(tag, s.get_about().map(|x| x.to_string()));
                    let long_about = s.get_long_about().map(|x| tagged(tag, Some(x.to_string())));
                    let s = s.about(about);
                    match long_about {
                        Some(l) => s.long_about(l),
                        None => s,
                    }
                }
                None => s,
            };
            mark_at(s, &sub)
        });
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::collections::{BTreeMap, BTreeSet};

    /// Every command path and every (command path, long flag) of the CLI as declared, hidden ones included. Globals
    /// appear only where they are declared: the command is walked before clap propagates them.
    fn surface() -> (BTreeSet<String>, BTreeSet<(String, String)>) {
        fn walk(c: &Command, path: &str, cmds: &mut BTreeSet<String>, flags: &mut BTreeSet<(String, String)>) {
            for a in c.get_arguments() {
                // clap adds its own --help and --version only when the command is built, so a flag named here is ours.
                if let Some(l) = a.get_long().filter(|l| *l != "help") {
                    flags.insert((path.to_string(), l.to_string()));
                }
            }
            for s in c.get_subcommands().filter(|s| s.get_name() != "help") {
                let p = join(path, s.get_name());
                cmds.insert(p.clone());
                walk(s, &p, cmds, flags);
            }
        }
        let (mut cmds, mut flags) = (BTreeSet::new(), BTreeSet::new());
        walk(&crate::Cli::command(), "", &mut cmds, &mut flags);
        (cmds, flags)
    }

    #[test]
    fn every_command_and_flag_has_one_stability_class() {
        let (cmds, flags) = surface();
        assert!(cmds.len() >= 50 && flags.len() >= 100, "{} commands, {} flags", cmds.len(), flags.len());
        let classed: BTreeSet<String> = COMMANDS.iter().map(|(p, _)| p.to_string()).collect();
        assert_eq!(classed.len(), COMMANDS.len(), "a command is listed twice in stability::COMMANDS");
        let no_class: Vec<&String> = cmds.difference(&classed).collect();
        assert!(
            no_class.is_empty(),
            "commands with no stability class (add them to stability::COMMANDS): {no_class:?}"
        );
        let gone: Vec<&String> = classed.difference(&cmds).collect();
        assert!(gone.is_empty(), "stability::COMMANDS lists commands the CLI does not have: {gone:?}");

        let classed: BTreeSet<(String, String)> =
            FLAGS.iter().map(|(p, l, _)| (p.to_string(), l.to_string())).collect();
        assert_eq!(classed.len(), FLAGS.len(), "a flag is listed twice in stability::FLAGS");
        let no_class: Vec<_> = flags.difference(&classed).collect();
        assert!(no_class.is_empty(), "flags with no stability class (add them to stability::FLAGS): {no_class:?}");
        let gone: Vec<_> = classed.difference(&flags).collect();
        assert!(gone.is_empty(), "stability::FLAGS lists flags the CLI does not have: {gone:?}");
    }

    /// A hidden command is internal or deprecated; a shown one is not deprecated. A stable item sits under stable
    /// commands only: nothing is promised under a command that may change.
    #[test]
    fn classes_agree_with_the_tree() {
        let mut hidden = BTreeMap::new();
        fn walk(c: &Command, path: &str, out: &mut BTreeMap<String, bool>) {
            for s in c.get_subcommands() {
                let p = join(path, s.get_name());
                out.insert(p.clone(), s.is_hide_set());
                walk(s, &p, out);
            }
        }
        walk(&crate::Cli::command(), "", &mut hidden);
        for (path, class) in COMMANDS {
            match (hidden[*path], class) {
                (true, Class::Internal | Class::Deprecated) | (false, Class::Stable | Class::Experimental) => {}
                (false, Class::Internal) if *path == "pipeline run" => {}
                (h, c) => panic!("`{path}`: hidden {h}, class {c:?}"),
            }
        }
        let parents = |path: &str| {
            let words: Vec<&str> = path.split(' ').collect();
            (1..words.len()).map(move |n| words[..n].join(" ")).collect::<Vec<_>>()
        };
        for (path, class) in COMMANDS.iter().filter(|(_, c)| *c == Class::Stable) {
            for p in parents(path) {
                assert_eq!(command_class(&p), Some(Class::Stable), "stable `{path}` under `{p}` ({class:?})");
            }
        }
        for (path, long, _) in FLAGS.iter().filter(|(p, _, c)| *c == Class::Stable && !p.is_empty()) {
            assert_eq!(command_class(path), Some(Class::Stable), "stable --{long} of `{path}`");
            for p in parents(path) {
                assert_eq!(command_class(&p), Some(Class::Stable), "stable --{long} of `{path}` under `{p}`");
            }
        }
    }

    /// `--help` shows each class but stable: the about line of a command, the help line of a flag.
    #[test]
    fn help_marks_every_item_that_is_not_stable() {
        fn find<'a>(c: &'a Command, path: &str) -> &'a Command {
            path.split(' ').filter(|w| !w.is_empty()).fold(c, |c, w| c.find_subcommand(w).unwrap())
        }
        let marked = mark(crate::Cli::command());
        for (path, class) in COMMANDS {
            let about = find(&marked, path).get_about().map(|s| s.to_string()).unwrap_or_default();
            match class.tag() {
                Some(tag) => assert!(about.starts_with(tag), "`{path}`: {about:?}"),
                None => assert!(!about.starts_with('['), "`{path}`: {about:?}"),
            }
        }
        for (path, long, class) in FLAGS {
            let c = find(&marked, path);
            let a = c.get_arguments().find(|a| a.get_long() == Some(*long)).unwrap();
            let help = a.get_help().map(|s| s.to_string()).unwrap_or_default();
            match class.tag() {
                Some(tag) => assert!(help.starts_with(tag), "`{path} --{long}`: {help:?}"),
                None => assert!(!help.starts_with('['), "`{path} --{long}`: {help:?}"),
            }
        }
        // The rendered help shows it too, and marking keeps the program valid for clap.
        let mut marked = marked;
        marked.build();
        let tune = marked.find_subcommand_mut("tune").unwrap().render_help().to_string();
        assert!(tune.contains("[experimental]"), "{tune}");
    }

    fn read(rel: &str) -> String {
        std::fs::read_to_string(format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"))).unwrap()
    }

    /// The places AGENTS.md names commands, each as (command paths, the text its flags are read from, the text a class
    /// word is read from): a row of its Commands table (the commands of its first cell; the whole row), a line of a code
    /// block that starts with `synaptext` (the line), and any other backticked `synaptext ...` (the span; its line).
    fn agents_units(doc: &str) -> Vec<(Vec<String>, String, String)> {
        let tick = regex::Regex::new(r"`synaptext ([^`]+)`").unwrap();
        let path_of = |cmd: &str| {
            let words: Vec<&str> = cmd.split_whitespace().collect();
            (1..=words.len().min(2))
                .rev()
                .map(|n| words[..n].join(" "))
                .find(|p| command_class(p).is_some())
                .unwrap_or_default()
        };
        let mut units = Vec::new();
        let mut in_block = false;
        for l in doc.lines() {
            if l.starts_with("```") {
                in_block = !in_block;
                continue;
            }
            if in_block {
                if let Some(rest) = l.strip_prefix("synaptext ") {
                    units.push((vec![path_of(rest)], l.to_string(), l.to_string()));
                }
                continue;
            }
            let mut rest = l;
            if l.starts_with("| `synaptext ") {
                let first = l.trim_start_matches('|').split(" | ").next().unwrap();
                let paths = tick.captures_iter(first).map(|c| path_of(&c[1])).collect();
                units.push((paths, l.to_string(), l.to_string()));
                rest = &l[1 + first.len()..];
            }
            for c in tick.captures_iter(rest) {
                units.push((vec![path_of(&c[1])], c[0].to_string(), l.to_string()));
            }
        }
        units
    }

    fn names_flag(text: &str, long: &str) -> bool {
        regex::Regex::new(&format!(r"--{}(?:[^a-z0-9-]|$)", regex::escape(long))).unwrap().is_match(text)
    }

    /// AGENTS.md is where the stable surface is written down (docs/stability.md): it names every stable command and
    /// flag, says "experimental" wherever it names an experimental one, names a deprecated one only as an old name,
    /// and names no internal one. A command group counts as named when one of its subcommands is.
    #[test]
    fn agents_md_names_the_stable_surface_and_only_it() {
        let doc = read("AGENTS.md");
        let units = agents_units(&doc);
        let under = |p: &str, path: &str| p == path || p.starts_with(&format!("{path} "));
        for (path, class) in COMMANDS {
            let contexts: Vec<&String> =
                units.iter().filter(|(ps, _, _)| ps.iter().any(|p| under(p, path))).map(|(_, _, c)| c).collect();
            match class {
                Class::Stable => assert!(!contexts.is_empty(), "AGENTS.md does not name stable `synaptext {path}`"),
                Class::Experimental => {
                    assert!(!contexts.is_empty(), "AGENTS.md does not name experimental `synaptext {path}`");
                    for c in contexts {
                        assert!(c.to_lowercase().contains("experimental"), "AGENTS.md: `{path}` not marked: {c}");
                    }
                }
                Class::Deprecated => {
                    for c in contexts {
                        assert!(c.contains("old name"), "AGENTS.md: deprecated `{path}` not named as an old name: {c}");
                    }
                }
                Class::Internal => assert!(contexts.is_empty(), "AGENTS.md documents internal `synaptext {path}`"),
            }
        }
        for (path, long, class) in FLAGS {
            let naming: Vec<&String> = if path.is_empty() {
                Some(&doc).filter(|d| names_flag(d, long)).into_iter().collect()
            } else {
                units
                    .iter()
                    .filter(|(ps, text, _)| ps.iter().any(|p| p == path) && names_flag(text, long))
                    .map(|(_, _, c)| c)
                    .collect()
            };
            match class {
                Class::Stable => assert!(!naming.is_empty(), "AGENTS.md does not name stable `{path} --{long}`"),
                Class::Experimental => {
                    for c in naming {
                        assert!(c.to_lowercase().contains("experimental"), "AGENTS.md names `{path} --{long}`: {c}");
                    }
                }
                Class::Internal | Class::Deprecated => {
                    assert!(naming.is_empty(), "AGENTS.md names {class:?} `{path} --{long}`")
                }
            }
        }
    }

    /// docs/stability.md lists every item that is not stable, in its table "Commands and flags that are not stable":
    /// one row per command, `| \`synaptext <path>\` | <class of the command> | <flags by class> |`.
    #[test]
    fn stability_md_lists_every_item_that_is_not_stable() {
        let doc = read("docs/stability.md");
        let section = doc
            .split("## Commands and flags that are not stable")
            .nth(1)
            .expect("docs/stability.md has a section \"Commands and flags that are not stable\"");
        let row = regex::Regex::new(r"^\| `synaptext ([^`]+)` \| (\w+) \| (.*) \|$").unwrap();
        let flag = regex::Regex::new(r"(\w+): ((?:`--[a-z0-9-]+`(?:, )?)+)").unwrap();
        let long = regex::Regex::new(r"`--([a-z0-9-]+)`").unwrap();
        let mut said_cmds = BTreeMap::new();
        let mut said_flags = BTreeSet::new();
        for l in section.lines().take_while(|l| !l.starts_with("## ")) {
            let Some(c) = row.captures(l) else { continue };
            let path = c[1].to_string();
            said_cmds.insert(path.clone(), c[2].to_string());
            for f in flag.captures_iter(&c[3]) {
                for g in long.captures_iter(&f[2]) {
                    said_flags.insert((path.clone(), g[1].to_string(), f[1].to_string()));
                }
            }
        }
        let mut want_cmds = BTreeMap::new();
        let mut want_flags = BTreeSet::new();
        for (path, class) in COMMANDS {
            if *class != Class::Stable || FLAGS.iter().any(|(p, _, c)| p == path && *c != Class::Stable) {
                want_cmds.insert(path.to_string(), class.as_str().to_string());
            }
        }
        for (path, long, class) in FLAGS.iter().filter(|(_, _, c)| *c != Class::Stable) {
            want_flags.insert((path.to_string(), long.to_string(), class.as_str().to_string()));
        }
        assert_eq!(said_cmds, want_cmds, "docs/stability.md's commands and their classes");
        assert_eq!(said_flags, want_flags, "docs/stability.md's flags and their classes");
    }
}
