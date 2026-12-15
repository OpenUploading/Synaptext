//! Versioned files and method-card versions, fixed once merged (docs/stability.md, "Versioned files never change").
//!
//! `pipeline/frozen.toml` holds the sha256 of every `@N` file under `pipeline/protocols/` (protocols, split
//! manifests, templates) and, for each measured method card, a fingerprint per `version` of what its anchors measure.
//! Its keys are relative to `pipeline/` (`"protocols/<id>.toml"`), as a protocol's `split.manifest` is, so its lines
//! never change when the checkout moves things around `pipeline/`. `synaptext check` fails when:
//!
//! * a frozen file changed or is gone (a change is a new file `@N+1`);
//! * an `@N` file under `pipeline/protocols/` is not frozen (the PR that adds it adds its line, which the error
//!   gives);
//! * a measured card changed what its anchors measure without a new `version`, or its version is not frozen, or is
//!   below one that is.
//!
//! A checkout without `pipeline/frozen.toml` freezes nothing (a synthetic checkout in a test, or a fork that starts
//! afresh); the repository's own test checks that this checkout has one and that it passes.

use crate::protocol::{sha256_hex, BASE};
use crate::zoo::{self, Card, CardStatus};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub const FILE: &str = "pipeline/frozen.toml";
/// Where versioned files live, relative to `pipeline/` ([`BASE`]). Metric, control and scorer ids (`<name>@N`) are
/// code, not files: their definitions are kept by review and their own tests, not by this check.
pub const ROOT: &str = "protocols";
/// The card fields that decide what an anchor measures (the anchor key hashes the same things, plus the protocol).
pub const CARD_FIELDS: [&str; 4] = ["upstream", "knobs", "controls", "seeds"];

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frozen {
    /// path relative to `pipeline/` -> sha256 of the file's bytes.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// card id -> version -> fingerprint (`fingerprint`).
    #[serde(default)]
    pub cards: BTreeMap<String, BTreeMap<String, String>>,
}

impl Frozen {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

/// True for a file name `<name>@<N>.<toml|json>`, N a positive integer.
pub fn is_versioned_name(name: &str) -> bool {
    let Some((stem, ext)) = name.rsplit_once('.') else { return false };
    matches!(ext, "toml" | "json")
        && stem.rsplit_once('@').is_some_and(|(n, v)| !n.is_empty() && v.parse::<u32>().is_ok_and(|v| v > 0))
}

/// Every versioned file under `pipeline/protocols/`, relative to `pipeline/` with `/` (frozen.toml's key), sorted.
pub fn versioned_files(repo: &Path) -> Vec<String> {
    fn walk(dir: &Path, repo: &Path, out: &mut Vec<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, repo, out);
            } else if p.file_name().and_then(|n| n.to_str()).is_some_and(is_versioned_name) {
                let rel = p.strip_prefix(repo).unwrap_or(&p);
                out.push(rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"));
            }
        }
    }
    let mut out = Vec::new();
    let base = repo.join(BASE);
    walk(&base.join(ROOT), &base, &mut out);
    out.sort();
    out
}

fn file_sha(path: &Path) -> Option<String> {
    std::fs::read(path).ok().map(|b| sha256_hex(&b))
}

/// What a card's anchors measure, as one sha256: its `upstream`, `knobs`, `controls` and `seeds` tables as written
/// (canonical JSON, keys sorted) and the sha256 of its env lock file. Comments, titles, the protocols it allows and
/// its resources do not count.
pub fn fingerprint(repo: &Path, card_path: &Path) -> Result<String> {
    let text = std::fs::read_to_string(card_path).with_context(|| format!("reading {}", card_path.display()))?;
    let table: toml::Table = toml::from_str(&text).with_context(|| format!("parsing {}", card_path.display()))?;
    let mut doc = serde_json::Map::new();
    for k in CARD_FIELDS {
        let v = table.get(k).map(|v| serde_json::to_value(v).unwrap_or(Value::Null)).unwrap_or(Value::Null);
        doc.insert(k.into(), v);
    }
    let lock = table.get("env").and_then(|e| e.get("lock")).and_then(|l| l.as_str()).unwrap_or_default();
    doc.insert("env_lock_sha256".into(), json!(file_sha(&repo.join(lock)).unwrap_or_else(|| "missing".into())));
    Ok(sha256_hex(serde_json::to_string(&Value::Object(doc))?.as_bytes()))
}

/// Adds `"<rel>" = "<sha256>"` lines for `files` (relative to `pipeline/`) to the [files] table of the checkout's
/// frozen.toml, keeping its comments and order; a path already there is left as it is. Does nothing in a checkout
/// without frozen.toml. Returns the paths added. `synaptext protocol export` calls it for the files it writes.
pub fn add_files(repo: &Path, files: &[&str]) -> Result<Vec<String>> {
    let path = repo.join(FILE);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let known = toml::from_str::<Frozen>(&text).with_context(|| format!("parsing {}", path.display()))?.files;
    let mut lines = String::new();
    let mut added = Vec::new();
    for rel in files.iter().filter(|r| !known.contains_key(**r)) {
        let sha = file_sha(&repo.join(BASE).join(rel)).with_context(|| format!("reading {BASE}/{rel}"))?;
        lines.push_str(&format!("\"{rel}\" = \"{sha}\"\n"));
        added.push(rel.to_string());
    }
    if added.is_empty() {
        return Ok(added);
    }
    // the end of the [files] table: before the next table header, or the end of the file
    let mut out = String::new();
    let mut in_files = false;
    let mut done = false;
    for l in text.lines() {
        let header = l.trim_start().starts_with('[');
        if in_files && header && !done {
            while out.ends_with("\n\n") {
                out.pop();
            }
            out.push_str(&lines);
            out.push('\n');
            done = true;
        }
        in_files = if header { l.trim() == "[files]" } else { in_files };
        out.push_str(l);
        out.push('\n');
    }
    if !done {
        if !text.lines().any(|l| l.trim() == "[files]") {
            out.push_str("\n[files]\n");
        }
        out.push_str(&lines);
    }
    std::fs::write(&path, out).with_context(|| format!("writing {}", path.display()))?;
    Ok(added)
}

/// The problems with the frozen files and card versions of the checkout at `repo` (errors of `synaptext check`).
pub fn check(repo: &Path) -> Vec<String> {
    let path = repo.join(FILE);
    if !path.is_file() {
        return Vec::new();
    }
    let frozen = match Frozen::load(&path) {
        Ok(f) => f,
        Err(e) => return vec![format!("{FILE}: {e:#}")],
    };
    let mut err = Vec::new();

    // the keys are relative to pipeline/; the errors name the file from the checkout's root
    let base = repo.join(BASE);
    for (rel, sha) in &frozen.files {
        match file_sha(&base.join(rel)) {
            None => err.push(format!("{BASE}/{rel}: frozen in {FILE}, but gone; a versioned file is never removed")),
            Some(s) if &s != sha => err.push(format!(
                "{BASE}/{rel}: changed since it was frozen (sha256 {s}, frozen {sha}); a versioned file never \
                 changes: put the change in a new file with the next version"
            )),
            Some(_) => {}
        }
    }
    for rel in versioned_files(repo) {
        if !frozen.files.contains_key(&rel) {
            let sha = file_sha(&base.join(&rel)).unwrap_or_default();
            err.push(format!("{BASE}/{rel}: not frozen; add `\"{rel}\" = \"{sha}\"` under [files] in {FILE}"));
        }
    }

    let mut seen = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(repo.join(zoo::DIR))
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    dirs.sort();
    for d in dirs {
        let card_path = d.join(zoo::CARD);
        let at = card_path.strip_prefix(repo).unwrap_or(&card_path).display().to_string();
        // a card that does not parse is reported by the zoo check
        let Ok(card) = Card::load(&card_path) else { continue };
        seen.push(card.id.clone());
        if card.status != CardStatus::Measured {
            continue;
        }
        let fp = match fingerprint(repo, &card_path) {
            Ok(fp) => fp,
            Err(e) => {
                err.push(format!("{at}: {e:#}"));
                continue;
            }
        };
        let versions = frozen.cards.get(&card.id);
        let max = versions.into_iter().flat_map(|m| m.keys()).filter_map(|v| v.parse::<u32>().ok()).max();
        let v = card.version.to_string();
        match versions.and_then(|m| m.get(&v)) {
            Some(f) if f == &fp => {}
            Some(_) => {
                let next = max.unwrap_or(card.version) + 1;
                err.push(format!(
                    "{at}: what its anchors measure ({}, the env lock) changed since version {v} was frozen; raise \
                     `version` to {next} and add `{next} = \"{fp}\"` under [cards.{}] in {FILE}",
                    CARD_FIELDS.join(", "),
                    card.id
                ));
            }
            None => err.push(format!(
                "{at}: version {v} is not frozen; add `{v} = \"{fp}\"` under [cards.{}] in {FILE}",
                card.id
            )),
        }
        if let Some(m) = max.filter(|m| *m > card.version) {
            err.push(format!(
                "{at}: version {v} is below version {m}, which is frozen; a card's version never goes back"
            ));
        }
    }
    for id in frozen.cards.keys().filter(|id| !seen.contains(id)) {
        err.push(format!(
            "{FILE}: card {id} is frozen, but {}/ has no card with that id; a card is never removed",
            zoo::DIR
        ));
    }
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARD: &str = r#"id = "m"
family = "fam"
title = "t"
paper = "p"
adapter_api = 1
version = 1
measured_in = ["E1"]

[upstream.u]
lock_key = "o/r"
series = []
upstream_tree = "aaaa"
licence = "MIT"

[env]
name = "e"
lock = "lock.txt"
setup = ["families/fam/setup.sh", "E1"]
python = "3.10"
torch = "2.1"

[knobs]
lr = ["--lr", 0.001]

[controls]
shuffled = "shuffle@1"

[protocols]
allowed = ["p@1"]
default = "p@1"

[resources]
gpus_per_seed = 1
gpu_mem_mib = 1000
"#;

    fn write(repo: &Path, rel: &str, body: &str) {
        let p = repo.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, body).unwrap();
    }

    /// A checkout with one protocol, one manifest, one card, and the frozen.toml that matches them.
    fn checkout() -> tempfile::TempDir {
        let t = tempfile::tempdir().unwrap();
        let r = t.path();
        write(r, "pipeline/protocols/p@1.toml", "id = \"p@1\"\n");
        write(r, "pipeline/protocols/splits/p@1.json", "{}\n");
        write(r, "pipeline/protocols/README.md", "not versioned\n");
        write(r, "pipeline/zoo/m/method.toml", CARD);
        write(r, "lock.txt", "torch==2.1\n");
        freeze(r);
        t
    }

    /// Writes the frozen.toml the checkout's current files and card give.
    fn freeze(r: &Path) {
        let mut s = String::from("[files]\n");
        for f in versioned_files(r) {
            s.push_str(&format!("\"{f}\" = \"{}\"\n", file_sha(&r.join(BASE).join(&f)).unwrap()));
        }
        s.push_str(&format!(
            "\n[cards.m]\n1 = \"{}\"\n",
            fingerprint(r, &r.join("pipeline/zoo/m/method.toml")).unwrap()
        ));
        write(r, FILE, &s);
    }

    fn only(errs: Vec<String>, needle: &str) {
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains(needle), "{errs:?}");
    }

    #[test]
    fn versioned_names_are_name_at_a_positive_version_dot_toml_or_json() {
        for ok in ["p@1.toml", "a-b_c@12.json", "x@3.toml"] {
            assert!(is_versioned_name(ok), "{ok}");
        }
        for no in ["p.toml", "p@0.toml", "p@1.yaml", "@1.toml", "p@x.json", "p@1", "README.md"] {
            assert!(!is_versioned_name(no), "{no}");
        }
    }

    #[test]
    fn a_checkout_that_matches_its_frozen_toml_passes_and_one_without_it_freezes_nothing() {
        let t = checkout();
        assert_eq!(check(t.path()), Vec::<String>::new());
        assert_eq!(versioned_files(t.path()), ["protocols/p@1.toml", "protocols/splits/p@1.json"]);
        std::fs::remove_file(t.path().join(FILE)).unwrap();
        assert_eq!(check(t.path()), Vec::<String>::new());
    }

    #[test]
    fn a_frozen_file_that_changed_or_went_and_a_new_unfrozen_one_are_errors() {
        let t = checkout();
        let r = t.path();
        write(r, "pipeline/protocols/p@1.toml", "id = \"p@1\"\n# edited\n");
        only(check(r), "pipeline/protocols/p@1.toml: changed since it was frozen");

        let t = checkout();
        let r = t.path();
        std::fs::remove_file(r.join("pipeline/protocols/splits/p@1.json")).unwrap();
        only(check(r), "pipeline/protocols/splits/p@1.json: frozen in pipeline/frozen.toml, but gone");

        let t = checkout();
        let r = t.path();
        write(r, "pipeline/protocols/p@2.toml", "id = \"p@2\"\n");
        let errs = check(r);
        only(errs.clone(), "pipeline/protocols/p@2.toml: not frozen");
        // the error gives the exact line to add, and adding it passes
        let sha = file_sha(&r.join("pipeline/protocols/p@2.toml")).unwrap();
        assert!(errs[0].contains(&format!("`\"protocols/p@2.toml\" = \"{sha}\"`")), "{errs:?}");
        freeze(r);
        assert_eq!(check(r), Vec::<String>::new());
    }

    #[test]
    fn a_card_change_to_what_its_anchors_measure_needs_a_new_version() {
        // each change of an anchor field, or of the env lock's bytes, is an error at the same version
        for (from, to) in [
            ("upstream_tree = \"aaaa\"", "upstream_tree = \"bbbb\""),
            ("lr = [\"--lr\", 0.001]", "lr = [\"--lr\", 0.01]"),
            ("shuffled = \"shuffle@1\"", "shuffled = \"shuffle@2\""),
            ("measured_in = [\"E1\"]", "measured_in = [\"E1\"]\nseeds = [0, 1]"),
        ] {
            let t = checkout();
            let r = t.path();
            write(r, "pipeline/zoo/m/method.toml", &CARD.replacen(from, to, 1));
            only(check(r), "changed since version 1 was frozen; raise `version` to 2");
        }
        let t = checkout();
        write(t.path(), "lock.txt", "torch==2.2\n");
        only(check(t.path()), "changed since version 1 was frozen");

        // a title, a comment, the protocols it allows or its resources do not count
        let t = checkout();
        let r = t.path();
        let edited = CARD
            .replacen("title = \"t\"", "title = \"T\"  # a comment", 1)
            .replacen("allowed = [\"p@1\"]", "allowed = [\"p@1\", \"p@2\"]", 1)
            .replacen("gpu_mem_mib = 1000", "gpu_mem_mib = 2000", 1);
        write(r, "pipeline/zoo/m/method.toml", &edited);
        assert_eq!(check(r), Vec::<String>::new());

        // version 2 with its line passes; version 2 without it is not frozen
        let t = checkout();
        let r = t.path();
        let v2 = CARD.replacen("upstream_tree = \"aaaa\"", "upstream_tree = \"bbbb\"", 1).replacen(
            "version = 1",
            "version = 2",
            1,
        );
        write(r, "pipeline/zoo/m/method.toml", &v2);
        let errs = check(r);
        only(errs, "version 2 is not frozen; add `2 = \"");
        let fp = fingerprint(r, &r.join("pipeline/zoo/m/method.toml")).unwrap();
        let text = std::fs::read_to_string(r.join(FILE)).unwrap();
        write(r, FILE, &format!("{text}2 = \"{fp}\"\n"));
        assert_eq!(check(r), Vec::<String>::new());

        // going back to version 1 is an error even though version 1's line matches nothing now
        write(r, "pipeline/zoo/m/method.toml", CARD);
        let errs = check(r);
        assert!(errs.iter().any(|e| e.contains("version 1 is below version 2")), "{errs:?}");
    }

    #[test]
    fn planned_cards_are_not_frozen_and_a_frozen_card_is_never_removed() {
        let t = checkout();
        let r = t.path();
        write(r, "pipeline/zoo/n/method.toml", &CARD.replacen("id = \"m\"", "id = \"n\"\nstatus = \"planned\"", 1));
        assert_eq!(check(r), Vec::<String>::new(), "a planned card changes freely");
        std::fs::remove_dir_all(r.join("pipeline/zoo/m")).unwrap();
        only(check(r), "card m is frozen, but pipeline/zoo/ has no card with that id");
    }

    #[test]
    fn add_files_puts_the_lines_in_the_files_table_and_keeps_the_rest() {
        let t = checkout();
        let r = t.path();
        let before = std::fs::read_to_string(r.join(FILE)).unwrap();
        let with_comment = format!("# kept\n{before}");
        write(r, FILE, &with_comment);
        write(r, "pipeline/protocols/q@1.toml", "id = \"q@1\"\n");
        write(r, "pipeline/protocols/splits/q@1.json", "[]\n");
        assert_eq!(check(r).len(), 2);
        let added = add_files(r, &["protocols/q@1.toml", "protocols/splits/q@1.json", "protocols/p@1.toml"]).unwrap();
        assert_eq!(added, ["protocols/q@1.toml", "protocols/splits/q@1.json"], "p@1 is there already");
        assert_eq!(check(r), Vec::<String>::new());
        let text = std::fs::read_to_string(r.join(FILE)).unwrap();
        assert!(text.starts_with("# kept\n[files]\n"), "{text}");
        let q = text.find("protocols/q@1.toml").unwrap();
        assert!(q < text.find("[cards.m]").unwrap(), "the new lines are in [files], not in a card's table: {text}");
        // a checkout without frozen.toml: nothing is written
        std::fs::remove_file(r.join(FILE)).unwrap();
        assert!(add_files(r, &["protocols/q@1.toml"]).unwrap().is_empty());
        assert!(!r.join(FILE).exists());
    }

    /// This checkout: pipeline/frozen.toml is there and every versioned file and measured card matches it.
    #[test]
    fn this_checkout_has_a_frozen_toml_and_matches_it() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        assert!(repo.join(FILE).is_file(), "{FILE} is missing");
        assert_eq!(check(&repo), Vec::<String>::new());
        let frozen = Frozen::load(&repo.join(FILE)).unwrap();
        assert!(frozen.files.len() >= 9 && frozen.cards.len() >= 2, "{frozen:?}");
    }
}
