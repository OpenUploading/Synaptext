//! `tolerance_source`: where each comparison's criterion is set (a pipeline/published/targets.csv row or a
//! pipeline/experiments.toml experiment), and the commit and date at which it took its current value.
//!
//! The commit is found in git history, not stored by hand: from the file's newest commit, the walk steps back through
//! parents that still have the setting's current value, and the source is the commit at which no parent has it (the
//! commit that set it). A merge is never the source when one of its sides already had the value.
//! What is compared is the setting itself:
//! * a targets.csv row: its `tolerance_points` cell;
//! * an experiment, for point comparisons: `criterion`, `tolerance_points`, `relative_fraction` and `ranges` (a
//!   missing `criterion` is `abs_gap`, as `config::Experiment` reads it);
//! * an experiment, for count comparisons: `tolerance_count`.
//!
//! A setting whose working-tree value differs from HEAD's has no commit yet (commit and date null): commit the change,
//! then run `synaptext dashboard`. Without full history (no git, not the top of a repository, or a shallow clone; CI
//! checks out with `fetch-depth: 0`) the sources are taken from the committed results/index.json, and a warning says
//! so.
//!
//! A root commit (one with no parents) is where the history starts, not necessarily where a setting was set: the
//! public repository is a one-commit snapshot of the development repository, whose results/index.json names the
//! development commits. So when the walk ends at a root commit and HEAD's results/index.json dates that setting (same
//! file, a commit named), that source is kept. A setting changed in a later commit ends its walk there, as before.
//!
//! The same holds for a mirrored commit: the two repositories are kept in step, so a change made in one is
//! committed again in the other, with a `Mirrored-from: <commit>` trailer naming the original. The commit that set
//! a setting is the original, whose date is the one that counts (a tolerance set before a run stays dated before
//! it), so a walk that ends at a mirrored commit keeps the source HEAD's results/index.json gives, like a root.

use super::verdict::{Report, Setting, Unit};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

pub const TARGETS_FILE: &str = "pipeline/published/targets.csv";
/// Where targets.csv was until the root's directories were consolidated, before 0.1.0: its history before the
/// move is read there, so a tolerance keeps the commit that set it.
const TARGETS_FORMER: &str = "published/targets.csv";
pub const EXPERIMENTS_FILE: &str = "pipeline/experiments.toml";

/// The paths a file's history is read at: its own, then the one it had before a move.
fn history_paths(file: &'static str) -> Vec<&'static str> {
    if file == TARGETS_FILE {
        vec![file, TARGETS_FORMER]
    } else {
        vec![file]
    }
}

/// Where a comparison's criterion is set, and since when.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub file: &'static str,
    /// The commit at which the setting took its current value; None when it is not committed yet or unknown.
    pub commit: Option<String>,
    /// That commit's committer date, ISO 8601 UTC.
    pub date: Option<String>,
}

/// What is looked up in one file's history: a targets.csv row, or one part of an experiment.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    Target(String),
    ExperimentPoints(String),
    ExperimentCount(String),
}

impl Key {
    pub fn of(setting: &Setting, unit: Unit) -> Key {
        match (setting, unit) {
            (Setting::Target(id), _) => Key::Target(id.clone()),
            (Setting::Experiment(id), Unit::Points) => Key::ExperimentPoints(id.clone()),
            (Setting::Experiment(id), Unit::Count) => Key::ExperimentCount(id.clone()),
        }
    }
    pub fn file(&self) -> &'static str {
        match self {
            Key::Target(_) => TARGETS_FILE,
            _ => EXPERIMENTS_FILE,
        }
    }
}

/// The value of every key a version of a file holds, as comparable text.
type Values = BTreeMap<Key, String>;

fn number(v: Option<&toml::Value>) -> String {
    match v {
        Some(toml::Value::Float(f)) => format!("{f:?}"),
        Some(toml::Value::Integer(i)) => format!("{:?}", *i as f64),
        Some(other) => other.to_string(),
        None => "-".into(),
    }
}

/// The criterion settings of every experiment in a version of experiments.toml; None if it does not parse.
pub fn experiment_values(text: &str) -> Option<Values> {
    let doc: toml::Value = toml::from_str(text).ok()?;
    let mut out = Values::new();
    for e in doc.get("experiment").and_then(toml::Value::as_array).into_iter().flatten() {
        let Some(id) = e.get("id").and_then(toml::Value::as_str) else { continue };
        let kind = e.get("criterion").and_then(toml::Value::as_str).unwrap_or("abs_gap");
        let ranges = e.get("ranges").and_then(toml::Value::as_table).map_or_else(String::new, |t| {
            t.iter()
                .map(|(k, v)| {
                    let b: Vec<String> = v.as_array().into_iter().flatten().map(|x| number(Some(x))).collect();
                    format!("{k}=[{}]", b.join(","))
                })
                .collect::<Vec<_>>()
                .join(";")
        });
        let points =
            format!("{kind}|{}|{}|{ranges}", number(e.get("tolerance_points")), number(e.get("relative_fraction")));
        let count = e.get("tolerance_count").and_then(toml::Value::as_integer).unwrap_or(0).to_string();
        out.insert(Key::ExperimentPoints(id.into()), points);
        out.insert(Key::ExperimentCount(id.into()), count);
    }
    Some(out)
}

/// The `tolerance_points` cell of every row of a version of targets.csv (empty when blank or no column); None if
/// it does not parse.
pub fn target_values(text: &str) -> Option<Values> {
    let mut rdr = csv::ReaderBuilder::new().trim(csv::Trim::All).from_reader(text.as_bytes());
    let headers = rdr.headers().ok()?.clone();
    let id = headers.iter().position(|h| h == "target_id")?;
    let tol = headers.iter().position(|h| h == "tolerance_points");
    let mut out = Values::new();
    for rec in rdr.records() {
        let rec = rec.ok()?;
        let cell = tol.and_then(|i| rec.get(i)).unwrap_or("");
        let v = cell.parse::<f64>().map_or_else(|_| cell.to_string(), |x| format!("{x:?}"));
        out.insert(Key::Target(rec.get(id)?.to_string()), v);
    }
    Some(out)
}

fn values(file: &str, text: &str) -> Option<Values> {
    if file == TARGETS_FILE {
        target_values(text)
    } else {
        experiment_values(text)
    }
}

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(repo).args(args).env("LC_ALL", "C").output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Why the history cannot be read here, or None when it can: `repo` is the top of a git work tree with full history.
pub fn history_unavailable(repo: &Path) -> Option<String> {
    let Some(top) = git(repo, &["rev-parse", "--show-toplevel"]) else {
        return Some("not a git work tree".into());
    };
    let same = match (std::fs::canonicalize(top.trim()), std::fs::canonicalize(repo)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if !same {
        return Some("not the top of its git work tree".into());
    }
    if git(repo, &["rev-parse", "--is-shallow-repository"]).is_some_and(|s| s.trim() == "true") {
        return Some("a shallow clone (fetch with --unshallow, or check out with fetch-depth: 0)".into());
    }
    if git(repo, &["rev-parse", "--verify", "-q", "HEAD"]).is_none() {
        return Some("no commits yet".into());
    }
    None
}

fn utc(secs: i64) -> Option<String> {
    chrono::DateTime::from_timestamp(secs, 0).map(|d| d.format("%Y-%m-%dT%H:%M:%SZ").to_string())
}

/// The sources of `keys` in one file, from its history. Keys the working tree does not hold are left out.
///
/// The file's history is read as git simplifies it for that path (`git log --parents -- <file>`: each commit that
/// changed the file, with its parents rewritten to the nearest such commits). From the newest commit, the walk
/// steps to a parent that still has the current value (the first such parent) until none has: that commit set the
/// value. A merge therefore never counts as the source when one of its sides already had the value, whatever the
/// other side held. A file that moved (`history_paths`) is read at its former path too, in the commits before the move.
fn walk(repo: &Path, file: &'static str, keys: &[Key]) -> BTreeMap<Key, Source> {
    let mut out = BTreeMap::new();
    let Some(now) = std::fs::read_to_string(repo.join(file)).ok().and_then(|t| values(file, &t)) else {
        return out;
    };
    let paths = history_paths(file);
    let show = |rev: &str| -> Option<Values> {
        paths.iter().find_map(|p| git(repo, &["show", &format!("{rev}:{p}")])).and_then(|t| values(file, &t))
    };
    let head = show("HEAD").unwrap_or_default();
    let mut args = vec!["log", "--topo-order", "--parents", "--format=%H %ct %P", "--"];
    args.extend(&paths);
    let log = git(repo, &args).unwrap_or_default();
    // sha -> (committer time, rewritten parents), and the newest commit.
    let mut graph: BTreeMap<String, (i64, Vec<String>)> = BTreeMap::new();
    let mut tip: Option<String> = None;
    for line in log.lines() {
        let mut it = line.split_whitespace();
        let (Some(sha), Some(ct)) = (it.next(), it.next().and_then(|c| c.parse::<i64>().ok())) else { continue };
        tip.get_or_insert_with(|| sha.to_string());
        graph.insert(sha.to_string(), (ct, it.map(str::to_string).collect()));
    }
    let mut versions: BTreeMap<String, Values> = BTreeMap::new();
    let mut at = |sha: &str| -> Values {
        versions.entry(sha.to_string()).or_insert_with(|| show(sha).unwrap_or_default()).clone()
    };
    for k in keys {
        let Some(v) = now.get(k) else { continue };
        let uncommitted = Source { file, commit: None, date: None };
        let Some(mut node) = tip.clone().filter(|_| head.get(k) == Some(v)) else {
            out.insert(k.clone(), uncommitted);
            continue;
        };
        if at(&node).get(k) != Some(v) {
            out.insert(k.clone(), uncommitted);
            continue;
        }
        loop {
            let parents = graph.get(&node).map(|(_, p)| p.clone()).unwrap_or_default();
            match parents.into_iter().find(|p| graph.contains_key(p) && at(p).get(k) == Some(v)) {
                Some(p) => node = p,
                None => break,
            }
        }
        let date = graph.get(&node).and_then(|(ct, _)| utc(*ct));
        out.insert(k.clone(), Source { file, commit: Some(node), date });
    }
    out
}

/// The tolerance source of every report row that has a criterion, keyed by target id, and a warning when the
/// history could not be read and the sources come from the committed results/index.json instead.
pub fn sources(repo: &Path, rep: &Report) -> (BTreeMap<String, Source>, Option<String>) {
    let keyed: Vec<(&str, Key)> = rep
        .rows
        .iter()
        .filter_map(|r| r.setting.as_ref().map(|s| (r.target.target_id.as_str(), Key::of(s, r.unit))))
        .collect();
    let mut out = BTreeMap::new();
    if let Some(why) = history_unavailable(repo) {
        let committed = committed_sources(repo);
        for (id, k) in &keyed {
            let src = committed.get(*id).filter(|s| s.file == k.file()).cloned();
            out.insert(id.to_string(), src.unwrap_or(Source { file: k.file(), commit: None, date: None }));
        }
        let warning = format!(
            "tolerance_source: the git history cannot be read ({why}), so the commit and date of each tolerance are \
             taken from the committed results/index.json"
        );
        return (out, Some(warning));
    }
    let mut by_file: BTreeMap<&'static str, Vec<Key>> = BTreeMap::new();
    for (_, k) in &keyed {
        let v = by_file.entry(k.file()).or_default();
        if !v.contains(k) {
            v.push(k.clone());
        }
    }
    let mut found = BTreeMap::new();
    for (file, keys) in by_file {
        found.extend(walk(repo, file, &keys));
    }
    // A walk that ends at a root commit, or at a mirrored one, keeps the source HEAD's results/index.json gives that
    // setting, if any.
    let mut kept = root_commits(repo);
    kept.extend(mirrored_commits(repo));
    let mut at_head: Option<BTreeMap<String, Source>> = None;
    for (id, k) in keyed {
        let mut src = found.get(&k).cloned().unwrap_or(Source { file: k.file(), commit: None, date: None });
        if src.commit.as_ref().is_some_and(|c| kept.contains(c)) {
            let committed = at_head.get_or_insert_with(|| {
                git(repo, &["show", &format!("HEAD:{INDEX_FILE}")]).map(|t| parse_sources(&t)).unwrap_or_default()
            });
            if let Some(s) = committed.get(id).filter(|s| s.file == k.file() && s.commit.is_some()) {
                src = s.clone();
            }
        }
        out.insert(id.to_string(), src);
    }
    (out, None)
}

/// results/index.json, relative to the repository (index::json_path gives its full path).
const INDEX_FILE: &str = "results/index.json";

/// The commits with no parents that HEAD descends from.
fn root_commits(repo: &Path) -> BTreeSet<String> {
    git(repo, &["rev-list", "--max-parents=0", "HEAD"])
        .map(|s| s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())
        .unwrap_or_default()
}

/// The commits HEAD descends from whose message has a `Mirrored-from: <commit>` line: changes committed again from
/// the other repository of the pair (see the module comment).
fn mirrored_commits(repo: &Path) -> BTreeSet<String> {
    git(repo, &["rev-list", "-E", "--grep=^Mirrored-from: [0-9a-f]{7,40}$", "HEAD"])
        .map(|s| s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())
        .unwrap_or_default()
}

/// The `tolerance_source` of each row of the committed results/index.json, by target id.
fn committed_sources(repo: &Path) -> BTreeMap<String, Source> {
    std::fs::read_to_string(super::index::json_path(repo)).map(|t| parse_sources(&t)).unwrap_or_default()
}

/// The `tolerance_source` of each row of a results/index.json text, by target id.
fn parse_sources(text: &str) -> BTreeMap<String, Source> {
    let mut out = BTreeMap::new();
    let Some(doc) = serde_json::from_str::<Value>(text).ok() else {
        return out;
    };
    for row in doc.get("rows").and_then(Value::as_array).into_iter().flatten() {
        let (Some(id), Some(src)) = (row.get("target_id").and_then(Value::as_str), row.get("tolerance_source")) else {
            continue;
        };
        let file = match src.get("file").and_then(Value::as_str) {
            Some(TARGETS_FILE | TARGETS_FORMER) => TARGETS_FILE,
            Some(EXPERIMENTS_FILE) => EXPERIMENTS_FILE,
            _ => continue,
        };
        let s = |k: &str| src.get(k).and_then(Value::as_str).map(str::to_string);
        out.insert(id.to_string(), Source { file, commit: s("commit"), date: s("date") });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const EXP: &str = "[[experiment]]\nid = \"E1\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"fam\"\nenv = \"core\"\n\
                       module = \"families.fam.run\"\nprocs = 1\nmethods = [\"m1\"]\n";

    /// git in `repo` at `when`, with its own identity and no user or system config, so that a machine without a
    /// git identity (a CI runner) runs it the same way.
    fn git_at(repo: &Path, args: &[&str], when: i64) -> std::process::Output {
        let date = format!("@{when} +0000");
        Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .env("GIT_AUTHOR_DATE", &date)
            .env("GIT_COMMITTER_DATE", &date)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@example.invalid")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@example.invalid")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap()
    }

    fn run(repo: &Path, args: &[&str], when: i64) {
        let ok = git_at(repo, args, when);
        assert!(ok.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&ok.stderr));
    }

    /// Writes both files and commits them at `when` (seconds since the epoch); returns the commit.
    fn commit(repo: &Path, exp_extra: &str, csv_tol: &str, when: i64) -> String {
        std::fs::create_dir_all(repo.join("pipeline")).unwrap();
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(repo.join(EXPERIMENTS_FILE), format!("{EXP}{exp_extra}status = \"done\"\n")).unwrap();
        std::fs::write(repo.join(TARGETS_FILE), format!("target_id,value,tolerance_points\na,0.3,{csv_tol}\nb,0.4,\n"))
            .unwrap();
        run(repo, &["add", "-A"], when);
        run(repo, &["commit", "-q", "--allow-empty", "-m", "c"], when);
        git(repo, &["rev-parse", "HEAD"]).unwrap().trim().to_string()
    }

    fn have_git() -> bool {
        Command::new("git").arg("--version").output().is_ok_and(|o| o.status.success())
    }

    fn repo() -> (tempfile::TempDir, PathBuf) {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().to_path_buf();
        run(&p, &["init", "-q", "-b", "main"], 0);
        (t, p)
    }

    #[test]
    fn values_compare_the_setting_not_its_spelling() {
        let a = experiment_values(&format!("{EXP}tolerance_points = 2\ntolerance_count = 1\n")).unwrap();
        let b = experiment_values(&format!("{EXP}tolerance_points = 2.0\ncriterion = \"abs_gap\"\n")).unwrap();
        assert_eq!(a[&Key::ExperimentPoints("E1".into())], b[&Key::ExperimentPoints("E1".into())]);
        assert_ne!(a[&Key::ExperimentCount("E1".into())], b[&Key::ExperimentCount("E1".into())]);
        let r = experiment_values(&format!("{EXP}criterion = \"relative\"\nrelative_fraction = 0.5\n")).unwrap();
        assert_eq!(r[&Key::ExperimentPoints("E1".into())], "relative|-|0.5|");
        let g =
            experiment_values(&format!("{EXP}criterion = \"range\"\n[experiment.ranges]\na = [0.62, 0.92]\n")).unwrap();
        assert_eq!(g[&Key::ExperimentPoints("E1".into())], "range|-|-|a=[0.62,0.92]");
        let t = target_values("target_id,value,tolerance_points\na,0.3,1.0\nb,0.4,\n").unwrap();
        assert_eq!((t[&Key::Target("a".into())].as_str(), t[&Key::Target("b".into())].as_str()), ("1.0", ""));
        assert!(experiment_values("not = [toml").is_none());
    }

    #[test]
    fn the_source_is_the_first_commit_of_the_current_value() {
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let (_t, repo) = repo();
        let day = 86_400;
        let c1 = commit(&repo, "tolerance_points = 1.0\n", "", 10 * day);
        let c2 = commit(&repo, "tolerance_points = 2.0\n", "1.0", 20 * day);
        // An unrelated edit of both files keeps the sources.
        let _c3 = commit(&repo, "tolerance_points = 2.0\ntolerance_count = 0\nfinding = \"x\"\n", "1.0", 30 * day);
        let keys = [
            Key::ExperimentPoints("E1".into()),
            Key::ExperimentCount("E1".into()),
            Key::Target("a".into()),
            Key::Target("zz".into()),
        ];
        assert!(history_unavailable(&repo).is_none());
        let exp = walk(&repo, EXPERIMENTS_FILE, &keys[..2]);
        let pts = &exp[&keys[0]];
        assert_eq!((pts.commit.as_deref(), pts.date.as_deref()), (Some(c2.as_str()), Some("1970-01-21T00:00:00Z")));
        assert_eq!(exp[&keys[1]].commit.as_deref(), Some(c1.as_str()), "tolerance_count never changed");
        let tgt = walk(&repo, TARGETS_FILE, &keys[2..]);
        assert_eq!(tgt[&keys[2]].commit.as_deref(), Some(c2.as_str()));
        assert!(!tgt.contains_key(&keys[3]), "a key the file does not hold has no source");

        // The value changes back: the source is the commit that set it again, not the first time it appeared.
        let c4 = commit(&repo, "tolerance_points = 1.0\n", "1.0", 40 * day);
        assert_eq!(walk(&repo, EXPERIMENTS_FILE, &keys[..1])[&keys[0]].commit.as_deref(), Some(c4.as_str()));

        // Edited but not committed: no commit yet.
        std::fs::write(
            repo.join(EXPERIMENTS_FILE),
            format!("{EXP}criterion = \"relative\"\nrelative_fraction = 0.5\n"),
        )
        .unwrap();
        let s = &walk(&repo, EXPERIMENTS_FILE, &keys[..1])[&keys[0]];
        assert_eq!((s.file, s.commit.as_deref(), s.date.as_deref()), (EXPERIMENTS_FILE, None, None));
    }

    #[test]
    fn the_walk_follows_targets_csv_across_its_move() {
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let (_t, repo) = repo();
        let day = 86_400;
        std::fs::create_dir_all(repo.join("published")).unwrap();
        std::fs::write(repo.join(TARGETS_FORMER), "target_id,value,tolerance_points\na,0.3,1.0\nb,0.4,\n").unwrap();
        run(&repo, &["add", "-A"], day);
        run(&repo, &["commit", "-q", "-m", "set"], day);
        let set = git(&repo, &["rev-parse", "HEAD"]).unwrap().trim().to_string();
        std::fs::create_dir_all(repo.join("pipeline")).unwrap();
        run(&repo, &["mv", "published", "pipeline/published"], 2 * day);
        run(&repo, &["commit", "-q", "-m", "move"], 2 * day);
        let keys = [Key::Target("a".into())];
        let s = &walk(&repo, TARGETS_FILE, &keys)[&keys[0]];
        assert_eq!((s.file, s.commit.as_deref()), (TARGETS_FILE, Some(set.as_str())), "the move does not set it");
        let index =
            r#"{"rows":[{"target_id":"a","tolerance_source":{"file":"published/targets.csv","commit":"abc"}}]}"#;
        assert_eq!(parse_sources(index)["a"].file, TARGETS_FILE, "an index written before the move still counts");
    }

    #[test]
    fn a_merge_is_not_the_source_of_a_value_one_side_set() {
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let (_t, repo) = repo();
        let day = 86_400;
        let base = commit(&repo, "tolerance_points = 2.0\n", "", day);
        // A branch changes the tolerance; main meanwhile edits the same file elsewhere.
        run(&repo, &["checkout", "-q", "-b", "side"], 2 * day);
        let set = commit(&repo, "tolerance_points = 3.0\n", "", 2 * day);
        run(&repo, &["checkout", "-q", "main"], 3 * day);
        let other = commit(&repo, "tolerance_points = 2.0\nfinding = \"x\"\n", "1.0", 3 * day);
        // side merges main in (by hand: both edits kept), then main merges side.
        run(&repo, &["checkout", "-q", "side"], 4 * day);
        // It stops on the conflict, so its exit code is not checked; MERGE_HEAD makes the next commit the merge.
        let _ = git_at(&repo, &["merge", "-q", "--no-commit", "main"], 4 * day);
        assert!(repo.join(".git/MERGE_HEAD").exists(), "the merge started");
        commit(&repo, "tolerance_points = 3.0\nfinding = \"x\"\n", "1.0", 4 * day);
        let keys = [Key::ExperimentPoints("E1".into()), Key::ExperimentCount("E1".into()), Key::Target("a".into())];
        let exp = walk(&repo, EXPERIMENTS_FILE, &keys[..2]);
        assert_eq!(exp[&keys[0]].commit.as_deref(), Some(set.as_str()), "the side commit, not the merge");
        assert_eq!(exp[&keys[1]].commit.as_deref(), Some(base.as_str()));
        assert_eq!(walk(&repo, TARGETS_FILE, &keys[2..])[&keys[2]].commit.as_deref(), Some(other.as_str()));
        run(&repo, &["checkout", "-q", "main"], 5 * day);
        run(&repo, &["merge", "-q", "--no-ff", "-m", "m", "side"], 5 * day);
        let exp = walk(&repo, EXPERIMENTS_FILE, &keys[..1]);
        assert_eq!(exp[&keys[0]].commit.as_deref(), Some(set.as_str()), "the same after main merges side");
    }

    #[test]
    fn without_history_the_committed_index_is_kept() {
        use super::super::verdict::{self, tests::exp, tests::target};
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        let mut b = target("b", "fam", "m1", 0.4);
        b.tolerance_points = Some(0.25);
        let targets = [target("a", "fam", "m1", 0.3), b, target("c", "fam", "m1", 0.5)];
        let rep = verdict::build(repo, &[exp("E1", "fam", &["m1"], Some(0.5))], &targets).unwrap();
        std::fs::create_dir_all(repo.join("results")).unwrap();
        std::fs::write(
            super::super::index::json_path(repo),
            r#"{"rows":[
              {"target_id":"a","tolerance_source":{"file":"pipeline/experiments.toml","commit":"abc","date":"2026-12-04T00:00:00Z"}},
              {"target_id":"b","tolerance_source":{"file":"pipeline/experiments.toml","commit":"abc","date":"2026-12-04T00:00:00Z"}}]}"#,
        )
        .unwrap();
        let (src, warning) = sources(repo, &rep);
        assert!(warning.unwrap().contains("not a git work tree"));
        assert_eq!(
            src["a"],
            Source { file: EXPERIMENTS_FILE, commit: Some("abc".into()), date: Some("2026-12-04T00:00:00Z".into()) }
        );
        assert_eq!(src["b"], Source { file: TARGETS_FILE, commit: None, date: None }, "set elsewhere now");
        assert_eq!(src["c"], Source { file: EXPERIMENTS_FILE, commit: None, date: None }, "not in the index");
    }

    #[test]
    fn a_root_commit_keeps_the_source_the_committed_index_gives() {
        use super::super::verdict::{self, tests::exp, tests::target};
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let (_t, repo) = repo();
        let day = 86_400;
        // A one-commit snapshot: its index names commits of the history it was cut from.
        let mut b = target("b", "fam", "m1", 0.4);
        b.tolerance_points = Some(0.25);
        let targets = [target("a", "fam", "m1", 0.3), b, target("c", "fam", "m1", 0.5)];
        let rep = verdict::build(&repo, &[exp("E1", "fam", &["m1"], Some(0.5))], &targets).unwrap();
        std::fs::create_dir_all(repo.join("results")).unwrap();
        std::fs::write(
            super::super::index::json_path(&repo),
            r#"{"rows":[
              {"target_id":"a","tolerance_source":{"file":"pipeline/experiments.toml","commit":"abc","date":"2026-12-04T00:00:00Z"}},
              {"target_id":"b","tolerance_source":{"file":"pipeline/published/targets.csv","commit":"def","date":"2026-12-05T00:00:00Z"}}]}"#,
        )
        .unwrap();
        let root = commit(&repo, "tolerance_points = 0.5\n", "0.25", 10 * day);
        assert!(history_unavailable(&repo).is_none(), "full history: the walk runs");
        let (src, warning) = sources(&repo, &rep);
        assert!(warning.is_none());
        let abc =
            Source { file: EXPERIMENTS_FILE, commit: Some("abc".into()), date: Some("2026-12-04T00:00:00Z".into()) };
        let def = Source { file: TARGETS_FILE, commit: Some("def".into()), date: Some("2026-12-05T00:00:00Z".into()) };
        assert_eq!((&src["a"], &src["b"]), (&abc, &def), "the committed sources, not the root commit");
        assert_eq!(src["c"].commit.as_deref(), Some(root.as_str()), "a setting the index does not date: the root");

        // An unrelated commit keeps them; a later change of the experiment's tolerance is its own source.
        commit(&repo, "tolerance_points = 0.5\nfinding = \"x\"\n", "0.25", 20 * day);
        assert_eq!(sources(&repo, &rep).0, src, "an unrelated edit changes no source");
        let set = commit(&repo, "tolerance_points = 0.75\n", "0.25", 30 * day);
        let (now, _) = sources(&repo, &rep);
        assert_eq!(now["a"].commit.as_deref(), Some(set.as_str()), "the change is found");
        assert_eq!(now["a"].date.as_deref(), Some("1970-01-31T00:00:00Z"));
        assert_eq!(now["b"], def, "the target's tolerance did not change");
    }

    #[test]
    fn a_mirrored_commit_keeps_the_source_the_committed_index_gives() {
        use super::super::verdict::{self, tests::exp, tests::target};
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let (_t, repo) = repo();
        let day = 86_400;
        let targets = [target("a", "fam", "m1", 0.3), target("c", "fam", "m1", 0.5)];
        let rep = verdict::build(&repo, &[exp("E1", "fam", &["m1"], Some(0.5))], &targets).unwrap();
        // The history starts without the experiment's tolerance.
        commit(&repo, "", "", 10 * day);
        // A change brought over from the other repository sets it; the index it brings dates it there.
        let index = |commit: &str| {
            format!(
                r#"{{"rows":[{{"target_id":"a","tolerance_source":{{"file":"pipeline/experiments.toml","commit":"{commit}","date":"2026-12-04T00:00:00Z"}}}}]}}"#
            )
        };
        // Each mirror brings the index with it (the reset below takes results/ away again).
        let mirror = |msg: &str, when: i64| {
            std::fs::create_dir_all(repo.join("results")).unwrap();
            std::fs::write(super::super::index::json_path(&repo), index("abc1234")).unwrap();
            std::fs::write(repo.join(EXPERIMENTS_FILE), format!("{EXP}tolerance_points = 0.5\nstatus = \"done\"\n"))
                .unwrap();
            run(&repo, &["add", "-A"], when);
            run(&repo, &["commit", "-q", "--allow-empty", "-m", msg], when);
            git(&repo, &["rev-parse", "HEAD"]).unwrap().trim().to_string()
        };
        mirror("set E1's tolerance\n\nMirrored-from: abc1234def5678", 20 * day);
        let (src, warning) = sources(&repo, &rep);
        assert!(warning.is_none());
        let abc = Source {
            file: EXPERIMENTS_FILE,
            commit: Some("abc1234".into()),
            date: Some("2026-12-04T00:00:00Z".into()),
        };
        assert_eq!(src["a"], abc, "the original commit and its date, not the mirror's");

        // The same change without the trailer is its own source.
        run(&repo, &["reset", "-q", "--hard", "HEAD~1"], 30 * day);
        let plain = mirror("set E1's tolerance", 30 * day);
        assert_eq!(sources(&repo, &rep).0["a"].commit.as_deref(), Some(plain.as_str()));
        // Nor does a trailer that is not on a line of its own count.
        run(&repo, &["reset", "-q", "--hard", "HEAD~1"], 40 * day);
        let inline = mirror("set E1's tolerance (see Mirrored-from: abc1234def5678)", 40 * day);
        assert_eq!(sources(&repo, &rep).0["a"].commit.as_deref(), Some(inline.as_str()));

        // After a mirrored commit, a later change of the tolerance in this repository is its own source.
        run(&repo, &["reset", "-q", "--hard", "HEAD~1"], 50 * day);
        mirror("set E1's tolerance\n\nMirrored-from: abc1234def5678", 50 * day);
        let set = commit(&repo, "tolerance_points = 0.75\n", "", 60 * day);
        let now = sources(&repo, &rep).0;
        assert_eq!(now["a"].commit.as_deref(), Some(set.as_str()));
        assert_eq!(now["a"].date.as_deref(), Some("1970-03-02T00:00:00Z"));
    }

    #[test]
    fn without_history_nothing_is_walked() {
        if !have_git() {
            eprintln!("skipped: no git");
            return;
        }
        let t = tempfile::tempdir().unwrap();
        assert_eq!(history_unavailable(t.path()).as_deref(), Some("not a git work tree"));
        let (_t, repo) = repo();
        assert_eq!(history_unavailable(&repo).as_deref(), Some("no commits yet"));
        commit(&repo, "tolerance_points = 1.0\n", "", 1);
        std::fs::create_dir_all(repo.join("sub")).unwrap();
        assert_eq!(history_unavailable(&repo.join("sub")).as_deref(), Some("not the top of its git work tree"));
    }
}
