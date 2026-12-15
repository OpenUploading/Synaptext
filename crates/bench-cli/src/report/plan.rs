//! Reads the plan out of docs/experiments.md for `synaptext dashboard`: its phases, and for every task (`T<p>.<i>`) and
//! experiment (`E<p>.<i>`) the description, status and blockers.
//!
//! A row is any table row under a `## Phase <n>: <name>` heading whose table header starts with `ID`. Its
//! status is the last cell, which must start with one of the four status marks from the docs/experiments.md
//! legend; the text after the mark is kept as a note. A column whose header mentions "blocker" is read as
//! the row's blocker. Malformed rows are errors, so the dashboard never guesses.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Done,
    InProgress,
    Blocked,
    NotStarted,
}

impl Status {
    /// Board order: what is finished, what is moving, what is stuck, what has not started.
    pub const ALL: [Status; 4] = [Status::Done, Status::InProgress, Status::Blocked, Status::NotStarted];

    pub fn mark(self) -> &'static str {
        match self {
            Status::Done => "✅",
            Status::InProgress => "🟨",
            Status::Blocked => "⛔",
            Status::NotStarted => "⬜",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Status::Done => "done",
            Status::InProgress => "in progress",
            Status::Blocked => "blocked",
            Status::NotStarted => "not started",
        }
    }

    /// The status a cell starts with, and the rest of the cell.
    fn split(cell: &str) -> Option<(Status, &str)> {
        let c = cell.trim();
        Status::ALL.into_iter().find_map(|s| c.strip_prefix(s.mark()).map(|rest| (s, rest.trim())))
    }
}

#[derive(Debug, Clone)]
pub struct Item {
    pub id: String,
    pub status: Status,
    /// Status cell text after the mark (may be empty). Parsed and checked; no page shows it since results/README.md replaced
    /// the plan dashboard.
    #[allow(dead_code)]
    pub note: String,
    /// The blockers / prerequisites cell, if the table has one ("" when it says nothing). Parsed, not shown.
    #[allow(dead_code)]
    pub blocker: String,
}

#[derive(Debug, Clone)]
pub struct Phase {
    pub number: u32,
    /// Parsed, not shown since results/README.md replaced the plan dashboard.
    #[allow(dead_code)]
    pub name: String,
    pub items: Vec<Item>,
}

pub fn path(repo: &Path) -> PathBuf {
    repo.join("docs/experiments.md")
}

pub fn load(path: &Path) -> Result<Vec<Phase>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&text).with_context(|| format!("parsing {}", path.display()))
}

pub fn parse(text: &str) -> Result<Vec<Phase>> {
    let mut phases: Vec<Phase> = Vec::new();
    let mut in_phase = false;
    let mut header: Option<Vec<String>> = None;
    for (i, raw) in text.lines().enumerate() {
        let line_no = i + 1;
        let line = raw.trim();
        if let Some(h) = line.strip_prefix("## ") {
            header = None;
            in_phase = match phase_heading(h) {
                Some((number, name)) => {
                    if phases.iter().any(|p| p.number == number) {
                        bail!("line {line_no}: phase {number} appears twice");
                    }
                    phases.push(Phase { number, name, items: Vec::new() });
                    true
                }
                None => false,
            };
            continue;
        }
        if !line.starts_with('|') {
            header = None;
            continue;
        }
        if !in_phase {
            continue;
        }
        let cells = split_row(line);
        if cells.iter().all(|c| is_separator(c)) {
            continue;
        }
        let Some(h) = &header else {
            header = Some(cells);
            continue;
        };
        if h.first().map(String::as_str) != Some("ID") || !is_id(&cells[0]) {
            continue;
        }
        if cells.len() != h.len() {
            bail!("line {line_no}: {} has {} cells but its table header has {}", cells[0], cells.len(), h.len());
        }
        let id = cells[0].clone();
        let phase = phases.last_mut().expect("in_phase implies a phase");
        if id_phase(&id) != Some(phase.number) {
            bail!("line {line_no}: {id} sits under phase {}", phase.number);
        }
        let status_cell = cells.last().expect("cells are not empty");
        let Some((status, note)) = Status::split(status_cell) else {
            bail!(
                "line {line_no}: the status of {id} must start with ✅, 🟨, ⛔ or ⬜ (the docs/experiments.md legend), \
                 found {status_cell:?}"
            );
        };
        let blocker = h
            .iter()
            .position(|c| c.to_lowercase().contains("blocker"))
            .map(|k| cells[k].trim())
            .filter(|c| !c.is_empty() && *c != "—" && *c != "-")
            .unwrap_or_default()
            .to_string();
        if phases.iter().flat_map(|p| &p.items).any(|it| it.id == id) {
            bail!("line {line_no}: {id} appears twice");
        }
        let phase = phases.last_mut().expect("in_phase implies a phase");
        phase.items.push(Item { id, status, note: note.to_string(), blocker });
    }
    if phases.is_empty() {
        bail!("no `## Phase <n>: <name>` headings");
    }
    Ok(phases)
}

/// "Phase 2: Reading EEG → text (ZuCo 1 and 2)" -> (2, "Reading EEG → text (ZuCo 1 and 2)").
fn phase_heading(h: &str) -> Option<(u32, String)> {
    let rest = h.trim().strip_prefix("Phase ")?;
    let (num, name) = rest.split_once(':')?;
    Some((num.trim().parse().ok()?, name.trim().to_string()))
}

/// Cells of a table row, honouring `\|` escapes.
fn split_row(line: &str) -> Vec<String> {
    let inner = line.trim().trim_start_matches('|');
    let inner = inner.strip_suffix('|').filter(|s| !s.ends_with('\\')).unwrap_or(inner);
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cur.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn is_separator(c: &str) -> bool {
    let c = c.trim();
    !c.is_empty() && c.trim_matches(':').chars().all(|ch| ch == '-') && c.contains('-')
}

/// T0.1, E1.12, ...
fn is_id(s: &str) -> bool {
    id_phase(s).is_some()
}

fn id_phase(s: &str) -> Option<u32> {
    let rest = s.strip_prefix('T').or_else(|| s.strip_prefix('E'))?;
    let (p, i) = rest.split_once('.')?;
    if p.is_empty() || i.is_empty() || !i.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    p.parse().ok()
}

/// A short label for a long description: markdown stripped, cut at the first clause break (": ", "; ", ", ",
/// " (", " — ") outside parentheses that leaves at least 20 characters, at most 70 characters.
/// "GLIM official checkpoint, test only" -> "GLIM official checkpoint". Unused since results/README.md replaced the plan
/// dashboard; kept with its tests for the plan's next reader.
#[allow(dead_code)]
pub fn short(description: &str) -> String {
    const MIN: usize = 20;
    const MAX: usize = 70;
    let plain = description.replace("**", "").replace('`', "");
    let mut depth = 0i32;
    let mut cut = None;
    for (k, ch) in plain.char_indices() {
        let rest = &plain[k..];
        if depth == 0
            && plain[..k].chars().count() >= MIN
            && [": ", "; ", ", ", " (", " — "].iter().any(|sep| rest.starts_with(sep))
        {
            cut = Some(k);
            break;
        }
        match ch {
            '(' => depth += 1,
            ')' => depth = (depth - 1).max(0),
            _ => {}
        }
    }
    let s = plain[..cut.unwrap_or(plain.len())].trim();
    if s.chars().count() <= MAX {
        return s.to_string();
    }
    let mut out = String::new();
    for w in s.split_whitespace() {
        if out.chars().count() + w.chars().count() + 1 > MAX - 1 {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "# Experiment list\n\n\
**Status**: ⬜ not started · 🟨 in progress · ✅ done · ⛔ blocked\n\n\
## Phase 0: Infrastructure tasks\n\n\
| ID | Task | Notes | Status |\n|---|---|---|---|\n\
| T0.1 | `synaptext/` shared code | merged | ✅ done |\n\
| T0.4 | CI and branch protection | convention only | ⛔ Awaiting a decision |\n\n\
| Env | Path |\n|---|---|\n| core | envs/core |\n\n\
## Phase 2: Reading EEG → text (ZuCo 1 and 2)\n\n\
| ID | Experiment | Prerequisites / blockers | Status |\n|---|---|---|---|\n\
| E2.0 | Download ZuCo1, checking each md5; then ZuCo2 | — | 🟨 ZuCo1 downloading |\n\
| E2.1 | GLIM official checkpoint, test only | Needs ZuCo1+2 \\| license | ⬜ |\n\n\
## Execution order\n\n| ID | Step | Status |\n|---|---|---|\n| E9.1 | ignored | ⬜ |\n";

    #[test]
    fn parses_phases_rows_status_and_blockers() {
        let p = parse(DOC).unwrap();
        assert_eq!(p.iter().map(|p| p.number).collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(p[1].name, "Reading EEG → text (ZuCo 1 and 2)");
        let ids: Vec<&str> = p.iter().flat_map(|p| &p.items).map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["T0.1", "T0.4", "E2.0", "E2.1"], "non-ID tables and non-phase sections are skipped");
        let t04 = &p[0].items[1];
        assert_eq!((t04.status, t04.note.as_str(), t04.blocker.as_str()), (Status::Blocked, "Awaiting a decision", ""));
        let e20 = &p[1].items[0];
        assert_eq!(
            (e20.status, e20.note.as_str(), e20.blocker.as_str()),
            (Status::InProgress, "ZuCo1 downloading", "")
        );
        let e21 = &p[1].items[1];
        assert_eq!((e21.status, e21.blocker.as_str()), (Status::NotStarted, "Needs ZuCo1+2 | license"));
    }

    #[test]
    fn a_status_without_a_mark_is_an_error() {
        let doc = "## Phase 0: Infra\n\n| ID | Task | Status |\n|---|---|---|\n| T0.3 | Rust | in progress |\n";
        let e = parse(doc).unwrap_err().to_string();
        assert!(e.contains("line 5") && e.contains("T0.3") && e.contains("must start with"), "{e}");
    }

    #[test]
    fn wrong_phase_duplicate_ids_and_short_rows_are_errors() {
        let wrong = "## Phase 1: A\n\n| ID | X | Status |\n|---|---|---|\n| E2.1 | x | ⬜ |\n";
        assert!(parse(wrong).unwrap_err().to_string().contains("sits under phase 1"));
        let dup = "## Phase 1: A\n\n| ID | X | Status |\n|---|---|---|\n| E1.1 | x | ⬜ |\n| E1.1 | y | ⬜ |\n";
        assert!(parse(dup).unwrap_err().to_string().contains("appears twice"));
        let short_row = "## Phase 1: A\n\n| ID | X | Status |\n|---|---|---|\n| E1.1 | ⬜ |\n";
        assert!(parse(short_row).unwrap_err().to_string().contains("has 2 cells"));
        assert!(parse("# nothing\n").is_err());
    }

    #[test]
    fn short_labels() {
        assert_eq!(short("GLIM official checkpoint, test only"), "GLIM official checkpoint");
        assert_eq!(
            short("CI (GitHub Actions running pytest) and `main` branch protection"),
            "CI (GitHub Actions running pytest) and main branch protection"
        );
        assert_eq!(
            short("`synaptext report` (Rust orchestration, T0.3): generate the table"),
            "synaptext report (Rust orchestration, T0.3)"
        );
        assert_eq!(short("Willett data: train the cffan GRU; measure PER"), "Willett data: train the cffan GRU");
        let long = short(&"word ".repeat(40));
        assert!(long.ends_with('…') && long.chars().count() <= 70, "{long}");
    }
}
