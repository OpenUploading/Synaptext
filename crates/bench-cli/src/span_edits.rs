//! Span edits: our changes to an upstream checkout, in files that hold only our own text (docs/span-edits.md).
//!
//! A patch file carries lines of the code it changes (context and `-` lines). An edit file carries none: each edit
//! names an upstream file, an anchor (a range of whole lines, by line number) with the sha256 of the anchor's bytes,
//! and spans inside the anchor (byte offsets) with our replacement text. The applier checks every anchor's hash
//! before it changes anything, so an edit applied to the wrong commit, or twice, fails loudly, as `git apply` does.
//! A file that is ours alone (a new file) is copied from the repository (`[[add]]`). Optional `[[check]]` entries
//! hold the sha256 of whole files before and after an edit file, so the applier can prove it produced the same bytes
//! as the patches it replaced.
//!
//! Paths are canonical: a tree path is `name/name/...` with no root, no empty, `.` or `..` part and no trailing slash,
//! so two spellings never name one file; an `[[add]]` source may start with one `..` (the family directory above the
//! edit files) and is otherwise the same. Nothing is written through a symlink inside the tree.
//!
//! Commands (internal: families' setup scripts call them; `synaptext _span_edits --help`):
//! * `apply --to DIR FILE...`: apply edit files in order to the tree DIR; all checks pass before anything is written.
//! * `clean --upstream DIR FILE...`: fail when a span's text holds a whole line of the upstream file it edits.
//! * `from-patch PATCH`: convert a `git diff` / `git format-patch` file into an edit file (the one-off conversion).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

/// The format id an edit file must declare.
pub const FORMAT: &str = "synaptext-span-edits@1";

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// One edit file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditFile {
    pub format: String,
    /// The upstream it applies to, `owner/repo@sha` (informational; the anchors are what is checked).
    #[serde(default)]
    pub upstream: Option<String>,
    #[serde(default)]
    pub check: Vec<Check>,
    #[serde(default)]
    pub edit: Vec<Edit>,
    #[serde(default)]
    pub add: Vec<Add>,
}

/// The sha256 of a whole file before and after this edit file is applied.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub file: String,
    #[serde(default)]
    pub before: Option<String>,
    #[serde(default)]
    pub after: Option<String>,
}

/// One anchor in one file, and the spans replaced inside it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    /// Path in the tree, `/`-separated, relative.
    pub file: String,
    /// First line of the anchor, from 1, in the file as the edit files before this one leave it.
    pub line: usize,
    /// Number of whole lines in the anchor (each with its newline, the last one without when the file ends there).
    pub lines: usize,
    /// sha256 of the anchor's bytes.
    pub sha256: String,
    pub span: Vec<Span>,
}

/// Bytes `start..end` of the anchor are replaced by `text`; `start == end` inserts.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub text: String,
}

/// A file that is ours alone, copied into the tree.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Add {
    pub file: String,
    /// Path of the content, relative to the edit file's directory.
    pub from: String,
    #[serde(default)]
    pub sha256: Option<String>,
}

pub fn parse(text: &str) -> Result<EditFile> {
    let f: EditFile = toml::from_str(text)?;
    if f.format != FORMAT {
        bail!("format is {:?}, expected {FORMAT:?}", f.format);
    }
    for p in f.edit.iter().map(|e| &e.file).chain(f.add.iter().map(|a| &a.file)).chain(f.check.iter().map(|c| &c.file))
    {
        tree_path(p)?;
    }
    for a in &f.add {
        add_source_rel(&a.from)?;
    }
    Ok(f)
}

/// Whether every `/`-separated part of `p` is a plain name: not empty (no root, no `//`, no trailing slash), not `.`
/// and not `..`; and `p` names a path the same way on every platform (no `\`).
fn canonical_parts(p: &str) -> bool {
    !p.is_empty()
        && !p.contains('\\')
        && p.split('/').all(|s| !s.is_empty() && s != "." && s != "..")
        && Path::new(p).components().all(|c| matches!(c, Component::Normal(_)))
}

/// A canonical relative path inside the tree (canonical_parts), so that one file has one spelling.
fn tree_path(p: &str) -> Result<PathBuf> {
    if !canonical_parts(p) {
        bail!("{p:?} is not a canonical relative path inside the tree (no root, no empty, `.` or `..` part, no trailing slash)");
    }
    Ok(PathBuf::from(p))
}

/// An `[[add]]` source, relative to the edit file's directory: canonical, after at most one leading `..`, so it stays
/// inside the directory above the edit files (the family's). Returns (whether it starts with `..`, the rest).
fn add_source_rel(from: &str) -> Result<(bool, &str)> {
    let (up, rest) = match from.strip_prefix("../") {
        Some(r) => (true, r),
        None => (false, from),
    };
    if !canonical_parts(rest) {
        bail!("[[add]] from {from:?}: not a canonical relative path, with at most one leading `..`, inside the directory above the edit files");
    }
    Ok((up, rest))
}

/// Fails when `root/rel`, or any directory between `root` and it, is a symbolic link: the applier reads and writes
/// only the tree's own files. Parts that do not exist yet are fine (an `[[add]]` creates them).
fn no_symlink_below(root: &Path, rel: &Path) -> Result<()> {
    let mut p = root.to_path_buf();
    for c in rel.components() {
        p.push(c);
        match std::fs::symlink_metadata(&p) {
            Ok(m) if m.file_type().is_symlink() => {
                bail!("{} is a symbolic link: span edits are not applied through one", p.display())
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", p.display())),
        }
    }
    Ok(())
}

/// The tree being edited: files on disk, and the files the edit files so far have changed or added.
pub struct Tree {
    root: PathBuf,
    changed: BTreeMap<String, Vec<u8>>,
}

impl Tree {
    pub fn new(root: &Path) -> Self {
        Tree { root: root.to_path_buf(), changed: BTreeMap::new() }
    }
    fn get(&self, file: &str) -> Result<Option<Vec<u8>>> {
        if let Some(b) = self.changed.get(file) {
            return Ok(Some(b.clone()));
        }
        let p = self.root.join(tree_path(file)?);
        match std::fs::read(&p) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
        }
    }
    fn read(&self, file: &str) -> Result<Vec<u8>> {
        self.get(file)?.with_context(|| format!("{file}: no such file in {}", self.root.display()))
    }
    /// Writes every changed file (through a temporary file renamed into place). Every path is checked first: none
    /// may lead through a symbolic link inside the tree. A check failure writes nothing; an I/O error midway can
    /// leave the files before it written (callers such as setup.sh reset the tree before they apply).
    pub fn write(&self) -> Result<()> {
        for file in self.changed.keys() {
            no_symlink_below(&self.root, &tree_path(file)?)?;
        }
        for (file, bytes) in &self.changed {
            let p = self.root.join(tree_path(file)?);
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
            }
            let tmp = p.with_extension("span-edits.tmp");
            std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
            std::fs::rename(&tmp, &p).with_context(|| format!("renaming {} into place", tmp.display()))?;
        }
        Ok(())
    }
    /// The changed files with their sha256.
    pub fn hashes(&self) -> BTreeMap<String, String> {
        self.changed.iter().map(|(f, b)| (f.clone(), sha256_hex(b))).collect()
    }
}

/// Byte offset where each line starts (a line ends after its `\n`, or at the end of the file).
fn line_starts(b: &[u8]) -> Vec<usize> {
    let mut s = vec![0];
    s.extend(b.iter().enumerate().filter(|(i, c)| **c == b'\n' && i + 1 < b.len()).map(|(i, _)| i + 1));
    if b.is_empty() {
        s.clear();
    }
    s
}

/// The byte range of lines `line..line+lines` (from 1).
fn anchor_range(b: &[u8], starts: &[usize], line: usize, lines: usize) -> Option<(usize, usize)> {
    if line == 0 || lines == 0 || line - 1 + lines > starts.len() {
        return None;
    }
    let end = starts.get(line - 1 + lines).copied().unwrap_or(b.len());
    Some((starts[line - 1], end))
}

/// Applies one edit file to the tree (in memory). `dir` is the edit file's directory (for `[[add]]` sources); `name`
/// names it in errors. Nothing is changed in the tree when any check fails.
pub fn apply(tree: &mut Tree, f: &EditFile, dir: &Path, name: &str) -> Result<Vec<String>> {
    for c in &f.check {
        if let Some(want) = &c.before {
            let got = tree.get(&c.file)?.map(|b| sha256_hex(&b));
            if got.as_deref() != Some(want.as_str()) {
                bail!(
                    "{name}: {} before the edits is sha256 {}, expected {want}: not the tree this edit file was made for",
                    c.file,
                    got.as_deref().unwrap_or("(missing)")
                );
            }
        }
    }
    let mut out: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    for e in &f.edit {
        if !order.contains(&e.file) {
            order.push(e.file.clone());
        }
    }
    for file in &order {
        let before = tree.read(file).with_context(|| format!("{name}: an edit names {file}"))?;
        let starts = line_starts(&before);
        let mut cuts: Vec<(usize, usize, &str)> = Vec::new();
        for e in f.edit.iter().filter(|e| &e.file == file) {
            let (a0, a1) = anchor_range(&before, &starts, e.line, e.lines).with_context(|| {
                format!(
                    "{name}: {file} has {} lines, the anchor is lines {}..{}",
                    starts.len(),
                    e.line,
                    e.line + e.lines
                )
            })?;
            let got = sha256_hex(&before[a0..a1]);
            if got != e.sha256 {
                bail!(
                    "{name}: {file} lines {}-{}: the text at the anchor has sha256 {got}, expected {}. The upstream file \
                     is not the one this edit was made for (another commit, or the edits applied twice)",
                    e.line,
                    e.line + e.lines - 1,
                    e.sha256
                );
            }
            if e.span.is_empty() {
                bail!("{name}: {file} line {}: an edit with no span", e.line);
            }
            for s in &e.span {
                if s.start > s.end || s.end > a1 - a0 {
                    bail!(
                        "{name}: {file} line {}: span {}..{} is outside the anchor ({} bytes)",
                        e.line,
                        s.start,
                        s.end,
                        a1 - a0
                    );
                }
                cuts.push((a0 + s.start, a0 + s.end, s.text.as_str()));
            }
        }
        let mut at = 0;
        let mut new = Vec::with_capacity(before.len());
        for (s, e, text) in &cuts {
            if *s < at {
                bail!("{name}: {file}: spans overlap or are out of order at byte {s}");
            }
            new.extend_from_slice(&before[at..*s]);
            new.extend_from_slice(text.as_bytes());
            at = *e;
        }
        new.extend_from_slice(&before[at..]);
        out.insert(file.clone(), new);
    }
    for a in &f.add {
        if out.contains_key(&a.file) || tree.get(&a.file)?.is_some() {
            bail!("{name}: {} already exists; an [[add]] only creates files", a.file);
        }
        let (up, rest) = add_source_rel(&a.from)?;
        let base = if up { dir.parent().unwrap_or(Path::new("..")).to_path_buf() } else { dir.to_path_buf() };
        no_symlink_below(&base, Path::new(rest)).with_context(|| format!("{name}: [[add]] {}", a.file))?;
        let src = base.join(rest);
        let bytes = std::fs::read(&src)
            .with_context(|| format!("{name}: reading the content of {} from {}", a.file, src.display()))?;
        if let Some(want) = &a.sha256 {
            let got = sha256_hex(&bytes);
            if &got != want {
                bail!("{name}: {} has sha256 {got}, expected {want}", src.display());
            }
        }
        out.insert(a.file.clone(), bytes);
        order.push(a.file.clone());
    }
    for c in &f.check {
        if let Some(want) = &c.after {
            let got = match out.get(&c.file) {
                Some(b) => Some(sha256_hex(b)),
                None => tree.get(&c.file)?.map(|b| sha256_hex(&b)),
            };
            if got.as_deref() != Some(want.as_str()) {
                bail!(
                    "{name}: {} after the edits is sha256 {}, expected {want}",
                    c.file,
                    got.as_deref().unwrap_or("(missing)")
                );
            }
        }
    }
    tree.changed.extend(out);
    Ok(order)
}

fn load(path: &Path) -> Result<EditFile> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&text).with_context(|| format!("{}", path.display()))
}

/// The edit files a list names: a file ending in `series` lists them one per line (relative to its directory; `#`
/// starts a comment); any other path is an edit file.
pub fn expand(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if p.file_name().is_some_and(|n| n == "series") {
            let dir = p.parent().unwrap_or(Path::new("."));
            let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
                out.push(dir.join(l));
            }
        } else {
            out.push(p.clone());
        }
    }
    Ok(out)
}

/// `apply`: every edit file in order, in memory; then, unless `check_only`, the changed files are written.
pub fn cmd_apply(to: &Path, files: &[PathBuf], check_only: bool) -> Result<Value> {
    let mut tree = Tree::new(to);
    let mut applied = Vec::new();
    for p in expand(files)? {
        let f = load(&p)?;
        let dir = p.parent().unwrap_or(Path::new("."));
        let touched = apply(&mut tree, &f, dir, &p.display().to_string())?;
        applied.push(json!({"edit_file": p.display().to_string(), "upstream": f.upstream, "files": touched}));
    }
    if !check_only {
        tree.write()?;
    }
    Ok(json!({"command": "_span_edits apply", "ok": true, "tree": to.display().to_string(), "written": !check_only,
              "applied": applied, "sha256": tree.hashes()}))
}

/// `clean`: no span's text may hold a whole line (stripped, not blank) of the upstream file it edits, as that file
/// stands in `upstream` (the pristine checkout). Findings name the edit file, the edit and the line of the span text,
/// never the text.
pub fn cmd_clean(upstream: &Path, files: &[PathBuf]) -> Result<(Value, bool)> {
    let mut findings = Vec::new();
    let mut lines_of: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut checked = 0usize;
    for p in expand(files)? {
        let f = load(&p)?;
        for (i, e) in f.edit.iter().enumerate() {
            let set = match lines_of.get(&e.file) {
                Some(s) => s,
                None => {
                    // A file the upstream does not have would make every line look clean: that is an error.
                    let path = upstream.join(tree_path(&e.file)?);
                    let text = std::fs::read(&path).with_context(|| {
                        format!(
                            "{}: {} edits {}, which the upstream checkout does not have",
                            p.display(),
                            e.file,
                            path.display()
                        )
                    })?;
                    let s = String::from_utf8_lossy(&text)
                        .lines()
                        .map(|l| l.trim().to_string())
                        .filter(|l| !l.is_empty())
                        .collect();
                    lines_of.entry(e.file.clone()).or_insert(s)
                }
            };
            for (j, s) in e.span.iter().enumerate() {
                for (k, l) in s.text.split('\n').enumerate() {
                    checked += 1;
                    let l = l.trim();
                    if !l.is_empty() && set.contains(l) {
                        findings.push(json!({"edit_file": p.display().to_string(), "edit": i + 1, "span": j + 1,
                                             "text_line": k + 1, "file": e.file}));
                    }
                }
            }
        }
    }
    let ok = findings.is_empty();
    Ok((json!({"command": "_span_edits clean", "ok": ok, "lines_checked": checked, "findings": findings}), ok))
}

// ---- conversion from a patch ---------------------------------------------------------------------------------

/// One file's change in a patch.
struct FilePatch {
    path: String,
    new_file: bool,
    hunks: Vec<Hunk>,
}

/// One hunk: the old start line and its lines, each with its kind (' ', '-', '+') and its bytes (newline included
/// unless git marked it "\ No newline at end of file").
struct Hunk {
    old_start: usize,
    lines: Vec<(u8, Vec<u8>)>,
}

fn parse_patch(text: &str) -> Result<Vec<FilePatch>> {
    let mut files: Vec<FilePatch> = Vec::new();
    // Lines still to read in the current hunk, old side and new side (from its header).
    let (mut old_left, mut new_left) = (0usize, 0usize);
    for raw in text.split_inclusive('\n') {
        let line = raw.strip_suffix('\n').unwrap_or(raw);
        if line.starts_with("\\ ") {
            // "\ No newline at end of file": the line before it has no newline.
            if let Some((_, last)) = files.last_mut().and_then(|f| f.hunks.last_mut()).and_then(|h| h.lines.last_mut())
            {
                if last.last() == Some(&b'\n') {
                    last.pop();
                }
            }
            continue;
        }
        if old_left + new_left > 0 {
            let h = files.last_mut().and_then(|f| f.hunks.last_mut()).expect("in a hunk");
            // An empty context line may have lost its space.
            let (kind, body) =
                if raw == "\n" { (b' ', raw.as_bytes()) } else { (raw.as_bytes()[0], &raw.as_bytes()[1..]) };
            match kind {
                b' ' if old_left > 0 && new_left > 0 => (old_left, new_left) = (old_left - 1, new_left - 1),
                b'-' if old_left > 0 => old_left -= 1,
                b'+' if new_left > 0 => new_left -= 1,
                _ => bail!("a hunk line does not match its header: {line:?}"),
            }
            h.lines.push((kind, body.to_vec()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            let b = rest.rsplit_once(" b/").map(|(_, b)| b).context("a diff --git line without b/")?;
            files.push(FilePatch { path: b.to_string(), new_file: false, hunks: vec![] });
            continue;
        }
        let Some(f) = files.last_mut() else { continue };
        if line.starts_with("new file mode") {
            f.new_file = true;
        } else if line.starts_with("deleted file mode") || line.starts_with("rename ") || line.starts_with("Binary") {
            bail!("{}: deleted, renamed and binary files are not supported", f.path);
        } else if let Some(h) = line.strip_prefix("@@ -") {
            // @@ -a[,b] +c[,d] @@: a count left out is 1.
            let mut it = h.split_whitespace();
            let range = |s: Option<&str>, sign: char| -> Result<(usize, usize)> {
                let s = s.and_then(|s| s.strip_prefix(sign)).unwrap_or(s.unwrap_or(""));
                let (a, b) = s.split_once(',').unwrap_or((s, "1"));
                Ok((a.parse().context("a hunk header")?, b.parse().context("a hunk header")?))
            };
            let (old_start, old_n) = range(it.next(), '-')?;
            let (_, new_n) = range(it.next(), '+')?;
            f.hunks.push(Hunk { old_start, lines: vec![] });
            (old_left, new_left) = (old_n, new_n);
        }
    }
    if old_left + new_left > 0 {
        bail!("the patch ends inside a hunk");
    }
    Ok(files)
}

/// The common runs of `a` and `b` (longest first, recursively), each at least `min` long: (a_start, b_start, len).
fn common_runs(a: &[char], b: &[char], min: usize) -> Vec<(usize, usize, usize)> {
    fn rec(a: &[char], b: &[char], ao: usize, bo: usize, min: usize, out: &mut Vec<(usize, usize, usize)>) {
        if a.len() < min || b.len() < min || a.len().saturating_mul(b.len()) > 20_000_000 {
            return;
        }
        let (mut best, mut bi, mut bj) = (0, 0, 0);
        let mut prev = vec![0usize; b.len() + 1];
        for i in 1..=a.len() {
            let mut cur = vec![0usize; b.len() + 1];
            for j in 1..=b.len() {
                if a[i - 1] == b[j - 1] {
                    cur[j] = prev[j - 1] + 1;
                    if cur[j] > best {
                        (best, bi, bj) = (cur[j], i - cur[j], j - cur[j]);
                    }
                }
            }
            prev = cur;
        }
        if best < min {
            return;
        }
        rec(&a[..bi], &b[..bj], ao, bo, min, out);
        out.push((ao + bi, bo + bj, best));
        rec(&a[bi + best..], &b[bj + best..], ao + bi + best, bo + bj + best, min, out);
    }
    let mut out = Vec::new();
    rec(a, b, 0, 0, min, &mut out);
    out
}

/// The spans that turn `old` into `new`: byte offsets in `old`, and the new text of each.
fn spans(old: &str, new: &str) -> Vec<(usize, usize, String)> {
    let (a, b): (Vec<char>, Vec<char>) = (old.chars().collect(), new.chars().collect());
    let byte = |s: &[char], i: usize| s[..i].iter().map(|c| c.len_utf8()).sum::<usize>();
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    let mut runs = common_runs(&a, &b, 3);
    runs.push((a.len(), b.len(), 0));
    for (ai, bj, len) in runs {
        if ai > i || bj > j {
            out.push((byte(&a, i), byte(&a, ai), b[j..bj].iter().collect()));
        }
        (i, j) = (ai + len, bj + len);
    }
    out
}

fn sha_of(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

/// TOML for a string: a multi-line literal string when the text allows one, else a basic string with escapes.
fn toml_str(s: &str) -> String {
    let literal_ok = s.contains('\n')
        && !s.contains("''")
        && !s.ends_with('\'')
        && s.chars().all(|c| c == '\n' || c == '\t' || !c.is_control());
    if literal_ok {
        return format!("'''\n{s}'''");
    }
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One anchor and its spans, as the converter writes it.
struct Out {
    file: String,
    line: usize,
    lines: usize,
    sha256: String,
    spans: Vec<(usize, usize, String)>,
}

/// Converts a patch into an edit file. New files are written under `add_dir`, a directory beside the edit file: each
/// `[[add]]` names its source as `<add_dir's last name>/<path>`, relative to the edit file's directory. `title` becomes
/// the first comment line.
pub fn from_patch(patch: &str, upstream: Option<&str>, add_dir: Option<&Path>, title: &str) -> Result<String> {
    let mut outs: Vec<Out> = Vec::new();
    let mut adds: Vec<(String, String, String)> = Vec::new();
    for f in parse_patch(patch)? {
        if f.new_file {
            let content: Vec<u8> = f
                .hunks
                .iter()
                .flat_map(|h| h.lines.iter().filter(|(k, _)| *k == b'+').flat_map(|(_, b)| b.clone()))
                .collect();
            let dir = add_dir.context("the patch adds a file: give --add-dir")?;
            let rel = dir.join(&f.path);
            if let Some(d) = rel.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(&rel, &content).with_context(|| format!("writing {}", rel.display()))?;
            let last = dir.file_name().context("--add-dir needs a last name, the directory beside the edit file")?;
            adds.push((f.path.clone(), format!("{}/{}", last.to_string_lossy(), f.path), sha256_hex(&content)));
            continue;
        }
        for h in &f.hunks {
            let mut old_line = h.old_start;
            let mut k = 0;
            while k < h.lines.len() {
                if h.lines[k].0 == b' ' {
                    old_line += 1;
                    k += 1;
                    continue;
                }
                // One block: the removed and added lines between two context lines.
                let first_old = old_line;
                let (mut removed, mut added) = (Vec::new(), Vec::new());
                while k < h.lines.len() && h.lines[k].0 != b' ' {
                    match h.lines[k].0 {
                        b'-' => {
                            removed.extend_from_slice(&h.lines[k].1);
                            old_line += 1;
                        }
                        _ => added.extend_from_slice(&h.lines[k].1),
                    }
                    k += 1;
                }
                let n_removed = old_line - first_old;
                let (line, lines, anchor, at_end) = if n_removed > 0 {
                    (first_old, n_removed, removed.clone(), false)
                } else if let Some((_, next)) = h.lines.get(k) {
                    (first_old, 1, next.clone(), false)
                } else if let Some(prev) = h.lines[..k].iter().rev().find(|(kind, _)| *kind != b'+') {
                    (first_old - 1, 1, prev.1.clone(), true)
                } else {
                    bail!("{}: an insertion with no line to anchor it", f.path);
                };
                if line == 0 {
                    bail!("{}: an insertion before line 1 of an empty file", f.path);
                }
                let anchor_s = String::from_utf8(anchor.clone()).with_context(|| format!("{}: not UTF-8", f.path))?;
                let added_s = String::from_utf8(added).with_context(|| format!("{}: not UTF-8", f.path))?;
                let sp = if n_removed > 0 {
                    let removed_s = String::from_utf8(removed).expect("checked above");
                    spans(&removed_s, &added_s)
                } else if at_end {
                    vec![(anchor_s.len(), anchor_s.len(), added_s)]
                } else {
                    vec![(0, 0, added_s)]
                };
                // Insertions next to one anchor share it with the edit already there.
                match outs.last_mut() {
                    Some(o) if o.file == f.path && o.line == line && o.lines == lines => o.spans.extend(sp),
                    _ => outs.push(Out { file: f.path.clone(), line, lines, sha256: sha_of(&anchor), spans: sp }),
                }
            }
        }
    }
    let mut t = String::new();
    t.push_str(&format!("# {title}\n"));
    t.push_str(
        "# Span edits (docs/span-edits.md): our text only. Each anchor is a range of upstream lines found by line\n",
    );
    t.push_str("# number and checked by the sha256 of its bytes; the spans replace bytes inside it.\n");
    t.push_str(&format!("format = \"{FORMAT}\"\n"));
    if let Some(u) = upstream {
        t.push_str(&format!("upstream = {}\n", toml_str(u)));
    }
    for o in &outs {
        t.push_str(&format!(
            "\n[[edit]]\nfile = {}\nline = {}\nlines = {}\nsha256 = \"{}\"\n",
            toml_str(&o.file),
            o.line,
            o.lines,
            o.sha256
        ));
        for (s, e, text) in &o.spans {
            t.push_str(&format!("[[edit.span]]\nstart = {s}\nend = {e}\ntext = {}\n", toml_str(text)));
        }
    }
    for (file, from, sha) in &adds {
        t.push_str(&format!("\n[[add]]\nfile = {}\nfrom = {}\nsha256 = \"{sha}\"\n", toml_str(file), toml_str(from)));
    }
    parse(&t).context("the converted edit file does not parse (a bug in the converter)")?;
    Ok(t)
}

/// The `[[check]]` entries for an edit file made from a patch: the sha256 of each file it touches, in the tree
/// `before` (as it stands before the edit file) and after the edit file is applied to it in memory. Adds are read
/// relative to `dir`.
pub fn checks_for(edits: &str, before: &Path, dir: &Path) -> Result<String> {
    let f = parse(edits)?;
    let mut tree = Tree::new(before);
    let mut files: Vec<String> = Vec::new();
    for x in f.edit.iter().map(|e| &e.file).chain(f.add.iter().map(|a| &a.file)) {
        if !files.contains(x) {
            files.push(x.clone());
        }
    }
    let befores: Vec<Option<String>> =
        files.iter().map(|x| tree.get(x).map(|b| b.map(|b| sha256_hex(&b)))).collect::<Result<_>>()?;
    apply(&mut tree, &f, dir, "the converted edit file")?;
    let after = tree.hashes();
    let mut t = String::new();
    for (x, b) in files.iter().zip(befores) {
        t.push_str(&format!("\n[[check]]\nfile = {}\n", toml_str(x)));
        if let Some(b) = b {
            t.push_str(&format!("before = \"{b}\"\n"));
        }
        t.push_str(&format!("after = \"{}\"\n", after.get(x).context("a touched file has no result")?));
    }
    Ok(t)
}

/// `from-patch`: the edit file on stdout; the subject of a `git format-patch` file is its title. The title does not
/// name the patch: the edit file ships where the patch may not (docs/span-edits.md), so it describes the change only.
/// With `before`, the edit file also holds the `[[check]]` of each file it touches (checks_for).
pub fn cmd_from_patch(
    patch: &Path,
    upstream: Option<&str>,
    add_dir: Option<&Path>,
    before: Option<&Path>,
) -> Result<String> {
    let text = std::fs::read_to_string(patch).with_context(|| format!("reading {}", patch.display()))?;
    // The Subject header, with its folded continuation lines and without its "[PATCH n/m]" tag.
    let mut subject = String::new();
    let mut lines = text.lines().skip_while(|l| !l.starts_with("Subject: "));
    if let Some(first) = lines.next() {
        subject.push_str(&first["Subject: ".len()..]);
        for l in lines.take_while(|l| l.starts_with(' ') || l.starts_with('\t')) {
            subject.push(' ');
            subject.push_str(l.trim());
        }
    }
    if subject.starts_with("[PATCH") {
        subject = subject.split_once("] ").map(|(_, s)| s.to_string()).unwrap_or(subject);
    }
    let title = if subject.is_empty() { "Span edits".to_string() } else { subject };
    let mut t = from_patch(&text, upstream, add_dir, &title)?;
    if let Some(b) = before {
        let checks = checks_for(&t, b, Path::new("."))?;
        let at = t.find("\n[[").unwrap_or(t.len());
        t.insert_str(at, &checks);
        parse(&t).context("the edit file with its checks does not parse (a bug in the converter)")?;
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree_with(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf) {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().to_path_buf();
        for (f, c) in files {
            let path = p.join(f);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, c).unwrap();
        }
        (t, p)
    }

    const UP: &str = "import os\nA = 1\nB = os.path.join(R, \"models\")\nC = \"cuda\"";

    const PATCH: &str = "From 0 Mon Sep 17 00:00:00 2001\nSubject: [PATCH] config: env overrides\n\n---\n\
diff --git a/pkg/config.py b/pkg/config.py\nindex 1..2 100644\n--- a/pkg/config.py\n+++ b/pkg/config.py\n\
@@ -1,4 +1,5 @@ import os\n import os\n A = 1\n\
-B = os.path.join(R, \"models\")\n-C = \"cuda\"\n\\ No newline at end of file\n\
+# ours: a comment\n+B = os.environ.get(\"MODEL_DIR\", os.path.join(R, \"models\"))\n+C = os.environ.get(\"DEV\", \"cpu\")\n\
diff --git a/pkg/new.py b/pkg/new.py\nnew file mode 100644\nindex 0000000..3\n--- /dev/null\n+++ b/pkg/new.py\n\
@@ -0,0 +1,2 @@\n+def f():\n+    return 1\n-- \n2.43.0\n\n";

    const PATCHED: &str = "import os\nA = 1\n# ours: a comment\nB = os.environ.get(\"MODEL_DIR\", os.path.join(R, \"models\"))\nC = os.environ.get(\"DEV\", \"cpu\")\n";

    #[test]
    fn a_patch_converts_to_edits_that_give_the_same_bytes_and_hold_no_upstream_line() {
        let (_t, root) = tree_with(&[("pkg/config.py", UP)]);
        let edits_dir = tempfile::tempdir().unwrap();
        // New files go under add_dir, beside the edit file, which names them `files/<path>`.
        let add = edits_dir.path().join("files");
        let toml = from_patch(PATCH, Some("o/r@abc"), Some(&add), "config: env overrides").unwrap();
        assert!(!toml.contains("os.path.join(R, \"models\")\n"), "no upstream line in the edit file:\n{toml}");
        for l in UP.lines() {
            assert!(!toml.lines().any(|t| t.trim() == l.trim()), "upstream line {l:?} in:\n{toml}");
        }
        let f = parse(&toml).unwrap();
        let mut tree = Tree::new(&root);
        apply(&mut tree, &f, edits_dir.path(), "t").unwrap();
        tree.write().unwrap();
        assert_eq!(std::fs::read_to_string(root.join("pkg/config.py")).unwrap(), PATCHED);
        assert_eq!(std::fs::read_to_string(root.join("pkg/new.py")).unwrap(), "def f():\n    return 1\n");

        // Applied again, the anchors no longer hash as expected: nothing is written.
        let mut again = Tree::new(&root);
        let err = apply(&mut again, &f, edits_dir.path(), "t").unwrap_err().to_string();
        assert!(err.contains("expected") && err.contains("pkg/config.py"), "{err}");
        assert!(again.changed.is_empty());
    }

    #[test]
    fn a_changed_upstream_fails_loudly_and_nothing_is_written() {
        let (_t, root) = tree_with(&[("pkg/config.py", UP), ("pkg/other.py", "x = 1\n")]);
        let toml = format!(
            "format = \"{FORMAT}\"\n[[edit]]\nfile = \"pkg/other.py\"\nline = 1\nlines = 1\nsha256 = \"{}\"\n\
             [[edit.span]]\nstart = 4\nend = 5\ntext = \"2\"\n\
             [[edit]]\nfile = \"pkg/config.py\"\nline = 2\nlines = 1\nsha256 = \"{}\"\n[[edit.span]]\nstart = 4\nend = 5\ntext = \"9\"\n",
            sha256_hex(b"x = 1\n"),
            sha256_hex(b"A = 1\n"),
        );
        let f = parse(&toml).unwrap();
        // The pinned upstream: both apply.
        let mut ok = Tree::new(&root);
        apply(&mut ok, &f, &root, "t").unwrap();
        assert_eq!(ok.changed["pkg/config.py"], b"import os\nA = 9\nB = os.path.join(R, \"models\")\nC = \"cuda\"");
        // Another upstream commit changed line 2: the edit file fails, and pkg/other.py is not written either.
        std::fs::write(root.join("pkg/config.py"), UP.replace("A = 1", "A = 2")).unwrap();
        let v = cmd_apply(&root, &[write_tmp(&toml)], false);
        let err = format!("{:#}", v.unwrap_err());
        assert!(err.contains("pkg/config.py lines 2-2") && err.contains(&sha256_hex(b"A = 2\n")), "{err}");
        assert_eq!(std::fs::read_to_string(root.join("pkg/other.py")).unwrap(), "x = 1\n");
        // An anchor past the end, a span outside its anchor, overlapping spans, an unknown key: all refused.
        let past = toml.replace("line = 2\n", "line = 9\n");
        assert!(apply(&mut Tree::new(&root), &parse(&past).unwrap(), &root, "t").is_err());
        let wide = toml.replace("start = 4\nend = 5\ntext = \"2\"", "start = 4\nend = 50\ntext = \"2\"");
        assert!(apply(&mut Tree::new(&root), &parse(&wide).unwrap(), &root, "t").is_err());
        assert!(parse(&toml.replace("lines = 1\n", "lines = 1\ntext = \"x\"\n")).is_err());
        assert!(parse(&toml.replace(FORMAT, "synaptext-span-edits@9")).is_err());
        assert!(parse(&toml.replace("pkg/other.py", "../other.py")).is_err());
    }

    fn write_tmp(text: &str) -> PathBuf {
        let d = tempfile::tempdir().unwrap().keep();
        let p = d.join("e.toml");
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn checks_hold_whole_files_before_and_after() {
        let (_t, root) = tree_with(&[("a.txt", "one\ntwo\n")]);
        let base = format!(
            "format = \"{FORMAT}\"\n[[check]]\nfile = \"a.txt\"\nbefore = \"{}\"\nafter = \"{}\"\n\
             [[edit]]\nfile = \"a.txt\"\nline = 2\nlines = 1\nsha256 = \"{}\"\n[[edit.span]]\nstart = 3\nend = 3\ntext = \"!\"\n",
            sha256_hex(b"one\ntwo\n"),
            sha256_hex(b"one\ntwo!\n"),
            sha256_hex(b"two\n")
        );
        apply(&mut Tree::new(&root), &parse(&base).unwrap(), &root, "t").unwrap();
        let wrong_after = base.replace(&sha256_hex(b"one\ntwo!\n"), &sha256_hex(b"x"));
        let e = apply(&mut Tree::new(&root), &parse(&wrong_after).unwrap(), &root, "t").unwrap_err().to_string();
        assert!(e.contains("after the edits"), "{e}");
    }

    #[test]
    fn insertions_anchor_on_the_next_line_or_after_the_last_one() {
        let up = "a\nb\nc\n";
        let patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,3 +1,5 @@\n a\n+new one\n b\n c\n+at end\n";
        let (_t, root) = tree_with(&[("f", up)]);
        let toml = from_patch(patch, None, None, "t").unwrap();
        let mut tree = Tree::new(&root);
        apply(&mut tree, &parse(&toml).unwrap(), &root, "t").unwrap();
        assert_eq!(tree.changed["f"], b"a\nnew one\nb\nc\nat end\n");
    }

    #[test]
    fn clean_finds_an_upstream_line_in_a_span() {
        let (_t, up) = tree_with(&[("f.py", "def g():\n    return compute(x)\n")]);
        let ours = format!(
            "format = \"{FORMAT}\"\n[[edit]]\nfile = \"f.py\"\nline = 1\nlines = 1\nsha256 = \"{}\"\n\
             [[edit.span]]\nstart = 0\nend = 0\ntext = \"# ours\\n\"\n",
            sha256_hex(b"def g():\n")
        );
        let (v, ok) = cmd_clean(&up, &[write_tmp(&ours)]).unwrap();
        assert!(ok, "{v}");
        let copied = ours.replace("# ours\\n", "  return compute(x)\\n");
        let (v, ok) = cmd_clean(&up, &[write_tmp(&copied)]).unwrap();
        assert!(!ok);
        assert_eq!(v["findings"][0]["text_line"], 1);
        assert!(!v.to_string().contains("compute"), "findings never quote the text");
    }

    #[test]
    fn spans_keep_the_unchanged_text_out() {
        let sp = spans(
            "    if x in [\"a\", \"perceived_movies\"]: y = 1\n",
            "    if x in [\"a\", \"perceived_movie\"]: y = 1\n",
        );
        assert_eq!(sp.len(), 1);
        assert_eq!(sp[0].2, "");
        assert_eq!(sp[0].1 - sp[0].0, 1, "one byte removed: the s");
        assert!(toml_str("a\nb\n").starts_with("'''\n"));
        assert_eq!(toml_str("say \"hi\""), "\"say \\\"hi\\\"\"");
        assert_eq!(
            parse(&format!("format = \"{FORMAT}\"\nupstream = {}\n", toml_str("x''y\n"))).unwrap().upstream.unwrap(),
            "x''y\n"
        );
    }

    #[test]
    fn checks_from_the_tree_before_hold_the_result() {
        let up = "a\nb\n";
        let patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n";
        let (_t, root) = tree_with(&[("f", up)]);
        let edits = from_patch(patch, None, None, "t").unwrap();
        let checks = checks_for(&edits, &root, &root).unwrap();
        assert!(checks.contains(&sha256_hex(b"a\nb\n")) && checks.contains(&sha256_hex(b"a\nc\n")), "{checks}");
        let at = edits.find("\n[[").unwrap();
        let full = format!("{}{checks}{}", &edits[..at], &edits[at..]);
        let f = parse(&full).unwrap();
        assert_eq!(f.check.len(), 1);
        let mut tree = Tree::new(&root);
        apply(&mut tree, &f, &root, "t").unwrap();
        assert_eq!(tree.changed["f"], b"a\nc\n");
        assert!(std::fs::read(root.join("f")).unwrap() == up.as_bytes(), "checks_for writes nothing");
    }

    #[test]
    fn the_title_is_the_whole_subject_without_its_tag() {
        let dir = tempfile::tempdir().unwrap().keep();
        let p = dir.join("0001-x.patch");
        let patch = "From 0 Mon Sep 17 00:00:00 2001\nSubject: [PATCH 1/5] config: CPU by default, env overrides for\n device and output dirs\n\n---\ndiff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n-- \n2.40\n";
        std::fs::write(&p, patch).unwrap();
        let t = cmd_from_patch(&p, None, None, None).unwrap();
        assert!(t.starts_with("# config: CPU by default, env overrides for device and output dirs\n"), "{t}");
        assert!(!t.contains("0001-x") && !t.contains(".patch"), "the edit file names the patch: {t}");
    }

    #[test]
    fn clean_fails_when_the_upstream_lacks_an_edited_file() {
        let (_t, up) = tree_with(&[("other", "x\n")]);
        let dir = tempfile::tempdir().unwrap().keep();
        let ef = dir.join("e.toml");
        let edits = from_patch("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n", None, None, "t").unwrap();
        std::fs::write(&ef, edits).unwrap();
        let err = cmd_clean(&up, &[ef]).unwrap_err().to_string();
        assert!(err.contains("which the upstream checkout does not have"), "{err}");
    }

    #[test]
    fn paths_are_canonical_so_one_file_has_one_spelling() {
        for bad in ["a//b", "a/./b", "a/", "/a", "./a", "a/../b", "..", "", "a\\b"] {
            assert!(tree_path(bad).is_err(), "{bad:?}");
        }
        assert!(tree_path("decoding/utils_ridge/ridge.py").is_ok());
        let one = "format = \"synaptext-span-edits@1\"\n[[check]]\nfile = \"decoding//config.py\"\n";
        assert!(parse(one).unwrap_err().to_string().contains("canonical"));
    }

    #[test]
    fn an_add_source_stays_in_the_directory_above_the_edit_files() {
        for bad in ["/etc/passwd", "../../x", "x/../../y", "../", "./x", "a//b", "../.."] {
            assert!(add_source_rel(bad).is_err(), "{bad:?}");
        }
        assert_eq!(add_source_rel("../ridge_torch.py").unwrap(), (true, "ridge_torch.py"));
        assert_eq!(add_source_rel("files/a.py").unwrap(), (false, "files/a.py"));
        let t = "format = \"synaptext-span-edits@1\"\n[[add]]\nfile = \"x\"\nfrom = \"/etc/hostname\"\n";
        assert!(parse(t).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn nothing_is_written_through_a_symlink_in_the_tree() {
        let (_t, root) = tree_with(&[("real/f", "a\n")]);
        let (_o, outside) = tree_with(&[("f", "a\n")]);
        std::os::unix::fs::symlink(&outside, root.join("linked")).unwrap();
        let mut tree = Tree::new(&root);
        tree.changed.insert("linked/f".into(), b"b\n".to_vec());
        let err = tree.write().unwrap_err().to_string();
        assert!(err.contains("is a symbolic link"), "{err}");
        assert_eq!(std::fs::read(outside.join("f")).unwrap(), b"a\n");
        // A symlinked file is refused too, and the check comes before any write.
        std::os::unix::fs::symlink(outside.join("f"), root.join("real/g")).unwrap();
        let mut tree = Tree::new(&root);
        tree.changed.insert("real/f".into(), b"c\n".to_vec());
        tree.changed.insert("real/g".into(), b"c\n".to_vec());
        assert!(tree.write().is_err());
        assert_eq!(std::fs::read(root.join("real/f")).unwrap(), b"a\n");
        assert_eq!(std::fs::read(outside.join("f")).unwrap(), b"a\n");
    }

    #[test]
    fn a_series_lists_edit_files_in_order() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("series"), "# comment\n0001.toml\n\n0002.toml\n").unwrap();
        let got = expand(&[d.path().join("series")]).unwrap();
        assert_eq!(got, vec![d.path().join("0001.toml"), d.path().join("0002.toml")]);
    }
}
