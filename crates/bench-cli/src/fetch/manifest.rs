//! Dataset manifests: one TSV per dataset at $SYNAPTEXT_DATA/_manifests/<dataset>.tsv.
//! Owner: teammate R1 (format and writer). `status` is the stable read API used by other modules.
//!
//! Format: a header line, then one row per listed remote file, sorted by path, tab-separated:
//!
//! | column | meaning |
//! |---|---|
//! | `path`   | dataset-relative path (passed `paths::safe_relative`) |
//! | `bytes`  | size on disk when last checked (0 if missing) |
//! | `mtime`  | modification time on disk, `<seconds>.<nanoseconds>` (0 if missing) |
//! | `algo`   | strongest check the remote listing allows: `sha256`, `md5` or `size` |
//! | `hash`   | hex digest of the file on disk for `sha256`/`md5`, `-` when not computed |
//! | `status` | `ok`, `missing`, `size_mismatch`, `hash_mismatch` or `error` |
//! | `url`    | download URL (never carries credentials) |
//!
//! A row that is `ok` and whose `bytes` and `mtime` still match the file on disk is trusted without
//! re-hashing (`reusable`), unless `synaptext fetch --rehash` is given.
//!
//! A row with algo `size` is verified by size only: the source lists no checksum, so its content was never
//! checked. `status` counts these rows (`size_only`); `synaptext list` and the data gate of `synaptext run` warn
//! about them, and `synaptext fetch` never resumes such a file.

use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub const HEADER: &str = "path\tbytes\tmtime\talgo\thash\tstatus\turl";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algo {
    Sha256,
    Md5,
    Size,
}

impl Algo {
    pub fn as_str(self) -> &'static str {
        match self {
            Algo::Sha256 => "sha256",
            Algo::Md5 => "md5",
            Algo::Size => "size",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "sha256" => Some(Algo::Sha256),
            "md5" => Some(Algo::Md5),
            "size" => Some(Algo::Size),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Missing,
    SizeMismatch,
    HashMismatch,
    Error,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Missing => "missing",
            Status::SizeMismatch => "size_mismatch",
            Status::HashMismatch => "hash_mismatch",
            Status::Error => "error",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ok" => Some(Status::Ok),
            "missing" => Some(Status::Missing),
            "size_mismatch" => Some(Status::SizeMismatch),
            "hash_mismatch" => Some(Status::HashMismatch),
            "error" => Some(Status::Error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub path: String,
    pub bytes: u64,
    pub mtime: String,
    pub algo: Algo,
    pub hash: String,
    pub status: Status,
    pub url: String,
}

/// Parses a manifest. Rows keyed by path (so iteration is path order).
pub fn parse(text: &str) -> Result<BTreeMap<String, Row>> {
    let mut lines = text.lines();
    match lines.next() {
        Some(h) if h == HEADER => {}
        Some(h) => bail!("unexpected manifest header {h:?} (want {HEADER:?})"),
        None => return Ok(BTreeMap::new()),
    }
    let mut rows = BTreeMap::new();
    for (i, line) in lines.enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        let at = || format!("manifest line {}", i + 2);
        if f.len() != 7 {
            bail!("{}: {} fields, want 7", at(), f.len());
        }
        let row = Row {
            path: f[0].to_string(),
            bytes: f[1].parse().with_context(at)?,
            mtime: f[2].to_string(),
            algo: Algo::parse(f[3]).with_context(|| format!("{}: bad algo {:?}", at(), f[3]))?,
            hash: f[4].to_string(),
            status: Status::parse(f[5]).with_context(|| format!("{}: bad status {:?}", at(), f[5]))?,
            url: f[6].to_string(),
        };
        if rows.insert(row.path.clone(), row).is_some() {
            bail!("{}: duplicate path {:?}", at(), f[0]);
        }
    }
    Ok(rows)
}

/// Reads a manifest; a missing file is an empty manifest.
pub fn read(path: &Path) -> Result<BTreeMap<String, Row>> {
    match std::fs::read_to_string(path) {
        Ok(t) => parse(&t).with_context(|| format!("reading {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

pub fn render(rows: &BTreeMap<String, Row>) -> Result<String> {
    let mut out = String::with_capacity(64 + rows.len() * 160);
    out.push_str(HEADER);
    out.push('\n');
    for r in rows.values() {
        let bytes = r.bytes.to_string();
        let fields = [r.path.as_str(), &bytes, &r.mtime, r.algo.as_str(), &r.hash, r.status.as_str(), &r.url];
        if let Some(bad) = fields.iter().find(|f| f.is_empty() || f.contains(['\t', '\n', '\r'])) {
            bail!("manifest field {bad:?} of {:?} is empty or contains a tab or newline", r.path);
        }
        out.push_str(&fields.join("\t"));
        out.push('\n');
    }
    Ok(out)
}

/// Writes the manifest atomically: a temporary file in the same directory, fsync, then rename.
pub fn write(path: &Path, rows: &BTreeMap<String, Row>) -> Result<()> {
    let text = render(rows)?;
    let dir = path.parent().context("manifest path has no parent")?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let name = path.file_name().context("manifest path has no file name")?.to_string_lossy();
    let tmp = dir.join(format!(".{name}.tmp.{}", std::process::id()));
    let res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res.with_context(|| format!("writing {}", path.display()))
}

/// The re-hash cache rule: an earlier `ok` row for the same file can be trusted without hashing again when
/// the size and mtime on disk are unchanged and it was checked with the same algorithm against the same
/// expected digest.
pub fn reusable(old: Option<&Row>, bytes: u64, mtime: &str, algo: Algo, expected_hash: Option<&str>) -> bool {
    let Some(r) = old else { return false };
    r.status == Status::Ok
        && r.bytes == bytes
        && r.mtime == mtime
        && r.algo == algo
        && match expected_hash {
            Some(h) => r.hash.eq_ignore_ascii_case(h),
            None => true,
        }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ManifestStatus {
    pub exists: bool,
    pub total: usize,
    pub ok: usize,
    /// Rows that are `ok` with algo `size`: verified by size only, not by content.
    pub size_only: usize,
}

impl ManifestStatus {
    pub fn complete(&self) -> bool {
        self.exists && self.total > 0 && self.ok == self.total
    }
}

/// Counts rows and rows with status `ok` in the dataset's manifest. Missing manifest -> `exists: false`.
pub fn status(paths: &Paths, dataset: &str) -> Result<ManifestStatus> {
    let p = paths.manifest(dataset)?;
    if !p.exists() {
        return Ok(ManifestStatus::default());
    }
    let text = std::fs::read_to_string(&p)?;
    let mut st = ManifestStatus { exists: true, ..Default::default() };
    for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        st.total += 1;
        let f: Vec<&str> = line.split('\t').collect();
        if f.get(5) == Some(&"ok") {
            st.ok += 1;
            if f.get(3) == Some(&"size") {
                st.size_only += 1;
            }
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(path: &str, status: Status) -> Row {
        Row {
            path: path.into(),
            bytes: 11,
            mtime: "1733270400.123456789".into(),
            algo: Algo::Md5,
            hash: "5eb63bbbe01eeed093cb22bb8f5acdc3".into(),
            status,
            url: "https://example.org/a%20b".into(),
        }
    }

    #[test]
    fn round_trip_sorted_and_status_counts() {
        let t = tempfile::tempdir().unwrap();
        let paths = Paths::for_tests(t.path().join("repo"), t.path().to_path_buf());
        let mut rows = BTreeMap::new();
        for (p, s) in [("z/last.bin", Status::Missing), ("a b/first.mat", Status::Ok), ("m.txt", Status::HashMismatch)]
        {
            rows.insert(p.to_string(), row(p, s));
        }
        let mp = paths.manifest("demo").unwrap();
        write(&mp, &rows).unwrap();
        let text = std::fs::read_to_string(&mp).unwrap();
        let order: Vec<&str> = text.lines().skip(1).map(|l| l.split('\t').next().unwrap()).collect();
        assert_eq!(order, ["a b/first.mat", "m.txt", "z/last.bin"]);
        assert_eq!(text.lines().next().unwrap(), HEADER);
        assert_eq!(read(&mp).unwrap(), rows);
        let st = status(&paths, "demo").unwrap();
        assert_eq!(st, ManifestStatus { exists: true, total: 3, ok: 1, size_only: 0 });
        assert!(!st.complete());
        // No temporary file is left behind.
        let left: Vec<_> = std::fs::read_dir(mp.parent().unwrap()).unwrap().collect();
        assert_eq!(left.len(), 1);
        assert_eq!(status(&paths, "absent").unwrap(), ManifestStatus::default());
        assert!(read(&t.path().join("nope.tsv")).unwrap().is_empty());
    }

    #[test]
    fn rejects_bad_rows() {
        assert!(parse("path\tbytes\n").is_err());
        assert!(parse(&format!("{HEADER}\na\t1\t0\tmd5\t-\tfine\tu\n")).is_err());
        assert!(parse(&format!("{HEADER}\na\t1\t0\tmd5\t-\tok\n")).is_err());
        let mut rows = BTreeMap::new();
        rows.insert("a\tb".to_string(), row("a\tb", Status::Ok));
        assert!(render(&rows).is_err());
    }

    #[test]
    fn rehash_cache_rule() {
        let r = row("a", Status::Ok);
        let h = r.hash.clone();
        assert!(reusable(Some(&r), 11, &r.mtime, Algo::Md5, Some(&h.to_uppercase())));
        assert!(!reusable(None, 11, &r.mtime, Algo::Md5, Some(&h)));
        assert!(!reusable(Some(&r), 12, &r.mtime, Algo::Md5, Some(&h)), "size changed");
        assert!(!reusable(Some(&r), 11, "1733270400.000000000", Algo::Md5, Some(&h)), "mtime changed");
        assert!(!reusable(Some(&r), 11, &r.mtime, Algo::Sha256, Some(&h)), "algorithm changed");
        assert!(
            !reusable(Some(&r), 11, &r.mtime, Algo::Md5, Some("00000000000000000000000000000000")),
            "remote changed"
        );
        let bad = row("a", Status::HashMismatch);
        assert!(!reusable(Some(&bad), 11, &bad.mtime, Algo::Md5, Some(&h)), "only ok rows are trusted");
    }
}
