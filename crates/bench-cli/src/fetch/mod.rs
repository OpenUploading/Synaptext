//! `synaptext fetch`: list remote files, download with resume, verify size and checksum, write the manifest.
//!
//! Owner: teammate R1. Contract with the rest of the crate:
//!   * `cmd` implements the subcommand (see `FetchArgs`).
//!   * `manifest::status` is used by `synaptext run` (data gate) and `synaptext list`.
//!   * Manifests are written to `Paths::manifest(dataset)` ($SYNAPTEXT_DATA/_manifests/<dataset>.tsv), never
//!     inside a dataset directory. Downloads go only under $SYNAPTEXT_ROOT; a dataset directory that resolves
//!     elsewhere (a read-only symlink to another project's copy) can only be verified, never written.
//!   * Every remote path passes `paths::safe_relative` before it is joined under the dataset directory.
//!
//! Flow: list every source (sources.rs) -> check the files already on disk, reusing earlier `ok` manifest
//! rows whose size and mtime are unchanged -> write the manifest -> token and disk gates -> download the
//! missing or bad files in parallel (download.rs), rewriting the manifest after each one.
//!
//! With `--dest`, files go to that directory and the manifest to `_manifests/<dataset>@<dest>.tsv`, so a
//! test download never touches the dataset's real manifest. With `--include`, only matching files are
//! downloaded and reported; the manifest still covers every listed file (files outside the selection are
//! checked on disk, never downloaded), so `manifest::status` never calls a partial download complete.

mod download;
mod hashing;
pub mod manifest;
mod net;
mod sources;

use crate::config::{Config, Dataset};
use crate::paths::{resolves_under, safe_relative, Paths};
use crate::sys;
use anyhow::{bail, Context, Result};
use download::{bad_path, part_path, DiskFloor};
use manifest::{Algo, Row, Status};
use regex::Regex;
use sources::RemoteFile;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub struct FetchArgs {
    pub dataset: String,
    pub verify_only: bool,
    pub dry_run: bool,
    pub include: Option<String>,
    pub dest: Option<PathBuf>,
    pub jobs: Option<usize>,
    pub rehash: bool,
}

use crate::config::GIB;

/// Decimal units, as the dataset SPECs quote sizes.
pub fn human(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1000.0 && i < UNITS.len() - 1 {
        v /= 1000.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.2} {}", UNITS[i])
    }
}

/// Decimal and binary, for free space (df -h shows GiB) and the disk floor (min_free_gb is in GiB).
fn both(b: u64) -> String {
    format!("{} = {:.1} GiB", human(b), b as f64 / GIB as f64)
}

/// mtime as `<seconds>.<nanoseconds>`, the manifest's format.
pub fn mtime_of(m: &std::fs::Metadata) -> String {
    use std::os::unix::fs::MetadataExt;
    format!("{}.{:09}", m.mtime(), m.mtime_nsec())
}

fn len_of(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| m.len())
}

/// Runs `f` over `items` on up to `jobs` threads; results keep the input order.
fn par_map<T: Sync, R: Send>(jobs: usize, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<R>>> = Mutex::new(items.iter().map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, items.len().max(1)) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() {
                    break;
                }
                let r = f(&items[i]);
                out.lock().unwrap()[i] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|r| r.expect("worker finished")).collect()
}

fn line(status: &str, path: &str, detail: &str) {
    println!("{status:<13} {path}  {detail}");
}

// --------------------------------------------------------------------------------------- destination

struct Target {
    dir: PathBuf,
    manifest: PathBuf,
    /// The canonical manifest (read by `synaptext run` and `synaptext list`), as opposed to a `--dest` one.
    canonical: bool,
    writable: bool,
}

/// `/data/x/tmp/fetchtest` -> `data_x_tmp_fetchtest`.
fn sanitise(p: &Path) -> String {
    let s: String = p
        .to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || "-._".contains(c) { c } else { '_' })
        .collect();
    s.trim_matches('_').to_string()
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn target(paths: &Paths, ds: &Dataset, dest: Option<&Path>, root: &Path) -> Result<Target> {
    safe_relative(&ds.dest).with_context(|| format!("dataset {} dest", ds.name))?;
    let default_dir = paths.data()?.join(&ds.dest);
    let canonical = paths.manifest(&ds.name)?;
    let Some(d) = dest else {
        return Ok(Target {
            writable: resolves_under(&default_dir, root),
            dir: default_dir,
            manifest: canonical,
            canonical: true,
        });
    };
    let d = if d.is_absolute() { d.to_path_buf() } else { std::env::current_dir()?.join(d) };
    if !resolves_under(&d, root) {
        bail!("--dest {} does not resolve under $SYNAPTEXT_ROOT ({})", d.display(), root.display());
    }
    if same_dir(&d, &default_dir) {
        return Ok(Target { dir: d, manifest: canonical, canonical: true, writable: true });
    }
    let manifest = canonical.with_file_name(format!("{}@{}.tsv", ds.name, sanitise(&d)));
    Ok(Target { dir: d, manifest, canonical: false, writable: true })
}

/// Non-blocking exclusive lock next to the manifest: two fetches of one dataset would fight over files.
fn try_lock(manifest: &Path) -> Result<File> {
    use std::os::unix::io::AsRawFd;
    let dir = manifest.parent().context("manifest path has no parent")?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let name = manifest.file_name().context("manifest path has no file name")?.to_string_lossy();
    let lock = dir.join(format!(".{name}.lock"));
    let f = File::options().create(true).truncate(false).write(true).open(&lock)?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        bail!("another `synaptext fetch` holds {}; wait for it to finish", lock.display());
    }
    Ok(f)
}

// ---------------------------------------------------------------------------------- checks on disk

#[derive(Debug, Clone, Copy, PartialEq)]
enum How {
    NotOnDisk,
    SizeOnly,
    Cached,
    Hashed,
    Downloaded,
    Failed,
}

struct Checked {
    row: Row,
    how: How,
    note: String,
}

/// Checks the file at its final name against the listing: size, then digest (unless an earlier `ok` row
/// with the same size and mtime can be reused). Read-only.
fn check(dir: &Path, f: &RemoteFile, old: Option<&Row>, rehash: bool) -> Checked {
    let dest = dir.join(&f.path);
    let algo = f.algo();
    let mut row = Row {
        path: f.path.clone(),
        bytes: 0,
        mtime: "0".into(),
        algo,
        hash: "-".into(),
        status: Status::Missing,
        url: f.url.clone(),
    };
    let meta = match std::fs::metadata(&dest) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Checked { row, how: How::NotOnDisk, note: String::new() }
        }
        Err(e) => {
            row.status = Status::Error;
            return Checked { row, how: How::Failed, note: format!("stat: {e}") };
        }
    };
    if !meta.is_file() {
        row.status = Status::Error;
        return Checked { row, how: How::Failed, note: "not a regular file".into() };
    }
    row.bytes = meta.len();
    row.mtime = mtime_of(&meta);
    if let Some(sz) = f.size.filter(|&s| s != row.bytes) {
        row.status = Status::SizeMismatch;
        return Checked { row, how: How::SizeOnly, note: format!("expected {sz} bytes, found {}", meta.len()) };
    }
    if algo == Algo::Size {
        row.status = Status::Ok;
        return Checked { row, how: How::SizeOnly, note: String::new() };
    }
    let want = f.expected_hash().unwrap_or_default();
    if !rehash && manifest::reusable(old, row.bytes, &row.mtime, algo, Some(want)) {
        row.status = Status::Ok;
        row.hash = want.to_string();
        return Checked { row, how: How::Cached, note: String::new() };
    }
    match hashing::hash_file(&dest, algo) {
        Ok(Some(got)) => {
            let note =
                if got == want { String::new() } else { format!("expected {} {want}, got {got}", algo.as_str()) };
            row.status = if got == want { Status::Ok } else { Status::HashMismatch };
            row.hash = got;
            Checked { row, how: How::Hashed, note }
        }
        Ok(None) => unreachable!("hash_file returns a digest for sha256/md5"),
        Err(e) => {
            row.status = Status::Error;
            Checked { row, how: How::Failed, note: format!("{e:#}") }
        }
    }
}

fn describe_ok(c: &Checked) -> String {
    let what = match c.row.algo {
        Algo::Size => "size only".to_string(),
        a => a.as_str().to_string(),
    };
    let how = match c.how {
        How::Cached => " (manifest, unchanged since verified)",
        How::Hashed => " (hashed)",
        _ => "",
    };
    format!("{} {what}{how}", human(c.row.bytes))
}

/// Bytes still to transfer for a file that needs downloading, given what is on disk.
fn still_needed(dir: &Path, f: &RemoteFile, c: &Checked) -> u64 {
    let Some(sz) = f.size else { return 0 };
    if f.algo() == Algo::Size {
        return sz; // never resumed: fetched from 0
    }
    let dest = dir.join(&f.path);
    let part = len_of(&part_path(&dest));
    match c.row.status {
        Status::Missing => sz - part.filter(|&p| p <= sz).unwrap_or(0),
        Status::SizeMismatch if c.row.bytes < sz && part.is_none() => sz - c.row.bytes,
        _ => sz,
    }
}

// ---------------------------------------------------------------------------------------------- cmd

pub fn cmd(paths: &Paths, cfg: &Config, args: &FetchArgs) -> Result<()> {
    let ds = cfg.dataset(&args.dataset)?;
    if args.verify_only && args.dry_run {
        bail!("--verify-only and --dry-run exclude each other");
    }
    let include = args
        .include
        .as_deref()
        .map(|r| Regex::new(r).with_context(|| format!("bad --include regex {r:?}")))
        .transpose()?;
    let root = paths.root()?;
    let tgt = target(paths, ds, args.dest.as_deref(), &root)?;
    if !tgt.writable && !(args.verify_only || args.dry_run) {
        bail!(
            "{} resolves outside $SYNAPTEXT_ROOT ({}), probably a read-only link to another project's copy; \
             only --verify-only and --dry-run are allowed for it",
            tgt.dir.display(),
            root.display()
        );
    }
    let jobs = args.jobs.unwrap_or(cfg.bench.fetch.jobs).clamp(1, 16);
    let mode = if args.dry_run {
        "dry run"
    } else if args.verify_only {
        "verify only"
    } else {
        "fetch"
    };
    println!("synaptext fetch {} ({mode}) -> {}", ds.name, tgt.dir.display());
    println!("  {}", ds.description);

    let net = net::Net::new(&cfg.bench.fetch);
    let files = sources::list_dataset(&net, ds)?;
    let selected: Vec<bool> = files.iter().map(|f| include.as_ref().is_none_or(|r| r.is_match(&f.path))).collect();
    let n_sel = selected.iter().filter(|&&s| s).count();
    let total: u64 = files.iter().filter_map(|f| f.size).sum();
    let sel_bytes: u64 = files.iter().zip(&selected).filter(|(_, &s)| s).filter_map(|(f, _)| f.size).sum();
    println!(
        "listed {} files, {}{}",
        files.len(),
        human(total),
        if include.is_some() {
            format!("; --include selects {n_sel} files, {}", human(sel_bytes))
        } else {
            String::new()
        }
    );
    if n_sel == 0 {
        bail!("no listed file matches --include {:?}", args.include.as_deref().unwrap_or(""));
    }
    let floor = cfg.bench.disk.min_free_bytes();

    if args.dry_run {
        return dry_run(&tgt, &files, &selected, floor);
    }

    let _lock = try_lock(&tgt.manifest)?;
    let old = manifest::read(&tgt.manifest).unwrap_or_else(|e| {
        eprintln!("warning: ignoring the old manifest as a cache: {e:#}");
        BTreeMap::new()
    });

    // Phase 1: what is already on disk (read-only).
    let idx: Vec<usize> = (0..files.len()).collect();
    let checked: Vec<Checked> = par_map(jobs, &idx, |&i| {
        let f = &files[i];
        let c = check(&tgt.dir, f, old.get(&f.path), args.rehash && selected[i]);
        let final_now = args.verify_only || matches!(c.row.status, Status::Ok | Status::Error);
        if selected[i] && final_now {
            let detail = if c.row.status == Status::Ok { describe_ok(&c) } else { c.note.clone() };
            line(c.row.status.as_str(), &f.path, &detail);
        }
        c
    });
    let rows: Mutex<BTreeMap<String, Row>> =
        Mutex::new(checked.iter().map(|c| (c.row.path.clone(), c.row.clone())).collect());
    manifest::write(&tgt.manifest, &rows.lock().unwrap())?;

    let mut results: Vec<(How, Status, u64)> = checked.iter().map(|c| (c.how, c.row.status, 0)).collect();
    if !args.verify_only {
        let todo: Vec<usize> = (0..files.len())
            .filter(|&i| {
                selected[i]
                    && matches!(checked[i].row.status, Status::Missing | Status::SizeMismatch | Status::HashMismatch)
            })
            .collect();
        if !todo.is_empty() {
            let needed: u64 = todo.iter().map(|&i| still_needed(&tgt.dir, &files[i], &checked[i])).sum();
            gates(&tgt, &files, &todo, needed, floor)?;
            println!(
                "downloading {} files, {} still needed, {} parallel",
                todo.len(),
                human(needed),
                jobs.min(todo.len())
            );
            let free_fn = |p: &Path| sys::free_bytes(p);
            let disk = DiskFloor::new(&tgt.dir, floor, &free_fn);
            let done = par_map(jobs, &todo, |&i| {
                let (f, c) = (&files[i], &checked[i]);
                let out = fetch_one(&net, &tgt, &root, f, c, &disk);
                let mut map = rows.lock().unwrap();
                map.insert(f.path.clone(), out.0.clone());
                if let Err(e) = manifest::write(&tgt.manifest, &map) {
                    eprintln!("warning: {e:#}");
                }
                out
            });
            for (&i, (row, received)) in todo.iter().zip(done) {
                let how = if row.status == Status::Ok { How::Downloaded } else { How::Failed };
                results[i] = (how, row.status, received);
            }
            manifest::write(&tgt.manifest, &rows.lock().unwrap())?;
        }
    }
    summary(paths, ds, &tgt, &files, &selected, &results, include.is_some())
}

/// Token and disk gates, before any byte is downloaded.
fn gates(tgt: &Target, files: &[RemoteFile], todo: &[usize], needed: u64, floor: u64) -> Result<()> {
    let missing: Vec<&RemoteFile> = todo.iter().map(|&i| &files[i]).filter(|f| !f.credentials_set()).collect();
    if let Some(first) = missing.first() {
        let want = first.credentials_wanted();
        bail!(
            "{want} is not set, and {} of the files to download need it as a bearer token (Dryad: create an API \
             application on your account page and export its client id and secret, or a token minted with them). \
             Listing, --dry-run and --verify-only work without it",
            missing.iter().filter(|f| f.credentials_wanted() == want).count()
        );
    }
    let free = sys::free_bytes(&tgt.dir)?;
    println!(
        "disk: {} free on {}; {} still needed; floor {} (disk.min_free_gb){}",
        both(free),
        tgt.dir.display(),
        human(needed),
        both(floor),
        bad_copies(tgt, files)
    );
    if free.saturating_sub(needed) < floor {
        bail!(
            "refusing to download: {} still needed but only {} free on {}; that would leave {} \
             (below the {} floor in pipeline/bench.toml disk.min_free_gb)",
            human(needed),
            both(free),
            tgt.dir.display(),
            both(free.saturating_sub(needed)),
            both(floor)
        );
    }
    Ok(())
}

/// "; N .bad copies hold X ..." for the `.bad` files next to listed files (they stay on disk, for inspection,
/// and use space the floor already counts), or "" when there are none.
fn bad_copies(tgt: &Target, files: &[RemoteFile]) -> String {
    let (n, bytes) = files
        .iter()
        .filter_map(|f| std::fs::metadata(bad_path(&tgt.dir.join(&f.path))).ok())
        .fold((0, 0u64), |(n, b), m| (n + 1, b + m.len()));
    if n == 0 {
        return String::new();
    }
    format!("; {n} .bad copies hold {} (kept for inspection; delete them by hand)", human(bytes))
}

/// Moves a bad file out of the final name, downloads, prints the file's line. Returns (row, bytes received).
fn fetch_one(net: &net::Net, tgt: &Target, root: &Path, f: &RemoteFile, c: &Checked, disk: &DiskFloor) -> (Row, u64) {
    let dest = tgt.dir.join(&f.path);
    let fail = |msg: String| {
        line("error", &f.path, &msg);
        (Row { status: Status::Error, ..c.row.clone() }, 0)
    };
    if !resolves_under(&dest, root) {
        return fail(format!("{} resolves outside $SYNAPTEXT_ROOT; not writing there", dest.display()));
    }
    let part = part_path(&dest);
    // A short file is resumed only when a checksum will verify the result; a size-only file is fetched again.
    let short = f.size.is_some_and(|sz| c.row.bytes < sz) && f.algo() != Algo::Size;
    match c.row.status {
        Status::SizeMismatch if short && !part.exists() => {
            if let Err(e) = std::fs::rename(&dest, &part) {
                return fail(format!("moving the short file to {}: {e}", part.display()));
            }
            println!("{:<13} {}  {}; resuming it as .part", "size_mismatch", f.path, c.note);
        }
        Status::SizeMismatch | Status::HashMismatch => {
            let bad = bad_path(&dest);
            if let Err(e) = std::fs::rename(&dest, &bad) {
                return fail(format!("moving the bad file to {}: {e}", bad.display()));
            }
            println!(
                "{:<13} {}  {}; moved to {}, downloading again",
                c.row.status.as_str(),
                f.path,
                c.note,
                bad.display()
            );
        }
        _ => {}
    }
    let log = |s: String| println!("{s}");
    let out = download::download(net, f, &dest, disk, &log);
    let mut detail = if out.row.status == Status::Ok {
        let what = if out.row.algo == Algo::Size { "size only".to_string() } else { out.row.algo.as_str().to_string() };
        let mut d = format!("{} {what}, downloaded {}", human(out.row.bytes), human(out.received));
        if out.resumed_from > 0 {
            d.push_str(&format!(" (resumed at byte {} via Range, HTTP 206)", out.resumed_from));
        }
        d
    } else {
        String::new()
    };
    if !out.notes.is_empty() {
        if !detail.is_empty() {
            detail.push_str("; ");
        }
        detail.push_str(&out.notes.join("; "));
    }
    line(out.row.status.as_str(), &f.path, &detail);
    (out.row, out.received)
}

fn dry_run(tgt: &Target, files: &[RemoteFile], selected: &[bool], floor: u64) -> Result<()> {
    let old = manifest::read(&tgt.manifest).unwrap_or_default();
    let (mut n_present, mut b_present, mut n_fetch, mut b_fetch, mut b_resume, mut unknown) =
        (0, 0u64, 0, 0u64, 0u64, 0);
    for (f, _) in files.iter().zip(selected).filter(|(_, &s)| s) {
        let dest = tgt.dir.join(&f.path);
        let have = len_of(&dest);
        let part = len_of(&part_path(&dest));
        let sz = f.size;
        let algo = f.algo();
        let (state, need) = match (have, sz) {
            (Some(h), Some(s)) if h == s => {
                let verified = std::fs::metadata(&dest)
                    .map(|m| manifest::reusable(old.get(&f.path), h, &mtime_of(&m), algo, f.expected_hash()))
                    .unwrap_or(false);
                ((if verified { "present, verified earlier" } else { "present, to verify" }).to_string(), 0)
            }
            (Some(h), None) => (format!("present ({}), size not listed", human(h)), 0),
            (Some(h), Some(s)) if h < s && part.is_none() && algo != Algo::Size => {
                (format!("short ({} of {}), would resume", human(h), human(s)), s - h)
            }
            (Some(h), Some(s)) => (format!("wrong size ({h} vs {s}), would move to .bad and fetch"), s),
            (None, Some(s)) if algo == Algo::Size => ("fetch from 0 (size only: never resumed)".to_string(), s),
            (None, Some(s)) => match part.filter(|&p| p <= s) {
                Some(p) => (format!("resume from .part at {}", human(p)), s - p),
                None => ("fetch".to_string(), s),
            },
            (None, None) => {
                unknown += 1;
                ("fetch (size not listed)".to_string(), 0)
            }
        };
        if have.is_some() && need == 0 {
            n_present += 1;
            b_present += have.unwrap_or(0);
        } else {
            n_fetch += 1;
            b_fetch += need;
            b_resume += sz.unwrap_or(0).saturating_sub(need);
        }
        let size = sz.map_or("size ?".into(), human);
        line("plan", &f.path, &format!("{size} {}; {state}", algo.as_str()));
    }
    let n_sel = selected.iter().filter(|&&s| s).count();
    let total: u64 = files.iter().zip(selected).filter(|(_, &s)| s).filter_map(|(f, _)| f.size).sum();
    let by_algo = |a: Algo| files.iter().zip(selected).filter(|(f, &s)| s && f.algo() == a).count();
    println!(
        "plan: {n_sel} files, {} (sha256 {}, md5 {}, size only {}); present {n_present} ({}); to fetch {n_fetch}: {} \
         ({} already in .part or short files){}",
        human(total),
        by_algo(Algo::Sha256),
        by_algo(Algo::Md5),
        by_algo(Algo::Size),
        human(b_present),
        human(b_fetch),
        human(b_resume),
        if unknown > 0 { format!("; {unknown} files without a listed size") } else { String::new() }
    );
    let free = sys::free_bytes(&tgt.dir)?;
    let verdict = if free.saturating_sub(b_fetch) >= floor { "fits" } else { "WOULD BE REFUSED (disk floor)" };
    let after = if b_fetch <= free { both(free - b_fetch) } else { format!("short by {}", human(b_fetch - free)) };
    println!(
        "disk: {} free on {}; after fetching: {after}; floor {}: {verdict}",
        both(free),
        tgt.dir.display(),
        both(floor)
    );
    if !tgt.writable {
        println!("note: {} resolves outside $SYNAPTEXT_ROOT; only --verify-only would run", tgt.dir.display());
    }
    for note in credential_notes(files) {
        println!("note: {note}");
    }
    println!("manifest would be {} (dry run: nothing written)", tgt.manifest.display());
    Ok(())
}

/// The credentials the downloads need, and whether they are set, judged as `gates` judges them.
fn credential_notes(files: &[RemoteFile]) -> Vec<String> {
    let needed: BTreeMap<String, bool> =
        files.iter().filter(|f| f.token_env.is_some()).map(|f| (f.credentials_wanted(), f.credentials_set())).collect();
    needed
        .into_iter()
        .map(|(want, set)| {
            let state = if set { "set" } else { "NOT set, so a real fetch would stop before downloading" };
            format!("downloads need {want}: {state}")
        })
        .collect()
}

fn summary(
    paths: &Paths,
    ds: &Dataset,
    tgt: &Target,
    files: &[RemoteFile],
    selected: &[bool],
    results: &[(How, Status, u64)],
    has_include: bool,
) -> Result<()> {
    let sel: Vec<usize> = (0..files.len()).filter(|&i| selected[i]).collect();
    let count = |p: &dyn Fn(usize) -> bool| sel.iter().filter(|&&i| p(i)).count();
    let ok = |i: usize| results[i].1 == Status::Ok;
    let st = |s: Status| count(&|i| results[i].1 == s);
    let n_ok = st(Status::Ok);
    let bytes_ok: u64 = sel.iter().filter(|&&i| ok(i)).filter_map(|&i| files[i].size).sum();
    let received: u64 = sel.iter().map(|&i| results[i].2).sum();
    println!(
        "summary {}: {n_ok}/{} ok, {} (sha256 {}, md5 {}, size only {}; hashed {}, reused from manifest {}, downloaded {} = {})",
        ds.name,
        sel.len(),
        human(bytes_ok),
        count(&|i| ok(i) && files[i].algo() == Algo::Sha256),
        count(&|i| ok(i) && files[i].algo() == Algo::Md5),
        count(&|i| ok(i) && files[i].algo() == Algo::Size),
        count(&|i| ok(i) && results[i].0 == How::Hashed),
        count(&|i| ok(i) && results[i].0 == How::Cached),
        count(&|i| ok(i) && results[i].0 == How::Downloaded),
        human(received),
    );
    let bad = sel.len() - n_ok;
    if bad > 0 {
        println!(
            "         missing {}, size_mismatch {}, hash_mismatch {}, error {}",
            st(Status::Missing),
            st(Status::SizeMismatch),
            st(Status::HashMismatch),
            st(Status::Error)
        );
    }
    if has_include {
        let rest: Vec<usize> = (0..files.len()).filter(|&i| !selected[i]).collect();
        let r_ok = rest.iter().filter(|&&i| results[i].1 == Status::Ok).count();
        let r_hashed = rest.iter().filter(|&&i| results[i].0 == How::Hashed).count();
        println!(
            "         outside --include: {} files ({r_ok} ok on disk, {r_hashed} hashed for the manifest; none downloaded)",
            rest.len()
        );
    }
    let bad_note = bad_copies(tgt, files);
    if !bad_note.is_empty() {
        println!("        {}", bad_note.trim_start_matches("; "));
    }
    if tgt.canonical {
        let m = manifest::status(paths, &ds.name)?;
        println!(
            "manifest {}: {}/{} ok{}{}",
            tgt.manifest.display(),
            m.ok,
            m.total,
            if m.complete() { ", complete" } else { "" },
            if m.size_only > 0 {
                format!("; {} verified by size only (no checksum listed)", m.size_only)
            } else {
                String::new()
            }
        );
    } else {
        println!("manifest {} (for --dest; the dataset's own manifest is untouched)", tgt.manifest.display());
    }
    if bad > 0 {
        bail!("{bad} of {} files are not ok", sel.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{HttpFile, Source};

    fn dataset(files: Vec<HttpFile>) -> Dataset {
        Dataset {
            name: "demo".into(),
            description: "d".into(),
            license: "l".into(),
            dest: "demo".into(),
            sources: vec![Source::Http { dest_subdir: String::new(), file: files }],
        }
    }

    fn remote(path: &str, data: &[u8]) -> RemoteFile {
        let mut h = hashing::Hasher::new(Algo::Sha256);
        h.update(data);
        RemoteFile {
            path: path.into(),
            size: Some(data.len() as u64),
            sha256: h.finish(),
            md5: None,
            url: format!("https://x.example/{path}"),
            token_env: None,
            client_env: None,
        }
    }

    #[test]
    fn check_uses_the_manifest_cache_unless_rehash() {
        let t = tempfile::tempdir().unwrap();
        let f = remote("a/b.bin", b"payload");
        std::fs::create_dir_all(t.path().join("a")).unwrap();
        let p = t.path().join("a/b.bin");
        assert_eq!(check(t.path(), &f, None, false).row.status, Status::Missing);
        std::fs::write(&p, b"payload").unwrap();
        let first = check(t.path(), &f, None, false);
        assert_eq!((first.row.status, first.how), (Status::Ok, How::Hashed));
        let second = check(t.path(), &f, Some(&first.row), false);
        assert_eq!((second.row.status, second.how), (Status::Ok, How::Cached));
        // Same size, same mtime, different content: only --rehash notices.
        let mtime = std::fs::metadata(&p).unwrap().modified().unwrap();
        std::fs::write(&p, b"PAYLOAD").unwrap();
        File::options().write(true).open(&p).unwrap().set_modified(mtime).unwrap();
        assert_eq!(check(t.path(), &f, Some(&first.row), false).how, How::Cached);
        let re = check(t.path(), &f, Some(&first.row), true);
        assert_eq!((re.row.status, re.how), (Status::HashMismatch, How::Hashed));
        assert!(re.note.contains("expected sha256"));
        std::fs::write(&p, b"short").unwrap();
        assert_eq!(check(t.path(), &f, Some(&first.row), false).row.status, Status::SizeMismatch);
        let size_only = RemoteFile { sha256: None, ..f.clone() };
        std::fs::write(&p, b"PAYLOAD").unwrap();
        assert_eq!(check(t.path(), &size_only, None, false).how, How::SizeOnly);
    }

    /// The dry run and the real gate read the same credentials: the token, or the client id with its secret.
    #[test]
    fn the_dry_run_accepts_the_client_id_and_secret_as_the_gate_does() {
        // PATH is set in every environment.
        let (unset, other) = ("BENCH_TEST_TOKEN_THAT_IS_NOT_SET", "BENCH_TEST_ID_THAT_IS_NOT_SET");
        let mut f = remote("a.bin", b"x");
        assert_eq!(credential_notes(&[f.clone()]), Vec::<String>::new());
        f.token_env = Some(unset.into());
        f.client_env = Some(("PATH".into(), "PATH".into()));
        assert!(f.credentials_set());
        assert_eq!(
            credential_notes(&[f.clone(), f.clone()]),
            [format!("downloads need ${unset} (or $PATH and $PATH): set")]
        );
        f.client_env = Some(("PATH".into(), other.into()));
        assert!(!f.credentials_set());
        let notes = credential_notes(&[f.clone()]);
        assert!(notes[0].contains(&format!("$PATH and ${other}): NOT set")), "{notes:?}");
        f.token_env = Some("PATH".into());
        f.client_env = None;
        assert_eq!(credential_notes(&[f]), ["downloads need $PATH: set"]);
    }

    #[test]
    fn par_map_keeps_order() {
        let v: Vec<u32> = (0..100).collect();
        assert_eq!(par_map(7, &v, |x| x * 2), v.iter().map(|x| x * 2).collect::<Vec<_>>());
        assert!(par_map(4, &Vec::<u32>::new(), |x| *x).is_empty());
    }

    #[test]
    fn dest_rules_and_manifest_location() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("root");
        std::fs::create_dir_all(root.join("datasets")).unwrap();
        let paths = Paths::for_tests(t.path().join("repo"), root.clone());
        let ds = dataset(vec![]);
        let def = target(&paths, &ds, None, &root).unwrap();
        assert!(def.canonical && def.writable);
        assert_eq!(def.manifest, root.join("datasets/_manifests/demo.tsv"));
        let custom = target(&paths, &ds, Some(&root.join("tmp/fetchtest")), &root).unwrap();
        assert!(!custom.canonical);
        assert_eq!(custom.manifest.parent().unwrap(), root.join("datasets/_manifests"));
        assert!(custom.manifest.file_name().unwrap().to_string_lossy().starts_with("demo@"));
        assert!(custom.manifest.to_string_lossy().ends_with("_root_tmp_fetchtest.tsv"));
        assert!(target(&paths, &ds, Some(&t.path().join("elsewhere")), &root).is_err());
        // A dataset directory that is a symlink out of $SYNAPTEXT_ROOT is read-only.
        let other = t.path().join("other_project");
        std::fs::create_dir_all(&other).unwrap();
        std::os::unix::fs::symlink(&other, root.join("datasets/demo")).unwrap();
        assert!(!target(&paths, &ds, None, &root).unwrap().writable);
        let mut bad = dataset(vec![]);
        bad.dest = "../escape".into();
        assert!(target(&paths, &bad, None, &root).is_err());
    }

    #[test]
    fn lock_is_exclusive() {
        let t = tempfile::tempdir().unwrap();
        let m = t.path().join("_manifests/demo.tsv");
        let first = try_lock(&m).unwrap();
        assert!(try_lock(&m).is_err());
        drop(first);
        // Another test thread may fork a child that shares the descriptor until its exec closes it.
        let again = (0..300).find_map(|_| {
            try_lock(&m).ok().or_else(|| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                None
            })
        });
        assert!(again.is_some(), "the lock is free once the holder drops it");
    }

    #[test]
    fn needed_bytes_account_for_parts_and_short_files() {
        let t = tempfile::tempdir().unwrap();
        let f = remote("x.bin", &[7u8; 1000]);
        let c = check(t.path(), &f, None, false);
        assert_eq!(still_needed(t.path(), &f, &c), 1000);
        std::fs::write(t.path().join("x.bin.part"), [7u8; 300]).unwrap();
        assert_eq!(still_needed(t.path(), &f, &c), 700);
        std::fs::remove_file(t.path().join("x.bin.part")).unwrap();
        std::fs::write(t.path().join("x.bin"), [7u8; 400]).unwrap();
        let c = check(t.path(), &f, None, false);
        assert_eq!(c.row.status, Status::SizeMismatch);
        assert_eq!(still_needed(t.path(), &f, &c), 600);
        // Size-only files restart from 0: neither a .part nor a short file counts.
        let s = RemoteFile { sha256: None, ..f.clone() };
        let c = check(t.path(), &s, None, false);
        assert_eq!(still_needed(t.path(), &s, &c), 1000);
        std::fs::remove_file(t.path().join("x.bin")).unwrap();
        std::fs::write(t.path().join("x.bin.part"), [7u8; 300]).unwrap();
        let c = check(t.path(), &s, None, false);
        assert_eq!(still_needed(t.path(), &s, &c), 1000);
        assert_eq!(human(999), "999 B");
        assert_eq!(human(7_203_915_787), "7.20 GB");
        assert_eq!(sanitise(Path::new("/data/N-t-T/tmp/fetch test")), "data_N-t-T_tmp_fetch_test");
    }

    #[test]
    fn end_to_end_fetch_resume_and_corruption() {
        use download::tests::{serve, Mode};
        let data: Vec<u8> = (0..200_000u32).map(|i| (i % 253) as u8).collect();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let mut h = hashing::Hasher::new(Algo::Sha256);
        h.update(&data);
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("root");
        let repo = t.path().join("repo");
        std::fs::create_dir_all(repo.join("pipeline/datasets")).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            repo.join("pipeline/bench.toml"),
            "[cpu]\nbudget_cores = 32\nthreads_per_proc = 2\ncores_per_proc = 2\nnice = 10\n[gpu]\nreservations = \"/nonexistent\"\nidle_mib = 1000\n\
             approved = []\nnote_tag = \"t\"\n[disk]\nmin_free_gb = 0\n[fetch]\njobs = 2\nretries = 2\nconnect_timeout_s = 5\nread_timeout_s = 5\n",
        )
        .unwrap();
        std::fs::write(repo.join("pipeline/experiments.toml"), "experiment = []\n").unwrap();
        let toml = format!(
            "name = \"demo\"\ndescription = \"d\"\nlicense = \"l\"\ndest = \"demo\"\n[[source]]\nkind = \"http\"\ndest_subdir = \"zips\"\n\
             [[source.file]]\nurl = \"{}\"\npath = \"one.bin\"\nsize = {}\nsha256 = \"{}\"\n\
             [[source.file]]\nurl = \"{}\"\npath = \"two.bin\"\nsize = {}\n",
            srv.url,
            data.len(),
            h.finish().unwrap(),
            srv.url,
            data.len()
        );
        std::fs::write(repo.join("pipeline/datasets/demo.toml"), toml).unwrap();
        let paths = Paths::for_tests(repo, root.clone());
        let cfg = Config::load(&paths).unwrap();
        let args = |verify_only, rehash, include: Option<&str>| FetchArgs {
            dataset: "demo".into(),
            verify_only,
            dry_run: false,
            include: include.map(str::to_string),
            dest: None,
            jobs: Some(2),
            rehash,
        };
        let dir = root.join("datasets/demo/zips");
        // Another test thread may fork a child that shares the lock descriptor until its exec closes it; on a
        // loaded shared machine (nice 19) that takes long enough to refuse the next fetch. Retry only that refusal,
        // as `lock_is_exclusive` does; the lock is taken before anything is written, so a retry changes nothing.
        let fetch = |a: &FetchArgs| -> Result<()> {
            for _ in 0..300 {
                match cmd(&paths, &cfg, a) {
                    Err(e) if format!("{e:#}").contains("another `synaptext fetch` holds") => {
                        std::thread::sleep(std::time::Duration::from_millis(10))
                    }
                    r => return r,
                }
            }
            cmd(&paths, &cfg, a)
        };
        // Verify-only on an empty directory: everything missing, non-zero exit, nothing downloaded.
        assert!(fetch(&args(true, false, None)).is_err());
        assert!(!dir.exists());
        assert_eq!(
            manifest::status(&paths, "demo").unwrap(),
            manifest::ManifestStatus { exists: true, total: 2, ok: 0, size_only: 0 }
        );
        // --include fetches one file (two.bin, verified by size only); the manifest still lists both.
        assert!(fetch(&args(false, false, Some("two"))).is_ok());
        assert!(dir.join("two.bin").exists() && !dir.join("one.bin").exists());
        assert!(!manifest::status(&paths, "demo").unwrap().complete());
        // Interrupted download: a .part of a hashed file is resumed with a Range request.
        std::fs::write(dir.join("one.bin.part"), &data[..50_000]).unwrap();
        srv.requests.lock().unwrap().clear();
        fetch(&args(false, false, None)).unwrap();
        assert_eq!(*srv.requests.lock().unwrap(), vec!["50000".to_string()]);
        assert_eq!(std::fs::read(dir.join("one.bin")).unwrap(), data);
        let st = manifest::status(&paths, "demo").unwrap();
        assert!(st.complete());
        assert_eq!(st.size_only, 1, "two.bin is marked as verified by size only");
        // A short size-only file at the final name is never promoted to .part: it moves to .bad and the file
        // is fetched from 0.
        let two = dir.join("two.bin");
        std::fs::write(&two, vec![0xEE; 50_000]).unwrap();
        srv.requests.lock().unwrap().clear();
        fetch(&args(false, false, None)).unwrap();
        assert_eq!(*srv.requests.lock().unwrap(), vec!["-".to_string()]);
        assert_eq!(std::fs::read(&two).unwrap(), data);
        assert_eq!(std::fs::read(bad_path(&two)).unwrap(), vec![0xEE; 50_000]);
        // A flipped byte with the mtime restored is trusted from the manifest, until --rehash.
        let p = dir.join("one.bin");
        let mtime = std::fs::metadata(&p).unwrap().modified().unwrap();
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[1234] ^= 1;
        std::fs::write(&p, &bytes).unwrap();
        File::options().write(true).open(&p).unwrap().set_modified(mtime).unwrap();
        fetch(&args(true, false, None)).unwrap();
        assert!(fetch(&args(true, true, None)).is_err(), "verify-only --rehash detects the flip");
        let rows = manifest::read(&paths.manifest("demo").unwrap()).unwrap();
        assert_eq!(rows["zips/one.bin"].status, Status::HashMismatch);
        assert_eq!(rows["zips/two.bin"].algo, Algo::Size);
        // A real fetch moves the corrupt file to .bad and downloads it again.
        fetch(&args(false, true, None)).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), data);
        assert_eq!(std::fs::read(bad_path(&p)).unwrap(), bytes);
        assert!(manifest::status(&paths, "demo").unwrap().complete());
    }
}
