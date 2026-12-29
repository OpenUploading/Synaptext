//! One file: download into `<file>.part` with Range resume, verify size and digest, then rename atomically
//! to the final name. A file that fails verification is renamed to `<file>.bad`, so a corrupt file never
//! sits under the final name.

use super::hashing::{feed, Hasher, BUF};
use super::manifest::{Algo, Row, Status};
use super::net::{backoff, host_of, parse_content_range, redact, retryable_status, token_allowed, ContentRange, Net};
use super::sources::RemoteFile;
use super::{human, mtime_of};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub fn part_path(p: &Path) -> PathBuf {
    suffixed(p, ".part")
}
pub fn bad_path(p: &Path) -> PathBuf {
    suffixed(p, ".bad")
}
fn suffixed(p: &Path, suf: &str) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(suf);
    PathBuf::from(s)
}

/// Free-space floor checked before and during every transfer (other tenants also fill /data). Shared by the
/// parallel transfers of one fetch: each reserves the bytes it still has to write, and the floor is checked
/// against their sum, so it holds for the whole fetch and not just for one transfer.
pub struct DiskFloor<'a> {
    pub probe: &'a Path,
    pub floor: u64,
    /// Injected for tests; defaults to `sys::free_bytes`.
    pub free: &'a (dyn Fn(&Path) -> anyhow::Result<u64> + Sync),
    /// Bytes the running transfers still have to write, summed.
    pending: AtomicU64,
}

impl<'a> DiskFloor<'a> {
    pub fn new(probe: &'a Path, floor: u64, free: &'a (dyn Fn(&Path) -> anyhow::Result<u64> + Sync)) -> Self {
        Self { probe, floor, free, pending: AtomicU64::new(0) }
    }

    /// A transfer's share of the pending bytes; released when dropped.
    pub fn reserve(&self) -> Reservation<'_, 'a> {
        Reservation { disk: self, mine: 0 }
    }

    pub fn pending(&self) -> u64 {
        self.pending.load(Ordering::SeqCst)
    }

    /// Free space minus everything the running transfers still have to write must stay above the floor.
    pub fn check(&self) -> Result<(), String> {
        let free = (self.free)(self.probe).map_err(|e| format!("cannot read free space: {e:#}"))?;
        let pending = self.pending();
        if free.saturating_sub(pending) < self.floor {
            return Err(format!(
                "disk floor: {} free, {} still to write by the running transfers, floor {}",
                human(free),
                human(pending),
                human(self.floor)
            ));
        }
        Ok(())
    }
}

pub struct Reservation<'d, 'a> {
    disk: &'d DiskFloor<'a>,
    mine: u64,
}

impl Reservation<'_, '_> {
    /// Sets this transfer's remaining bytes.
    pub fn set(&mut self, remaining: u64) {
        let p = &self.disk.pending;
        if remaining >= self.mine {
            p.fetch_add(remaining - self.mine, Ordering::SeqCst);
        } else {
            p.fetch_sub(self.mine - remaining, Ordering::SeqCst);
        }
        self.mine = remaining;
    }
}

impl Drop for Reservation<'_, '_> {
    fn drop(&mut self) {
        self.set(0);
    }
}

pub struct Outcome {
    pub row: Row,
    /// Bytes received over the network for this file.
    pub received: u64,
    /// Offset of the first successful ranged resume (0 if the file started from scratch).
    pub resumed_from: u64,
    /// Human-readable notes (restarts, server quirks), for the per-file line.
    pub notes: Vec<String>,
}

enum End {
    /// The body ended normally (complete if the size is known and reached).
    Eof,
    /// 416 with the whole file already in `.part`.
    AlreadyComplete,
}

struct AttemptErr {
    msg: String,
    fatal: bool,
    progressed: bool,
}

impl AttemptErr {
    fn fatal(msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), fatal: true, progressed: false }
    }
    fn retry(msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), fatal: false, progressed: false }
    }
}

/// The download credentials of one file: a bearer token as given, or an API application's client id and secret
/// to mint one from for each request.
enum Cred {
    Token(String),
    Client { id: String, secret: String },
}

struct State<'a> {
    file: &'a RemoteFile,
    part: PathBuf,
    expected: Option<u64>,
    hasher: Hasher,
    hashed_upto: u64,
    received: u64,
    resumed_from: u64,
    notes: Vec<String>,
}

fn len_of(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// Downloads and verifies one file. Returns the manifest row (status `ok`, `size_mismatch`,
/// `hash_mismatch` or `error`) and transfer details. `log` receives progress and retry lines.
pub fn download(net: &Net, file: &RemoteFile, dest: &Path, disk: &DiskFloor, log: &(dyn Fn(String) + Sync)) -> Outcome {
    let algo = file.algo();
    let part = part_path(dest);
    let mut st = State {
        file,
        part: part.clone(),
        expected: file.size,
        hasher: Hasher::new(algo),
        hashed_upto: 0,
        received: 0,
        resumed_from: 0,
        notes: vec![],
    };
    let fail = |st: State, msg: String| {
        let mut notes = st.notes;
        notes.push(msg);
        Outcome {
            row: Row {
                path: file.path.clone(),
                bytes: 0,
                mtime: "0".into(),
                algo,
                hash: "-".into(),
                status: Status::Error,
                url: file.url.clone(),
            },
            received: st.received,
            resumed_from: st.resumed_from,
            notes,
        }
    };
    let set = |v: &str| std::env::var(v).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    let cred = match &file.token_env {
        None => None,
        Some(var) => match (set(var), file.client_env.as_ref().map(|(i, s)| (set(i), set(s)))) {
            (Some(t), _) => Some(Cred::Token(t)),
            (None, Some((Some(id), Some(secret)))) => Some(Cred::Client { id, secret }),
            _ => {
                let want = file.credentials_wanted();
                return fail(st, format!("{want} is not set; this source needs a bearer token for downloads"));
            }
        },
    };
    if cred.is_some() && !token_allowed(&file.url) {
        let msg = format!(
            "refusing to send the bearer token to {} (only https://{} gets it); the listing gave this download link",
            redact(&file.url),
            super::net::TOKEN_HOST
        );
        return fail(st, msg);
    }
    if let Some(dir) = dest.parent() {
        if let Err(e) = std::fs::create_dir_all(dir) {
            return fail(st, format!("creating {}: {e}", dir.display()));
        }
    }

    let mut failures = 0u32;
    let mut attempts = 0u32;
    let mut limited = std::time::Duration::ZERO; // time spent waiting on HTTP 429 for this file
    let mut resv = disk.reserve();
    loop {
        attempts += 1;
        if attempts > 10_000 {
            return fail(st, "too many attempts".into());
        }
        let mut have = len_of(&part);
        if algo == Algo::Size && have > 0 {
            // No checksum and no validator: bytes already held may belong to another version of the file, and
            // its size alone would not notice. Always fetch it from 0.
            if attempts == 1 {
                st.notes.push(format!("size-only file: discarded {have} bytes held in .part; fetched from 0"));
            }
            let _ = std::fs::remove_file(&part);
            have = 0;
        }
        if let Some(sz) = st.expected {
            if have > sz {
                st.notes.push(format!(".part held {have} bytes, more than {sz}; restarted"));
                let _ = std::fs::remove_file(&part);
                continue;
            }
            if have == sz {
                // No request is made for an empty file, so nothing else creates its .part.
                if sz == 0 {
                    if let Err(e) = File::create(&part) {
                        return fail(st, format!("creating {}: {e}", part.display()));
                    }
                }
                break;
            }
        }
        resv.set(st.expected.map_or(0, |s| s - have));
        if let Err(e) = disk.check() {
            return fail(st, e);
        }
        // A minted token is short-lived, so every request gets a fresh one: a 14 GB file outlasts it.
        let token = match &cred {
            None => None,
            Some(Cred::Token(t)) => Some(t.clone()),
            Some(Cred::Client { id, secret }) => match net.mint_dryad_token(id, secret) {
                Ok(t) => Some(t),
                Err((false, msg)) => return fail(st, msg),
                Err((true, msg)) => {
                    failures += 1;
                    if failures > net.retries {
                        return fail(st, format!("{msg} (gave up after {} retries)", net.retries));
                    }
                    log(format!("  retry {failures}/{} {}: {msg}", net.retries, file.path));
                    std::thread::sleep(backoff(failures));
                    continue;
                }
            },
        };
        match attempt(net, &mut st, token.as_deref(), have, (disk, &mut resv), log) {
            Ok(End::AlreadyComplete) => break,
            Ok(End::Eof) => {
                let now = len_of(&part);
                match st.expected {
                    Some(sz) if now < sz => {
                        // Body ended early without an error; resume.
                        failures += 1;
                        if failures > net.retries {
                            return fail(st, format!("body ended at {now} of {sz} bytes too often"));
                        }
                        std::thread::sleep(backoff(failures));
                    }
                    _ => break,
                }
            }
            Err(e) if e.fatal => return fail(st, e.msg),
            // Rate limited: the server is up and asks us to slow down. Wait and ask again without using up the
            // retry budget, for up to RATE_LIMIT_PATIENCE per file (OSF limits anonymous clients by the hour; 254
            // of 1,265 MEG-MASC files were lost to six quick retries on 2026-12-09).
            Err(e) if e.msg.contains("HTTP 429") && limited < super::net::RATE_LIMIT_PATIENCE => {
                let wait = std::time::Duration::from_secs(60);
                if limited.is_zero() {
                    log(format!("  rate limited (HTTP 429) {}: waiting, {} s at a time", file.path, wait.as_secs()));
                }
                limited += wait;
                std::thread::sleep(wait);
            }
            Err(e) => {
                failures = if e.progressed { 1 } else { failures + 1 };
                if failures > net.retries {
                    return fail(st, format!("{} (gave up after {} retries)", e.msg, net.retries));
                }
                log(format!(
                    "  retry {failures}/{} {} at {} of {}: {}",
                    net.retries,
                    file.path,
                    human(len_of(&part)),
                    st.expected.map_or("?".into(), human),
                    e.msg
                ));
                std::thread::sleep(backoff(failures));
            }
        }
    }
    finish(st, dest, algo)
}

fn finish(mut st: State, dest: &Path, algo: Algo) -> Outcome {
    let have = len_of(&st.part);
    let digest = if algo == Algo::Size {
        None
    } else if st.hashed_upto == have {
        std::mem::replace(&mut st.hasher, Hasher::None).finish()
    } else {
        match super::hashing::hash_file(&st.part, algo) {
            Ok(d) => d,
            Err(e) => {
                st.notes.push(format!("{e:#}"));
                None
            }
        }
    };
    let file = st.file;
    let mut row = Row {
        path: file.path.clone(),
        bytes: have,
        mtime: "0".into(),
        algo,
        hash: digest.clone().unwrap_or_else(|| "-".into()),
        status: Status::Ok,
        url: file.url.clone(),
    };
    if st.expected.is_some_and(|sz| sz != have) {
        row.status = Status::SizeMismatch;
        st.notes.push(format!("expected {} bytes, got {have}", st.expected.unwrap()));
    } else if let Some(want) = file.expected_hash() {
        match &digest {
            Some(got) if got == want => {}
            Some(got) => {
                row.status = Status::HashMismatch;
                st.notes.push(format!("expected {} {want}, got {got}", algo.as_str()));
            }
            None => row.status = Status::Error,
        }
    }
    let target = if row.status == Status::Ok { dest.to_path_buf() } else { bad_path(dest) };
    let renamed = File::open(&st.part).and_then(|f| f.sync_all()).and_then(|_| std::fs::rename(&st.part, &target));
    if let Err(e) = renamed {
        row.status = Status::Error;
        st.notes.push(format!("renaming to {}: {e}", target.display()));
    } else if row.status != Status::Ok {
        st.notes.push(format!("moved to {}", target.display()));
    }
    if row.status == Status::Ok {
        if let Ok(m) = std::fs::metadata(dest) {
            row.mtime = mtime_of(&m);
        }
    } else {
        row.bytes = 0; // nothing is left under the final name
    }
    Outcome { row, received: st.received, resumed_from: st.resumed_from, notes: st.notes }
}

/// One GET: open, check the status and Content-Range against what `.part` holds, stream the body.
fn attempt(
    net: &Net,
    st: &mut State,
    token: Option<&str>,
    have: u64,
    (disk, resv): (&DiskFloor, &mut Reservation),
    log: &(dyn Fn(String) + Sync),
) -> Result<End, AttemptErr> {
    let url = st.file.url.as_str();
    let resp = match net.open(url, token, have) {
        Ok(r) => r,
        Err(ureq::Error::Status(416, r)) => {
            let total = r.header("Content-Range").and_then(parse_content_range);
            let complete = have > 0
                && match (st.expected, total) {
                    (Some(sz), _) => sz == have,
                    (None, Some(ContentRange::Unsatisfied { total })) => total == have,
                    _ => false,
                };
            if complete {
                return Ok(End::AlreadyComplete);
            }
            let _ = std::fs::remove_file(&st.part);
            st.notes.push(format!("HTTP 416 for a resume at {have}; restarted"));
            return Err(AttemptErr::retry("HTTP 416 (range not satisfiable)"));
        }
        Err(ureq::Error::Status(code, _)) => {
            let hint = match (code, token) {
                (401 | 403, Some(_)) => format!(" (bearer token rejected by {}; mint a fresh one)", host_of(url)),
                (401 | 403, None) => " (needs credentials)".to_string(),
                _ => String::new(),
            };
            let msg = format!("HTTP {code}{hint}");
            return Err(if retryable_status(code) { AttemptErr::retry(msg) } else { AttemptErr::fatal(msg) });
        }
        Err(e) => return Err(AttemptErr::retry(redact(&e.to_string()))),
    };
    let offset = match resp.status() {
        206 => {
            let cr = resp.header("Content-Range").and_then(parse_content_range);
            let Some(ContentRange::Bytes { start, total, .. }) = cr else {
                let _ = std::fs::remove_file(&st.part);
                return Err(AttemptErr::retry(format!(
                    "HTTP 206 with a bad Content-Range {:?}; restarted",
                    resp.header("Content-Range")
                )));
            };
            if start != have {
                let _ = std::fs::remove_file(&st.part);
                st.notes.push(format!("server resumed at {start}, .part held {have}; restarted"));
                return Err(AttemptErr::retry("Content-Range start differs from .part length"));
            }
            match (st.expected, total) {
                (Some(sz), Some(t)) if sz != t => {
                    return Err(AttemptErr::fatal(format!("remote size {t} differs from the listed {sz}")))
                }
                (None, Some(t)) => st.expected = Some(t),
                _ => {}
            }
            if have > 0 && st.resumed_from == 0 {
                st.resumed_from = have;
            }
            have
        }
        200 => {
            if have > 0 {
                st.notes.push(format!("server ignored Range at {have} (HTTP 200); restarted from 0"));
            }
            let cl = resp.header("Content-Length").and_then(|v| v.trim().parse::<u64>().ok());
            match (st.expected, cl) {
                (Some(sz), Some(c)) if sz != c => {
                    return Err(AttemptErr::fatal(format!("remote size {c} differs from the listed {sz}")))
                }
                (None, Some(c)) => st.expected = Some(c),
                _ => {}
            }
            0
        }
        code => return Err(AttemptErr::fatal(format!("unexpected HTTP {code}"))),
    };

    let opened = if offset == 0 { File::create(&st.part) } else { OpenOptions::new().append(true).open(&st.part) };
    let mut out = opened.map_err(|e| AttemptErr::fatal(format!("opening {}: {e}", st.part.display())))?;
    if offset == 0 {
        st.hasher = Hasher::new(st.file.algo());
        st.hashed_upto = 0;
    } else if st.hashed_upto != offset {
        // Bring the running digest up to the bytes already held (first resume, or after a failed write).
        st.hasher = Hasher::new(st.file.algo());
        let f = File::open(&st.part).map_err(|e| AttemptErr::fatal(format!("reading .part: {e}")))?;
        let n = feed(f, &mut st.hasher, offset).map_err(|e| AttemptErr::fatal(format!("reading .part: {e}")))?;
        if n != offset {
            return Err(AttemptErr::fatal(format!(".part shrank to {n} while hashing")));
        }
        st.hashed_upto = offset;
    }

    let mut body = resp.into_reader();
    let mut buf = vec![0u8; BUF];
    let mut pos = offset;
    let mut this_attempt = 0u64;
    let mut since_disk_check = 0u64;
    let started = Instant::now();
    let mut last_log = Instant::now();
    loop {
        let n = match body.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                let msg = redact(&format!("read: {e}"));
                return Err(AttemptErr { msg, fatal: false, progressed: this_attempt > 0 });
            }
        };
        if let Err(e) = out.write_all(&buf[..n]) {
            return Err(AttemptErr::fatal(format!("writing {}: {e}", st.part.display())));
        }
        st.hasher.update(&buf[..n]);
        pos += n as u64;
        st.hashed_upto = pos;
        st.received += n as u64;
        this_attempt += n as u64;
        since_disk_check += n as u64;
        if since_disk_check >= 256 << 20 {
            since_disk_check = 0;
            resv.set(st.expected.map_or(0, |s| s.saturating_sub(pos)));
            if let Err(e) = disk.check() {
                return Err(AttemptErr::fatal(e));
            }
        }
        if let Some(sz) = st.expected {
            if pos > sz {
                break; // more bytes than listed: verification will flag it
            }
        }
        if last_log.elapsed() >= Duration::from_secs(60) {
            last_log = Instant::now();
            let rate = this_attempt as f64 / started.elapsed().as_secs_f64().max(1e-3);
            log(format!(
                "  .. {} {} of {} ({}/s)",
                st.file.path,
                human(pos),
                st.expected.map_or("?".into(), human),
                human(rate as u64)
            ));
        }
    }
    out.flush().map_err(|e| AttemptErr::fatal(format!("writing {}: {e}", st.part.display())))?;
    Ok(End::Eof)
}

#[cfg(test)]
pub mod tests {
    //! A tiny local HTTP server with Range support exercises resume, restart, 416 and corruption.
    use super::*;
    use crate::config::FetchConfig;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq)]
    pub enum Mode {
        /// Honour Range with 206.
        Ranges,
        /// Ignore Range and send the whole body with 200.
        IgnoreRange,
        /// Honour Range but cut the body after `n` bytes (connection drops).
        CutAfter(usize),
    }

    pub struct Server {
        pub url: String,
        pub requests: Arc<Mutex<Vec<String>>>,
    }

    /// Serves `body` at /file. Records the Range header (or "-") of each request.
    pub fn serve(body: Vec<u8>, modes: Vec<Mode>) -> Server {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", l.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        std::thread::spawn(move || {
            for (i, conn) in l.incoming().enumerate() {
                let Ok(mut s) = conn else { continue };
                let mode = *modes.get(i).unwrap_or(modes.last().unwrap());
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut range = None;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = v.trim().trim_end_matches('-').parse::<usize>().ok();
                    }
                }
                reqs.lock().unwrap().push(range.map_or("-".into(), |r| r.to_string()));
                let total = body.len();
                let (head, slice) = match (mode, range) {
                    (Mode::IgnoreRange, _) | (_, None) => (format!("HTTP/1.1 200 OK\r\nContent-Length: {total}\r\n"), &body[..]),
                    (_, Some(start)) if start >= total => {
                        (format!("HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\n"), &body[..0])
                    }
                    (_, Some(start)) => (
                        format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{total}\r\nContent-Length: {}\r\n",
                            total - 1,
                            total - start
                        ),
                        &body[start..],
                    ),
                };
                let _ = s.write_all(format!("{head}Connection: close\r\n\r\n").as_bytes());
                let cut = match mode {
                    Mode::CutAfter(n) => n.min(slice.len()),
                    _ => slice.len(),
                };
                let _ = s.write_all(&slice[..cut]);
                let _ = s.flush();
            }
        });
        Server { url, requests }
    }

    pub fn net() -> Net {
        Net::new(&FetchConfig { jobs: 1, retries: 3, connect_timeout_s: 5, read_timeout_s: 5 })
    }

    fn body() -> Vec<u8> {
        (0..300_000u32).map(|i| (i % 251) as u8).collect()
    }

    fn file(url: &str, data: &[u8], md5: bool) -> RemoteFile {
        let mut h = Hasher::new(if md5 { Algo::Md5 } else { Algo::Sha256 });
        h.update(data);
        let d = h.finish();
        RemoteFile {
            path: "sub/f.bin".into(),
            size: Some(data.len() as u64),
            sha256: if md5 { None } else { d.clone() },
            md5: if md5 { d } else { None },
            url: url.into(),
            token_env: None,
            client_env: None,
        }
    }

    /// A token endpoint that answers every request with `status` and `body`, and records each request's body.
    fn token_server(status: &'static str, body: &'static str) -> Server {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/oauth/token", l.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        std::thread::spawn(move || {
            for conn in l.incoming() {
                let Ok(mut s) = conn else { continue };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut b = vec![0u8; len];
                let _ = r.read_exact(&mut b);
                reqs.lock().unwrap().push(String::from_utf8_lossy(&b).into_owned());
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(format!("{head}{body}").as_bytes());
                let _ = s.flush();
            }
        });
        Server { url, requests }
    }

    #[test]
    fn mints_a_token_from_the_client_credentials() {
        let srv = token_server("200 OK", r#"{"access_token":"tok-123","token_type":"Bearer","expires_in":36000}"#);
        let n = net().with_token_url(&srv.url);
        assert_eq!(n.mint_dryad_token("the-id", "the-secret").unwrap(), "tok-123");
        let sent = srv.requests.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        for part in ["grant_type=client_credentials", "client_id=the-id", "client_secret=the-secret"] {
            assert!(sent[0].split('&').any(|p| p == part), "{part} not in the form body");
        }
    }

    #[test]
    fn a_refused_mint_names_the_error_code_and_never_the_secret() {
        let srv = token_server("401 Unauthorized", r#"{"error":"invalid_client","error_description":"the-secret?"}"#);
        let (retry, msg) = net().with_token_url(&srv.url).mint_dryad_token("the-id", "the-secret").unwrap_err();
        assert!(!retry);
        assert!(msg.contains("HTTP 401 (invalid_client)"), "{msg}");
        assert!(!msg.contains("the-secret") && !msg.contains("the-id"), "{msg}");
        let srv = token_server("200 OK", "not json, maybe a token");
        let (retry, msg) = net().with_token_url(&srv.url).mint_dryad_token("the-id", "the-secret").unwrap_err();
        assert!(!retry);
        assert!(msg.contains("not JSON") && !msg.contains("maybe a token"), "{msg}");
    }

    #[test]
    fn client_credentials_are_named_when_unset_and_never_minted_for_another_host() {
        let data = body();
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut f = file("https://datadryad.org/api/v2/files/1/download", &data, false);
        let unset = "BENCH_TEST_VARIABLE_THAT_IS_NOT_SET";
        f.token_env = Some(unset.into());
        f.client_env = Some(("BENCH_TEST_ID_THAT_IS_NOT_SET".into(), "PATH".into()));
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Error);
        let note = out.notes.last().unwrap();
        assert!(note.contains("BENCH_TEST_ID_THAT_IS_NOT_SET") && note.contains(unset), "{note}");
        // Both client variables set (PATH is set everywhere), but the listing points elsewhere: nothing is sent,
        // neither to the file's host nor to the token endpoint.
        let tokens = token_server("200 OK", r#"{"access_token":"tok"}"#);
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        f.url = srv.url.clone();
        f.client_env = Some(("PATH".into(), "PATH".into()));
        let disk = DiskFloor::new(&dest, 0, &plenty);
        let out = download(&net().with_token_url(&tokens.url), &f, &dest, &disk, &|_| {});
        assert_eq!(out.row.status, Status::Error);
        assert!(out.notes.last().unwrap().contains("bearer token"), "{:?}", out.notes);
        assert!(srv.requests.lock().unwrap().is_empty() && tokens.requests.lock().unwrap().is_empty());
    }

    pub fn plenty(_: &Path) -> anyhow::Result<u64> {
        Ok(u64::MAX / 2)
    }

    fn run(f: &RemoteFile, dest: &Path) -> Outcome {
        let disk = DiskFloor::new(dest, 0, &plenty);
        download(&net(), f, dest, &disk, &|_| {})
    }

    #[test]
    fn resumes_from_part_with_range() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("sub/f.bin");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(part_path(&dest), &data[..100_000]).unwrap();
        let out = run(&file(&srv.url, &data, false), &dest);
        assert_eq!(out.row.status, Status::Ok, "{:?}", out.notes);
        assert_eq!(out.resumed_from, 100_000);
        assert_eq!(out.received, 200_000);
        assert_eq!(*srv.requests.lock().unwrap(), vec!["100000".to_string()]);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(!part_path(&dest).exists());
        assert_eq!(out.row.bytes, data.len() as u64);
        assert_ne!(out.row.mtime, "0");
    }

    #[test]
    fn dropped_connection_is_resumed() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::CutAfter(120_000), Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let out = run(&file(&srv.url, &data, true), &dest);
        assert_eq!(out.row.status, Status::Ok, "{:?}", out.notes);
        assert_eq!(*srv.requests.lock().unwrap(), vec!["-".to_string(), "120000".to_string()]);
        assert_eq!(out.row.algo, Algo::Md5);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn server_ignoring_range_restarts_from_zero() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::IgnoreRange]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        std::fs::write(part_path(&dest), &data[..5000]).unwrap();
        let out = run(&file(&srv.url, &data, false), &dest);
        assert_eq!(out.row.status, Status::Ok, "{:?}", out.notes);
        assert_eq!(out.resumed_from, 0);
        assert!(out.notes.iter().any(|n| n.contains("ignored Range")));
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn complete_part_with_416_is_verified() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut f = file(&srv.url, &data, false);
        f.size = None; // unknown size: the request goes out and the server answers 416
        std::fs::write(part_path(&dest), &data).unwrap();
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Ok, "{:?}", out.notes);
        assert_eq!(*srv.requests.lock().unwrap(), vec![data.len().to_string()]);
        assert_eq!(out.received, 0);
    }

    #[test]
    fn corrupt_part_goes_to_bad_never_the_final_name() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut held = data[..150_000].to_vec();
        held[10] ^= 0xff; // corrupt byte in the resumed prefix
        std::fs::write(part_path(&dest), &held).unwrap();
        let out = run(&file(&srv.url, &data, false), &dest);
        assert_eq!(out.row.status, Status::HashMismatch);
        assert!(!dest.exists(), "corrupt file under the final name");
        assert!(bad_path(&dest).exists());
        assert!(!part_path(&dest).exists());
        // Next run starts from scratch and succeeds.
        let out = run(&file(&srv.url, &data, false), &dest);
        assert_eq!(out.row.status, Status::Ok);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn size_change_and_http_errors_fail_cleanly() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut f = file(&srv.url, &data, false);
        f.size = Some(data.len() as u64 + 1);
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Error);
        assert!(out.notes.last().unwrap().contains("differs from the listed"), "{:?}", out.notes);
        assert!(!dest.exists());

        let mut f = file("http://127.0.0.1:9/never", &data, false);
        f.token_env = Some("BENCH_TEST_TOKEN_THAT_IS_NOT_SET".into());
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Error);
        assert!(out.notes.last().unwrap().contains("BENCH_TEST_TOKEN_THAT_IS_NOT_SET is not set"));
    }

    #[test]
    fn an_empty_file_is_written_and_verified() {
        let srv = serve(Vec::new(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let mut size_only = file(&srv.url, &[], false);
        size_only.sha256 = None;
        for (name, f) in
            [("md5", file(&srv.url, &[], true)), ("sha256", file(&srv.url, &[], false)), ("size", size_only)]
        {
            let dest = t.path().join(name);
            let out = run(&f, &dest);
            assert_eq!((out.row.status, out.row.bytes), (Status::Ok, 0), "{name}: {:?}", out.notes);
            assert_eq!(out.row.hash, f.expected_hash().unwrap_or("-"), "{name}");
            assert_eq!(std::fs::metadata(&dest).unwrap().len(), 0, "{name}");
            assert!(!part_path(&dest).exists(), "{name}");
        }
        assert!(srv.requests.lock().unwrap().is_empty(), "an empty file needs no request");
        // Another digest than that of no bytes: the listing and the file differ.
        let mut wrong = file(&srv.url, b"x", true);
        wrong.size = Some(0);
        let out = run(&wrong, &t.path().join("wrong"));
        assert_eq!(out.row.status, Status::HashMismatch, "{:?}", out.notes);
    }

    #[test]
    fn size_only_files_never_resume() {
        // A size-only file has no validator, so bytes already held cannot be trusted: always restart from 0.
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut f = file(&srv.url, &data, false);
        f.sha256 = None;
        std::fs::write(part_path(&dest), vec![0xEE; 100_000]).unwrap();
        let out = run(&f, &dest);
        assert_eq!((out.row.status, out.row.algo), (Status::Ok, Algo::Size), "{:?}", out.notes);
        assert_eq!(out.resumed_from, 0);
        assert_eq!(*srv.requests.lock().unwrap(), vec!["-".to_string()], "no Range request");
        assert_eq!(std::fs::read(&dest).unwrap(), data, "no stale prefix under the final name");

        // A .part that already has the full size is not accepted either.
        std::fs::remove_file(&dest).unwrap();
        std::fs::write(part_path(&dest), vec![0xEE; data.len()]).unwrap();
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Ok);
        assert_eq!(std::fs::read(&dest).unwrap(), data);

        // A dropped connection restarts from 0 too.
        let srv = serve(data.clone(), vec![Mode::CutAfter(120_000), Mode::Ranges]);
        let dest = t.path().join("g.bin");
        f.url = srv.url.clone();
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Ok, "{:?}", out.notes);
        assert_eq!(*srv.requests.lock().unwrap(), vec!["-".to_string(), "-".to_string()]);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn bearer_token_goes_only_to_https_datadryad() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let mut f = file(&srv.url, &data, false);
        f.token_env = Some("PATH".into()); // set in every environment
        let out = run(&f, &dest);
        assert_eq!(out.row.status, Status::Error);
        assert!(out.notes.last().unwrap().contains("bearer token"), "{:?}", out.notes);
        assert!(srv.requests.lock().unwrap().is_empty(), "nothing may be sent to {}", srv.url);
        assert!(!dest.exists() && !part_path(&dest).exists());
    }

    #[test]
    fn disk_floor_stops_before_writing() {
        let data = body();
        let srv = serve(data.clone(), vec![Mode::Ranges]);
        let t = tempfile::tempdir().unwrap();
        let dest = t.path().join("f.bin");
        let tiny = |_: &Path| -> anyhow::Result<u64> { Ok(1000) };
        let disk = DiskFloor::new(t.path(), 500, &tiny);
        let out = download(&net(), &file(&srv.url, &data, false), &dest, &disk, &|_| {});
        assert_eq!(out.row.status, Status::Error);
        assert!(out.notes.last().unwrap().starts_with("disk floor"));
        assert!(srv.requests.lock().unwrap().is_empty());
        assert!(!part_path(&dest).exists());
        assert_eq!(disk.pending(), 0, "a finished transfer releases its reservation");
    }

    #[test]
    fn the_floor_holds_across_parallel_transfers() {
        // 1 MB free, floor 0.5 MB: one transfer of 0.4 MB fits, a second one at the same time does not.
        let mb = |_: &Path| -> anyhow::Result<u64> { Ok(1_000_000) };
        let disk = DiskFloor::new(Path::new("/"), 500_000, &mb);
        let mut a = disk.reserve();
        a.set(400_000);
        assert!(disk.check().is_ok());
        {
            let mut b = disk.reserve();
            b.set(400_000);
            assert!(disk.check().unwrap_err().contains("800.00 kB still to write"), "{:?}", disk.check());
        }
        assert!(disk.check().is_ok(), "the second transfer's reservation is released");
        a.set(100_000);
        assert_eq!(disk.pending(), 100_000);
        drop(a);
        assert_eq!(disk.pending(), 0);
    }
}
