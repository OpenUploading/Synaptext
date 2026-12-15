//! Streaming sha256/md5 with a 1 MiB buffer.

use super::manifest::Algo;
use anyhow::{Context, Result};
use md5::Md5;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub const BUF: usize = 1 << 20;

pub enum Hasher {
    Sha256(Sha256),
    Md5(Md5),
    /// Size-only verification: nothing to compute.
    None,
}

impl Hasher {
    pub fn new(algo: Algo) -> Self {
        match algo {
            Algo::Sha256 => Hasher::Sha256(Sha256::new()),
            Algo::Md5 => Hasher::Md5(Md5::new()),
            Algo::Size => Hasher::None,
        }
    }
    pub fn update(&mut self, b: &[u8]) {
        match self {
            Hasher::Sha256(h) => h.update(b),
            Hasher::Md5(h) => h.update(b),
            Hasher::None => {}
        }
    }
    /// Lowercase hex digest, or None for size-only.
    pub fn finish(self) -> Option<String> {
        match self {
            Hasher::Sha256(h) => Some(hex::encode(h.finalize())),
            Hasher::Md5(h) => Some(hex::encode(h.finalize())),
            Hasher::None => None,
        }
    }
}

/// Feeds up to `limit` bytes of `r` into `h`; returns the number of bytes read.
pub fn feed(mut r: impl Read, h: &mut Hasher, limit: u64) -> std::io::Result<u64> {
    let mut buf = vec![0u8; BUF];
    let mut n = 0u64;
    while n < limit {
        let want = (limit - n).min(BUF as u64) as usize;
        let k = r.read(&mut buf[..want])?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
        n += k as u64;
    }
    Ok(n)
}

/// Digest of a whole file (None for size-only).
pub fn hash_file(path: &Path, algo: Algo) -> Result<Option<String>> {
    if algo == Algo::Size {
        return Ok(None);
    }
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Hasher::new(algo);
    feed(f, &mut h, u64::MAX).with_context(|| format!("reading {}", path.display()))?;
    Ok(h.finish())
}

/// Normalises an expected digest: lowercase hex of the right length, else an error.
pub fn normalise(algo: Algo, s: &str) -> Result<String> {
    let want = match algo {
        Algo::Sha256 => 64,
        Algo::Md5 => 32,
        Algo::Size => 0,
    };
    let h = s.trim().to_ascii_lowercase();
    if h.len() != want || !h.chars().all(|c| c.is_ascii_hexdigit()) {
        anyhow::bail!("{s:?} is not a {} digest", algo.as_str());
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_digests_and_limits() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("hello");
        std::fs::write(&p, b"hello world").unwrap();
        assert_eq!(hash_file(&p, Algo::Md5).unwrap().unwrap(), "5eb63bbbe01eeed093cb22bb8f5acdc3");
        assert_eq!(
            hash_file(&p, Algo::Sha256).unwrap().unwrap(),
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
        assert_eq!(hash_file(&p, Algo::Size).unwrap(), None);
        let mut h = Hasher::new(Algo::Md5);
        assert_eq!(feed(&b"hello world"[..], &mut h, 5).unwrap(), 5);
        assert_eq!(h.finish().unwrap(), "5d41402abc4b2a76b9719d911017c592"); // md5("hello")
        assert_eq!(
            normalise(Algo::Md5, " 5EB63BBBE01EEED093CB22BB8F5ACDC3 ").unwrap(),
            "5eb63bbbe01eeed093cb22bb8f5acdc3"
        );
        assert!(normalise(Algo::Md5, "abc-1").is_err());
        assert!(normalise(Algo::Sha256, "5eb63bbbe01eeed093cb22bb8f5acdc3").is_err());
    }
}
