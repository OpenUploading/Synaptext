//! Remote listings, one function per `config::Source` kind, and their resolution into dataset-relative
//! files: include/exclude on the source-relative path, then `dest_subdir`, then `paths::safe_relative`.
//! The parsers are pure functions over response text so the tests can feed them canned pages.

use super::hashing::normalise;
use super::manifest::Algo;
use super::net::{enc_component, enc_path, Get};
use crate::config::{Dataset, Source};
use crate::paths::safe_relative;
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeMap;

pub const OSF_API: &str = "https://api.osf.io/v2";
pub const DRYAD: &str = "https://datadryad.org";
pub const HF_DEFAULT: &str = "https://huggingface.co";

/// One file as a source lists it, before filters and `dest_subdir`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Listed {
    /// Path relative to the source (S3 key after `strip_prefix`, OSF path under the folder, repo path, ...).
    pub rel: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub md5: Option<String>,
    pub url: String,
}

/// A file of the dataset: where it goes and what to expect.
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFile {
    /// Dataset-relative path (safe).
    pub path: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub md5: Option<String>,
    pub url: String,
    /// Environment variable holding a bearer token for the download (Dryad).
    pub token_env: Option<String>,
    /// Environment variables holding a Dryad API application's client id and secret, from which a token is minted
    /// for each download request when `token_env` is unset.
    pub client_env: Option<(String, String)>,
}

/// Whether the environment variable `v` is set to something other than blanks.
pub fn env_set(v: &str) -> bool {
    std::env::var(v).is_ok_and(|t| !t.trim().is_empty())
}

impl RemoteFile {
    /// Whether the credentials the download needs are in the environment: its token variable, or both client
    /// variables. True for a file that needs none.
    pub fn credentials_set(&self) -> bool {
        match &self.token_env {
            None => true,
            Some(t) => env_set(t) || self.client_env.as_ref().is_some_and(|(i, s)| env_set(i) && env_set(s)),
        }
    }
    /// The variables to name when the credentials are missing: `$TOKEN` or `$TOKEN (or $ID and $SECRET)`.
    pub fn credentials_wanted(&self) -> String {
        match (&self.token_env, &self.client_env) {
            (None, _) => String::new(),
            (Some(t), None) => format!("${t}"),
            (Some(t), Some((i, s))) => format!("${t} (or ${i} and ${s})"),
        }
    }
    /// sha256 if known, else md5, else size only.
    pub fn algo(&self) -> Algo {
        if self.sha256.is_some() {
            Algo::Sha256
        } else if self.md5.is_some() {
            Algo::Md5
        } else {
            Algo::Size
        }
    }
    pub fn expected_hash(&self) -> Option<&str> {
        self.sha256.as_deref().or(self.md5.as_deref())
    }
}

/// Short description of a source for progress lines.
pub fn describe(src: &Source) -> String {
    match src {
        Source::S3 { bucket_url, prefix, .. } => format!("s3 {bucket_url} {prefix}"),
        Source::Osf { node, folder, .. } => format!("osf {node}/{folder}"),
        Source::Hf { repo, revision, .. } => format!("hf {repo}@{}", &revision[..revision.len().min(12)]),
        Source::Dryad { doi, .. } => format!("dryad {doi}"),
        Source::Http { file, .. } => format!("http ({} explicit files)", file.len()),
    }
}

/// Lists one source.
pub fn list(get: &dyn Get, src: &Source) -> Result<Vec<Listed>> {
    match src {
        Source::S3 { bucket_url, prefix, strip_prefix, .. } => list_s3(get, bucket_url, prefix, strip_prefix),
        Source::Osf { node, folder, recursive, .. } => list_osf(get, node, folder, *recursive),
        Source::Hf { repo, repo_type, revision, endpoint, .. } => {
            let ep = hf_endpoint(endpoint.as_deref(), std::env::var("HF_ENDPOINT").ok().as_deref());
            list_hf(get, &ep, repo, repo_type, revision)
        }
        Source::Dryad { doi, .. } => list_dryad(get, DRYAD, doi),
        Source::Http { file, .. } => Ok(file
            .iter()
            .map(|f| Listed {
                rel: f.path.clone(),
                size: f.size,
                sha256: f.sha256.clone(),
                md5: f.md5.clone(),
                url: f.url.clone(),
            })
            .collect()),
    }
}

/// Applies a source's filters and `dest_subdir`, checks every path, and attaches the download credentials.
pub fn resolve_source(src: &Source, listed: Vec<Listed>) -> Result<(Vec<RemoteFile>, usize)> {
    let (inc, exc) = src.filters();
    let compile = |v: &[String]| -> Result<Vec<Regex>> {
        v.iter().map(|r| Regex::new(r).with_context(|| format!("bad regex {r:?}"))).collect()
    };
    let (inc, exc) = (compile(inc)?, compile(exc)?);
    let (token_env, client_env) = match src {
        Source::Dryad { token_env, client_id_env, client_secret_env, .. } => {
            let client = match (client_id_env, client_secret_env) {
                (Some(i), Some(s)) => Some((i.clone(), s.clone())),
                (None, None) => None,
                _ => bail!("a dryad source sets client_id_env and client_secret_env together, or neither"),
            };
            (Some(token_env.clone()), client)
        }
        _ => (None, None),
    };
    let sub = src.dest_subdir().trim_end_matches('/');
    let mut out = Vec::new();
    let mut dropped = 0;
    for l in listed {
        let keep =
            (inc.is_empty() || inc.iter().any(|r| r.is_match(&l.rel))) && !exc.iter().any(|r| r.is_match(&l.rel));
        if !keep {
            dropped += 1;
            continue;
        }
        let path = if sub.is_empty() { l.rel.clone() } else { format!("{sub}/{}", l.rel) };
        check_path(&path)?;
        let sha256 =
            l.sha256.as_deref().map(|h| normalise(Algo::Sha256, h)).transpose().with_context(|| path.clone())?;
        let md5 = l.md5.as_deref().map(|h| normalise(Algo::Md5, h)).transpose().with_context(|| path.clone())?;
        out.push(RemoteFile {
            path,
            size: l.size,
            sha256,
            md5,
            url: l.url,
            token_env: token_env.clone(),
            client_env: client_env.clone(),
        });
    }
    Ok((out, dropped))
}

/// Merges the resolved files of all sources; a path listed twice is an error. Sorted by path.
pub fn merge(per_source: Vec<Vec<RemoteFile>>) -> Result<Vec<RemoteFile>> {
    let mut all = BTreeMap::new();
    for f in per_source.into_iter().flatten() {
        if let Some(prev) = all.insert(f.path.clone(), f) {
            bail!("path {:?} is listed by more than one source (or twice by one)", prev.path);
        }
    }
    Ok(all.into_values().collect())
}

/// Lists and resolves every source of a dataset, printing one line per source.
pub fn list_dataset(get: &dyn Get, ds: &Dataset) -> Result<Vec<RemoteFile>> {
    let n = ds.sources.len();
    let mut per = Vec::new();
    for (i, src) in ds.sources.iter().enumerate() {
        let what = describe(src);
        let listed = list(get, src).with_context(|| format!("listing source {}/{n} ({what})", i + 1))?;
        let total = listed.len();
        let (files, dropped) = resolve_source(src, listed).with_context(|| format!("source {}/{n} ({what})", i + 1))?;
        let bytes: u64 = files.iter().filter_map(|f| f.size).sum();
        let extra = if dropped > 0 { format!(" ({total} listed, {dropped} filtered out)") } else { String::new() };
        println!("source {}/{n} {what}: {} files, {}{extra}", i + 1, files.len(), super::human(bytes));
        per.push(files);
    }
    merge(per)
}

/// Dataset-relative path checks: `safe_relative`, and nothing that would break the TSV manifest.
pub fn check_path(p: &str) -> Result<()> {
    safe_relative(p)?;
    if p.contains(['\t', '\n', '\r']) {
        bail!("path {p:?} contains a tab or newline");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ S3

#[derive(Debug, PartialEq)]
pub struct S3Page {
    /// (key, size, ETag) with the XML entities decoded and the quotes removed from the ETag.
    pub objects: Vec<(String, u64, String)>,
    pub next_token: Option<String>,
}

pub fn xml_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(j) = rest.find(';') else { break };
        let ent = &rest[1..j];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => ent
                .strip_prefix("#x")
                .or_else(|| ent.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &rest[j + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

pub fn parse_s3_page(xml: &str) -> Result<S3Page> {
    let tag = |name: &str, s: &str| -> Option<String> {
        let open = format!("<{name}>");
        let close = format!("</{name}>");
        let a = s.find(&open)? + open.len();
        let b = a + s[a..].find(&close)?;
        Some(xml_unescape(&s[a..b]))
    };
    if xml.contains("<Error>") {
        bail!("S3 error {}: {}", tag("Code", xml).unwrap_or_default(), tag("Message", xml).unwrap_or_default());
    }
    if !xml.contains("<ListBucketResult") {
        bail!("not an S3 ListBucketResult: {:?}", xml.chars().take(200).collect::<String>());
    }
    let contents = Regex::new(r"(?s)<Contents>(.*?)</Contents>").unwrap();
    let mut objects = Vec::new();
    for c in contents.captures_iter(xml) {
        let blk = &c[1];
        let key = tag("Key", blk).context("S3 <Contents> without <Key>")?;
        let size: u64 = tag("Size", blk).context("S3 <Contents> without <Size>")?.trim().parse()?;
        let etag = tag("ETag", blk).unwrap_or_default().trim().trim_matches('"').to_string();
        objects.push((key, size, etag));
    }
    let truncated = tag("IsTruncated", xml).is_some_and(|v| v.trim() == "true");
    let next_token = tag("NextContinuationToken", xml).filter(|t| !t.is_empty());
    if truncated && next_token.is_none() {
        bail!("S3 listing is truncated but has no NextContinuationToken");
    }
    Ok(S3Page { objects, next_token: if truncated { next_token } else { None } })
}

/// The ETag is the object's md5 only for single-part uploads: 32 hex digits, no `-N` part count.
pub fn etag_md5(etag: &str) -> Option<String> {
    let e = etag.trim().trim_matches('"');
    (e.len() == 32 && e.chars().all(|c| c.is_ascii_hexdigit())).then(|| e.to_ascii_lowercase())
}

pub fn list_s3(get: &dyn Get, bucket_url: &str, prefix: &str, strip_prefix: &str) -> Result<Vec<Listed>> {
    let base = bucket_url.trim_end_matches('/');
    let mut out = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..100_000 {
        let mut url = format!("{base}?list-type=2&prefix={}", enc_component(prefix));
        if let Some(t) = &token {
            url.push_str(&format!("&continuation-token={}", enc_component(t)));
        }
        let page = parse_s3_page(&get.get(&url)?.body).with_context(|| format!("parsing {url}"))?;
        for (key, size, etag) in page.objects {
            if key.ends_with('/') {
                continue; // folder marker
            }
            let rel = key
                .strip_prefix(strip_prefix)
                .with_context(|| format!("S3 key {key:?} does not start with strip_prefix {strip_prefix:?}"))?;
            out.push(Listed {
                rel: rel.to_string(),
                size: Some(size),
                sha256: None,
                md5: etag_md5(&etag),
                url: format!("{base}/{}", enc_path(&key)),
            });
        }
        match page.next_token {
            Some(t) => token = Some(t),
            None => return Ok(out),
        }
    }
    bail!("S3 listing of {prefix:?} did not end")
}

// ----------------------------------------------------------------------------------------------- OSF

#[derive(Debug, PartialEq)]
pub struct OsfPage {
    pub files: Vec<Listed>,
    /// (folder name, URL listing its children).
    pub folders: Vec<(String, String)>,
    pub next: Option<String>,
}

fn s<'a>(v: &'a Value, ptr: &str) -> Option<&'a str> {
    v.pointer(ptr).and_then(Value::as_str)
}

pub fn parse_osf_page(json: &str) -> Result<OsfPage> {
    let v: Value = serde_json::from_str(json).context("OSF response is not JSON")?;
    let data = v.get("data").and_then(Value::as_array).context("OSF response without a data array")?;
    let mut page = OsfPage { files: vec![], folders: vec![], next: s(&v, "/links/next").map(str::to_string) };
    for item in data {
        let name = s(item, "/attributes/name").context("OSF entry without attributes.name")?.to_string();
        if name.contains('/') {
            bail!("OSF name {name:?} contains '/'");
        }
        match s(item, "/attributes/kind") {
            Some("file") => {
                let url =
                    s(item, "/links/download").with_context(|| format!("OSF file {name:?} has no download link"))?;
                let hash = |k: &str| {
                    s(item, &format!("/attributes/extra/hashes/{k}")).filter(|h| !h.is_empty()).map(str::to_string)
                };
                page.files.push(Listed {
                    size: item.pointer("/attributes/size").and_then(Value::as_u64),
                    sha256: hash("sha256"),
                    md5: hash("md5"),
                    url: url.to_string(),
                    rel: name,
                });
            }
            Some("folder") => {
                let href = s(item, "/relationships/files/links/related/href")
                    .with_context(|| format!("OSF folder {name:?} has no files link"))?;
                page.folders.push((name, href.to_string()));
            }
            k => bail!("OSF entry {name:?} has unexpected kind {k:?}"),
        }
    }
    Ok(page)
}

fn with_page_size(url: &str) -> String {
    if url.contains("page%5Bsize%5D=") || url.contains("page[size]=") {
        url.to_string()
    } else {
        format!("{url}{}page%5Bsize%5D=100", if url.contains('?') { '&' } else { '?' })
    }
}

pub fn list_osf(get: &dyn Get, node: &str, folder: &str, recursive: bool) -> Result<Vec<Listed>> {
    let folder = folder.trim_matches('/');
    let root = if folder.is_empty() {
        format!("{OSF_API}/nodes/{node}/files/osfstorage/")
    } else {
        format!("{OSF_API}/nodes/{node}/files/osfstorage/{folder}/")
    };
    let mut out = Vec::new();
    let mut queue = vec![(String::new(), with_page_size(&root), 0usize)];
    while let Some((prefix, first, depth)) = queue.pop() {
        let mut url = Some(first);
        while let Some(u) = url {
            let page = parse_osf_page(&get.get(&u)?.body).with_context(|| format!("parsing {u}"))?;
            for mut f in page.files {
                f.rel = format!("{prefix}{}", f.rel);
                out.push(f);
            }
            if recursive {
                if depth >= 32 {
                    bail!("OSF folders nested deeper than 32 levels under {root}");
                }
                for (name, href) in page.folders {
                    queue.push((format!("{prefix}{name}/"), with_page_size(&href), depth + 1));
                }
            }
            url = page.next;
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ HF

/// Endpoint precedence: the source's `endpoint`, else `HF_ENDPOINT`, else huggingface.co.
pub fn hf_endpoint(source: Option<&str>, env: Option<&str>) -> String {
    source
        .filter(|s| !s.trim().is_empty())
        .or(env.filter(|s| !s.trim().is_empty()))
        .unwrap_or(HF_DEFAULT)
        .trim()
        .trim_end_matches('/')
        .to_string()
}

/// `rel="next"` target of a Link header.
pub fn link_next(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (url, params) = part.split_once(';')?;
        let is_next = params.split(';').any(|p| {
            let p = p.trim().replace(' ', "");
            p == "rel=\"next\"" || p == "rel=next"
        });
        let url = url.trim();
        (is_next && url.starts_with('<') && url.ends_with('>')).then(|| url[1..url.len() - 1].to_string())
    })
}

/// (path, size, sha256 for LFS files) of the file entries of one tree page.
pub fn parse_hf_page(json: &str) -> Result<Vec<(String, u64, Option<String>)>> {
    let v: Value = serde_json::from_str(json).context("HF tree response is not JSON")?;
    let arr = v
        .as_array()
        .with_context(|| format!("HF tree response is not a list: {}", json.chars().take(200).collect::<String>()))?;
    let mut out = Vec::new();
    for e in arr {
        if s(e, "/type") != Some("file") {
            continue;
        }
        let path = s(e, "/path").context("HF entry without path")?.to_string();
        let size = e.get("size").and_then(Value::as_u64).with_context(|| format!("HF file {path:?} without size"))?;
        let sha = s(e, "/lfs/oid").map(|o| o.strip_prefix("sha256:").unwrap_or(o).to_string());
        out.push((path, size, sha));
    }
    Ok(out)
}

pub fn list_hf(get: &dyn Get, endpoint: &str, repo: &str, repo_type: &str, revision: &str) -> Result<Vec<Listed>> {
    let (api_kind, url_prefix) = match repo_type {
        "dataset" => ("datasets", format!("{endpoint}/datasets/{repo}")),
        "model" => ("models", format!("{endpoint}/{repo}")),
        other => bail!("hf repo_type must be dataset or model, not {other:?}"),
    };
    let rev = enc_component(revision);
    let mut url = Some(format!("{endpoint}/api/{api_kind}/{repo}/tree/{rev}?recursive=true"));
    let mut out = Vec::new();
    let mut pages = 0;
    while let Some(u) = url {
        pages += 1;
        if pages > 10_000 {
            bail!("HF listing of {repo} did not end");
        }
        let page = get.get(&u)?;
        for (path, size, sha256) in parse_hf_page(&page.body).with_context(|| format!("parsing {u}"))? {
            let url = format!("{url_prefix}/resolve/{rev}/{}", enc_path(&path));
            out.push(Listed { rel: path, size: Some(size), sha256, md5: None, url });
        }
        url = page.link.as_deref().and_then(link_next);
    }
    Ok(out)
}

// --------------------------------------------------------------------------------------------- Dryad

fn absolute(base: &str, href: &str) -> String {
    if href.starts_with("http://") || href.starts_with("https://") {
        href.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), href.trim_start_matches('/'))
    }
}

/// (versionNumber, files href) of each version on one page.
pub type DryadVersions = Vec<(u64, String)>;

/// The versions of one versions page, and the next page.
pub fn parse_dryad_versions(json: &str) -> Result<(DryadVersions, Option<String>)> {
    let v: Value = serde_json::from_str(json).context("Dryad response is not JSON")?;
    let mut out = Vec::new();
    for ver in v.pointer("/_embedded/stash:versions").and_then(Value::as_array).into_iter().flatten() {
        let n = ver.get("versionNumber").and_then(Value::as_u64).context("Dryad version without versionNumber")?;
        let files = s(ver, "/_links/stash:files/href").context("Dryad version without a stash:files link")?;
        out.push((n, files.to_string()));
    }
    Ok((out, s(&v, "/_links/next/href").map(str::to_string)))
}

/// Files of one files page (download hrefs as given, usually relative), and the next page.
pub fn parse_dryad_files(json: &str) -> Result<(Vec<Listed>, Option<String>)> {
    let v: Value = serde_json::from_str(json).context("Dryad response is not JSON")?;
    let mut out = Vec::new();
    for f in v.pointer("/_embedded/stash:files").and_then(Value::as_array).into_iter().flatten() {
        let path = s(f, "/path").context("Dryad file without path")?.to_string();
        if s(f, "/status") == Some("deleted") {
            continue;
        }
        let url =
            s(f, "/_links/stash:download/href").with_context(|| format!("Dryad file {path:?} has no download link"))?;
        let digest = s(f, "/digest").filter(|d| !d.is_empty()).map(str::to_string);
        let kind = s(f, "/digestType").unwrap_or("").to_ascii_lowercase().replace('-', "");
        let (sha256, md5) = match kind.as_str() {
            "sha256" => (digest, None),
            "md5" => (None, digest),
            _ => (None, None),
        };
        out.push(Listed { size: f.get("size").and_then(Value::as_u64), sha256, md5, url: url.to_string(), rel: path });
    }
    Ok((out, s(&v, "/_links/next/href").map(str::to_string)))
}

pub fn list_dryad(get: &dyn Get, base: &str, doi: &str) -> Result<Vec<Listed>> {
    let doi = if doi.starts_with("doi:") { doi.to_string() } else { format!("doi:{doi}") };
    let mut versions = Vec::new();
    let mut url = Some(format!("{}/api/v2/datasets/{}/versions", base.trim_end_matches('/'), enc_component(&doi)));
    while let Some(u) = url.take() {
        let (v, next) = parse_dryad_versions(&get.get(&u)?.body).with_context(|| format!("parsing {u}"))?;
        versions.extend(v);
        url = next.map(|n| absolute(base, &n)).filter(|n| *n != u);
    }
    let (num, files_href) =
        versions.into_iter().max_by_key(|(n, _)| *n).with_context(|| format!("Dryad {doi} has no versions"))?;
    let mut out = Vec::new();
    let mut url = Some(absolute(base, &files_href));
    while let Some(u) = url.take() {
        let (files, next) = parse_dryad_files(&get.get(&u)?.body).with_context(|| format!("parsing {u}"))?;
        out.extend(files.into_iter().map(|mut f| {
            f.url = absolute(base, &f.url);
            f
        }));
        url = next.map(|n| absolute(base, &n)).filter(|n| *n != u);
    }
    if out.is_empty() {
        bail!("Dryad {doi} version {num} lists no files");
    }
    Ok(out)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::config::HttpFile;
    use crate::fetch::net::Page;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Canned pages keyed by URL; records the URLs requested.
    pub struct Canned {
        pub pages: HashMap<String, (String, Option<String>)>,
        pub seen: Mutex<Vec<String>>,
    }
    impl Canned {
        pub fn new(pages: &[(&str, &str, Option<&str>)]) -> Self {
            Self {
                pages: pages.iter().map(|(u, b, l)| (u.to_string(), (b.to_string(), l.map(str::to_string)))).collect(),
                seen: Mutex::new(vec![]),
            }
        }
    }
    impl Get for Canned {
        fn get(&self, url: &str) -> Result<Page> {
            self.seen.lock().unwrap().push(url.to_string());
            let (body, link) = self.pages.get(url).with_context(|| format!("no canned page for {url}"))?;
            Ok(Page { body: body.clone(), link: link.clone() })
        }
    }

    const S3_P1: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>openneuro.org</Name><Prefix>ds1/derivatives/</Prefix><NextContinuationToken>tok/+1==</NextContinuationToken><KeyCount>2</KeyCount><MaxKeys>2</MaxKeys><IsTruncated>true</IsTruncated><Contents><Key>ds1/derivatives/sub-01/a.fif</Key><LastModified>2021-04-17T19:51:48.000Z</LastModified><ETag>&quot;B751387F4E5EA882834699E563D8B187&quot;</ETag><Size>4240275</Size><StorageClass>STANDARD</StorageClass></Contents><Contents><Key>ds1/derivatives/</Key><ETag>&quot;d41d8cd98f00b204e9800998ecf8427e&quot;</ETag><Size>0</Size></Contents></ListBucketResult>"#;
    const S3_P2: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated><Contents><Key>ds1/derivatives/R&amp;D notes/b&lt;1&gt;.txt</Key><ETag>&quot;0a1b2c3d4e5f60718293a4b5c6d7e8f9-12&quot;</ETag><Size>123</Size></Contents></ListBucketResult>"#;

    #[test]
    fn s3_continuation_multipart_and_entities() {
        let base = "https://s3.amazonaws.com/openneuro.org";
        let u1 = format!("{base}?list-type=2&prefix=ds1%2Fderivatives%2F");
        let u2 = format!("{u1}&continuation-token=tok%2F%2B1%3D%3D");
        let g = Canned::new(&[(&u1, S3_P1, None), (&u2, S3_P2, None)]);
        let files = list_s3(&g, &format!("{base}/"), "ds1/derivatives/", "ds1/").unwrap();
        assert_eq!(*g.seen.lock().unwrap(), vec![u1, u2]);
        assert_eq!(files.len(), 2, "folder marker skipped");
        assert_eq!(files[0].rel, "derivatives/sub-01/a.fif");
        assert_eq!(files[0].size, Some(4240275));
        assert_eq!(files[0].md5.as_deref(), Some("b751387f4e5ea882834699e563d8b187"));
        assert_eq!(files[0].url, format!("{base}/ds1/derivatives/sub-01/a.fif"));
        assert_eq!(files[1].rel, "derivatives/R&D notes/b<1>.txt");
        assert_eq!(files[1].md5, None, "multipart ETag gives size-only verification");
        assert_eq!(files[1].url, format!("{base}/ds1/derivatives/R%26D%20notes/b%3C1%3E.txt"));
        assert!(list_s3(&g, base, "ds1/derivatives/", "other/").is_err(), "strip_prefix must match");
        assert!(parse_s3_page("<Error><Code>AccessDenied</Code><Message>no</Message></Error>").is_err());
        assert!(parse_s3_page("<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>").is_err());
        assert_eq!(xml_unescape("a&amp;b &#65;&#x42; &bogus; &"), "a&b AB &bogus; &");
        assert_eq!(etag_md5("\"abc\""), None);
    }

    fn osf_file(name: &str, size: u64, md5: &str, sha: &str, guid: &str) -> String {
        format!(
            r#"{{"id":"x","type":"files","attributes":{{"name":"{name}","kind":"file","size":{size},"materialized_path":"/f/{name}","extra":{{"hashes":{{"md5":"{md5}","sha256":"{sha}"}},"downloads":3}}}},"links":{{"download":"https://osf.io/download/{guid}/"}}}}"#
        )
    }

    #[test]
    fn osf_pages_hashes_and_recursion() {
        let root = "https://api.osf.io/v2/nodes/q3zws/files/osfstorage/F1/?page%5Bsize%5D=100";
        let p2 = "https://api.osf.io/v2/nodes/q3zws/files/osfstorage/F1/?page=2&page%5Bsize%5D=100";
        let sub = "https://api.osf.io/v2/nodes/q3zws/files/osfstorage/F2/?page%5Bsize%5D=100";
        let md5 = "814272de7b10457bcf8794efc6b57941";
        let sha = "50611c9b0ea1846e0c409dcb3014137d1bc2c1992c4d44d3796701aae5b78273";
        let folder = r#"{"id":"F2","attributes":{"name":"Matlab files","kind":"folder"},"relationships":{"files":{"links":{"related":{"href":"https://api.osf.io/v2/nodes/q3zws/files/osfstorage/F2/"}}}}}"#;
        let page1 = format!(
            r#"{{"data":[{},{folder}],"links":{{"next":"{p2}","meta":{{"total":3}}}}}}"#,
            osf_file("a.csv", 6855, md5, sha, "yj4ex")
        );
        let page2 = format!(r#"{{"data":[{}],"links":{{"next":null}}}}"#, osf_file("b.csv", 10, md5, "", "b1"));
        let subp =
            format!(r#"{{"data":[{}],"links":{{"next":null}}}}"#, osf_file("resultsZAB_SR.mat", 99, md5, sha, "s1"));
        let g = Canned::new(&[(root, &page1, None), (p2, &page2, None), (sub, &subp, None)]);
        let flat = list_osf(&g, "q3zws", "F1", false).unwrap();
        assert_eq!(flat.iter().map(|f| f.rel.as_str()).collect::<Vec<_>>(), ["a.csv", "b.csv"]);
        assert_eq!(flat[0].sha256.as_deref(), Some(sha));
        assert_eq!(flat[0].md5.as_deref(), Some(md5));
        assert_eq!(flat[0].url, "https://osf.io/download/yj4ex/");
        assert_eq!(flat[1].sha256, None, "empty hash is unknown");
        let mut deep: Vec<_> = list_osf(&g, "q3zws", "F1", true).unwrap().into_iter().map(|f| f.rel).collect();
        deep.sort();
        assert_eq!(deep, ["Matlab files/resultsZAB_SR.mat", "a.csv", "b.csv"]);
        assert!(parse_osf_page(r#"{"data":[{"attributes":{"name":"x","kind":"file"},"links":{}}]}"#).is_err());
    }

    #[test]
    fn hf_link_pagination_and_lfs() {
        let ep = "https://hf-mirror.example";
        let u1 = format!("{ep}/api/datasets/pnpl/LibriBrain/tree/abc123?recursive=true");
        let u2 = format!(
            "{ep}/api/datasets/pnpl/LibriBrain/tree/abc123?expand=false&recursive=true&limit=1000&cursor=Zz%3D%3D"
        );
        let lfs = "24098aa3a8d1b65902d0cb9ce2c393eaf7327c46b676e04fee2b50914da607c3";
        let p1 = format!(
            r#"[{{"type":"directory","oid":"5e","size":0,"path":"Sherlock1"}},
                {{"type":"file","oid":"d1","size":375462715,"lfs":{{"oid":"{lfs}","size":375462715,"pointerSize":134}},"path":"Sherlock1/derivatives/serialised/sub-0_ses-1_proc-bads+sss_meg.h5"}}]"#
        );
        let p2 = r#"[{"type":"file","oid":"e2","size":26883,"path":"metadata/channels.tsv"}]"#;
        let link = format!(r#"<{u2}>; rel="next""#);
        let g = Canned::new(&[(&u1, &p1, Some(&link)), (&u2, p2, None)]);
        let files = list_hf(&g, ep, "pnpl/LibriBrain", "dataset", "abc123").unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].sha256.as_deref(), Some(lfs));
        assert_eq!(
            files[0].url,
            format!("{ep}/datasets/pnpl/LibriBrain/resolve/abc123/Sherlock1/derivatives/serialised/sub-0_ses-1_proc-bads%2Bsss_meg.h5")
        );
        assert_eq!(
            (files[1].rel.as_str(), files[1].size, files[1].sha256.clone()),
            ("metadata/channels.tsv", Some(26883), None)
        );
        let m = list_hf(
            &Canned::new(&[("https://h/api/models/o/m/tree/r?recursive=true", "[]", None)]),
            "https://h",
            "o/m",
            "model",
            "r",
        );
        assert!(m.unwrap().is_empty());
        assert_eq!(
            link_next(r#"<https://a/1>; rel="prev", <https://a/3>; rel="next""#).as_deref(),
            Some("https://a/3")
        );
        assert_eq!(link_next(r#"<https://a/1>; rel="prev""#), None);
        assert_eq!(hf_endpoint(None, None), HF_DEFAULT);
        assert_eq!(hf_endpoint(None, Some("https://hf-mirror.com/")), "https://hf-mirror.com");
        assert_eq!(hf_endpoint(Some("https://x.example"), Some("https://hf-mirror.com")), "https://x.example");
        assert_eq!(hf_endpoint(Some(""), Some("")), HF_DEFAULT);
    }

    #[test]
    fn dryad_latest_version_digests_and_pages() {
        let base = "https://datadryad.org";
        let vurl = format!("{base}/api/v2/datasets/doi%3A10.5061%2Fdryad.dncjsxm85/versions");
        let versions = r#"{"_links":{"self":{"href":"/api/v2/datasets/doi:10.5061%2Fdryad.dncjsxm85/versions"}},"count":2,
            "_embedded":{"stash:versions":[
              {"_links":{"stash:files":{"href":"/api/v2/versions/374060/files"}},"versionNumber":5},
              {"_links":{"stash:files":{"href":"/api/v2/versions/321248/files"}},"versionNumber":3}]}}"#;
        let f1 = r#"{"_links":{"next":{"href":"/api/v2/versions/374060/files?page=2"}},"_embedded":{"stash:files":[
              {"_links":{"stash:download":{"href":"/api/v2/files/4150353/download"}},"path":"README.md","size":3183,
               "digest":"3516E6C4C20CFC8C66E5B73FE70474208093CE807034F32F1500087622908E70","digestType":"sha-256","status":"created"},
              {"_links":{"stash:download":{"href":"/api/v2/files/9/download"}},"path":"old.zip","size":1,"status":"deleted"}]}}"#;
        let f2 = r#"{"_links":{},"_embedded":{"stash:files":[
              {"_links":{"stash:download":{"href":"/api/v2/files/4150350/download"}},"path":"t15_copyTask_neuralData.zip",
               "size":11051034483,"digest":"0a1b2c3d4e5f60718293a4b5c6d7e8f9","digestType":"md5","status":"copied"}]}}"#;
        let g = Canned::new(&[
            (&vurl, versions, None),
            ("https://datadryad.org/api/v2/versions/374060/files", f1, None),
            ("https://datadryad.org/api/v2/versions/374060/files?page=2", f2, None),
        ]);
        let files = list_dryad(&g, base, "10.5061/dryad.dncjsxm85").unwrap();
        assert_eq!(files.len(), 2, "deleted file skipped; version 5 chosen over 3");
        assert_eq!(files[0].rel, "README.md");
        assert_eq!(files[0].url, "https://datadryad.org/api/v2/files/4150353/download");
        assert!(files[0].sha256.is_some() && files[0].md5.is_none());
        assert_eq!(files[1].md5.as_deref(), Some("0a1b2c3d4e5f60718293a4b5c6d7e8f9"));
        assert_eq!(files[1].size, Some(11051034483));
    }

    fn http_source(paths: &[&str], sub: &str) -> Source {
        Source::Http {
            dest_subdir: sub.into(),
            file: paths
                .iter()
                .map(|p| HttpFile {
                    url: format!("https://x/{p}"),
                    path: p.to_string(),
                    size: Some(1),
                    sha256: None,
                    md5: None,
                })
                .collect(),
        }
    }

    #[test]
    fn filters_subdirs_and_duplicates() {
        let src = Source::S3 {
            bucket_url: "b".into(),
            prefix: "p".into(),
            strip_prefix: String::new(),
            dest_subdir: "openneuro".into(),
            include: vec![r"\.hf5$".into(), r"TextGrids/".into()],
            exclude: vec![r"/(wheretheressmoke|fromboyhoodtofatherhood)\.hf5$".into()],
        };
        let l = |rel: &str| Listed { rel: rel.into(), size: Some(1), url: format!("u/{rel}"), ..Default::default() };
        let listed = vec![
            l("ds/UTS01/alternateithicatom.hf5"),
            l("ds/UTS01/wheretheressmoke.hf5"),
            l("ds/UTS01/fromboyhoodtofatherhood.hf5"),
            l("ds/TextGrids/a.TextGrid"),
            l("ds/README"),
        ];
        let (files, dropped) = resolve_source(&src, listed).unwrap();
        assert_eq!(dropped, 3);
        assert_eq!(
            files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            ["openneuro/ds/UTS01/alternateithicatom.hf5", "openneuro/ds/TextGrids/a.TextGrid"]
        );
        // Filters see the source-relative path, not the dest_subdir: an include on "openneuro" matches nothing.
        let src2 = Source::Dryad {
            doi: "d".into(),
            token_env: "DRYAD_TOKEN".into(),
            client_id_env: None,
            client_secret_env: None,
            dest_subdir: "x".into(),
            include: vec!["^x/".into()],
            exclude: vec![],
        };
        assert!(resolve_source(&src2, vec![l("a")]).unwrap().0.is_empty());
        let dryad = |id: Option<&str>, secret: Option<&str>| Source::Dryad {
            doi: "d".into(),
            token_env: "DRYAD_TOKEN".into(),
            client_id_env: id.map(str::to_string),
            client_secret_env: secret.map(str::to_string),
            dest_subdir: "x".into(),
            include: vec![],
            exclude: vec![],
        };
        let (f, _) = resolve_source(&dryad(None, None), vec![l("a")]).unwrap();
        assert_eq!(f[0].token_env.as_deref(), Some("DRYAD_TOKEN"));
        assert_eq!(f[0].client_env, None);
        assert_eq!(f[0].credentials_wanted(), "$DRYAD_TOKEN");
        assert_eq!(f[0].path, "x/a");
        let (f, _) = resolve_source(&dryad(Some("DRYAD_ID"), Some("DRYAD_SECRET")), vec![l("a")]).unwrap();
        assert_eq!(f[0].client_env, Some(("DRYAD_ID".into(), "DRYAD_SECRET".into())));
        assert_eq!(f[0].credentials_wanted(), "$DRYAD_TOKEN (or $DRYAD_ID and $DRYAD_SECRET)");
        for half in [dryad(Some("DRYAD_ID"), None), dryad(None, Some("DRYAD_SECRET"))] {
            let e = resolve_source(&half, vec![l("a")]).unwrap_err().to_string();
            assert!(e.contains("together, or neither"), "{e}");
        }

        let a = resolve_source(&http_source(&["a.zip"], "zips"), http_parts(&["a.zip"])).unwrap().0;
        let b = resolve_source(&http_source(&["zips/a.zip"], ""), http_parts(&["zips/a.zip"])).unwrap().0;
        assert!(merge(vec![a.clone(), b]).is_err(), "same final path from two sources");
        let c = resolve_source(&http_source(&["b.zip"], "zips"), http_parts(&["b.zip"])).unwrap().0;
        let m = merge(vec![c, a]).unwrap();
        assert_eq!(m.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["zips/a.zip", "zips/b.zip"]);
    }

    #[test]
    fn credentials_are_set_by_the_token_or_by_both_client_variables() {
        // PATH is set in every environment; the other names are set in none.
        let f = |token: Option<&str>, client: Option<(&str, &str)>| RemoteFile {
            path: "a".into(),
            size: None,
            sha256: None,
            md5: None,
            url: "u".into(),
            token_env: token.map(str::to_string),
            client_env: client.map(|(i, s)| (i.to_string(), s.to_string())),
        };
        let unset = "SYNAPTEXT_TEST_VARIABLE_THAT_IS_NOT_SET";
        assert!(f(None, None).credentials_set());
        assert!(f(Some("PATH"), None).credentials_set());
        assert!(!f(Some(unset), None).credentials_set());
        assert!(f(Some(unset), Some(("PATH", "PATH"))).credentials_set());
        assert!(!f(Some(unset), Some(("PATH", unset))).credentials_set());
        assert!(!f(Some(unset), Some((unset, "PATH"))).credentials_set());
    }

    fn http_parts(paths: &[&str]) -> Vec<Listed> {
        let g = Canned::new(&[]);
        list(&g, &http_source(paths, "")).unwrap()
    }

    #[test]
    fn unsafe_and_malformed_paths_are_rejected() {
        let src = http_source(&[], "");
        for bad in ["../etc/passwd", "/abs", "a/../../b", "a//b", "./a", "a/./b", "tab\there", "new\nline", ""] {
            let l = Listed { rel: bad.into(), size: Some(1), url: "u".into(), ..Default::default() };
            assert!(resolve_source(&src, vec![l]).is_err(), "{bad:?} accepted");
        }
        let src = Source::Osf {
            node: "n".into(),
            folder: "f".into(),
            dest_subdir: "../up".into(),
            recursive: false,
            include: vec![],
            exclude: vec![],
        };
        let l = Listed { rel: "a".into(), size: Some(1), url: "u".into(), ..Default::default() };
        assert!(resolve_source(&src, vec![l.clone()]).is_err(), "unsafe dest_subdir");
        let bad_hash = Listed { md5: Some("xyz".into()), ..l };
        assert!(resolve_source(&http_source(&[], ""), vec![bad_hash]).is_err());
    }
}
