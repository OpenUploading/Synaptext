//! HTTP plumbing: agents with the configured timeouts, listing GETs with retries and exponential backoff,
//! ranged GETs for downloads (with the bearer-token rule for Dryad), and small URL helpers.

use crate::config::FetchConfig;
use anyhow::{bail, Result};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use std::time::Duration;

/// One listing response: the body and the `Link` header (HuggingFace paginates with it).
pub struct Page {
    pub body: String,
    pub link: Option<String>,
}

/// Source of listing pages. `Net` is the real one; tests substitute canned pages.
pub trait Get: Sync {
    fn get(&self, url: &str) -> Result<Page>;
}

pub struct Net {
    agent: ureq::Agent,
    /// Follows no redirects: used for the authenticated first hop so credentials never leave that host.
    noredir: ureq::Agent,
    pub retries: u32,
    /// Where client credentials are sent: always `DRYAD_TOKEN_URL`, except in tests (`with_token_url`).
    token_url: String,
}

const USER_AGENT: &str = concat!("bench-fetch/", env!("CARGO_PKG_VERSION"));

impl Net {
    pub fn new(f: &FetchConfig) -> Self {
        let build = |redirects: u32| {
            ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(f.connect_timeout_s))
                .timeout_read(Duration::from_secs(f.read_timeout_s))
                .redirects(redirects)
                .user_agent(USER_AGENT)
                .build()
        };
        Self { agent: build(8), noredir: build(0), retries: f.retries, token_url: DRYAD_TOKEN_URL.into() }
    }

    /// A local token endpoint for the tests.
    #[cfg(test)]
    pub fn with_token_url(mut self, url: &str) -> Self {
        self.token_url = url.into();
        self
    }

    /// GET `url` asking for bytes from `from` on (no Range header when `from` is 0).
    /// With `bearer`, the token goes only to `url` itself, and only if `token_allowed(url)`: a redirect is
    /// followed by hand, without it. (The caller refuses such a URL first; this is the last line of defence.)
    #[allow(clippy::result_large_err)] // ureq's own error type; the caller needs its Status variant
    pub fn open(&self, url: &str, bearer: Option<&str>, from: u64) -> Result<ureq::Response, ureq::Error> {
        let ranged = |req: ureq::Request| if from > 0 { req.set("Range", &format!("bytes={from}-")) } else { req };
        let Some(token) = bearer.filter(|_| token_allowed(url)) else {
            return ranged(self.agent.get(url)).call();
        };
        let first = ranged(self.noredir.get(url)).set("Authorization", &format!("Bearer {token}")).call()?;
        if (300..400).contains(&first.status()) {
            let Some(loc) = first.header("Location").map(str::to_string) else {
                return Ok(first); // the caller reports the unexpected status
            };
            return ranged(self.agent.get(&resolve_location(url, &loc))).call();
        }
        Ok(first)
    }

    /// A bearer token for Dryad's API, minted from an API application's client id and secret (OAuth client
    /// credentials). They go only to `DRYAD_TOKEN_URL`, in the request body, with no redirect followed; neither they
    /// nor the token ever appear in an error. Err carries whether a retry could help, and the message.
    pub fn mint_dryad_token(&self, id: &str, secret: &str) -> Result<String, (bool, String)> {
        let what = "minting a Dryad token";
        let url = self.token_url.as_str();
        let resp = self.noredir.post(url).set("Accept", "application/json").send_form(&[
            ("grant_type", "client_credentials"),
            ("client_id", id),
            ("client_secret", secret),
        ]);
        match resp {
            Ok(r) if r.status() == 200 => {
                let body = r.into_string().map_err(|e| (true, format!("{what}: reading the response: {e}")))?;
                parse_token_response(&body).map_err(|e| (false, format!("{what}: {e}")))
            }
            Ok(r) => Err((false, format!("{what}: HTTP {} from {url}, not 200", r.status()))),
            Err(ureq::Error::Status(code, r)) => {
                let kind = oauth_error(&r.into_string().unwrap_or_default());
                Err((retryable_status(code), format!("{what}: HTTP {code}{kind} from {url}")))
            }
            Err(e) => Err((true, format!("{what}: {}", redact(&e.to_string())))),
        }
    }
}

/// Dryad's OAuth token endpoint, the one place a client id and secret are sent.
pub const DRYAD_TOKEN_URL: &str = "https://datadryad.org/oauth/token";

/// The `access_token` of an OAuth token response. The message never quotes the body, which may hold a token.
pub fn parse_token_response(body: &str) -> Result<String, String> {
    let v: serde_json::Value = serde_json::from_str(body).map_err(|_| "the response is not JSON".to_string())?;
    match v.get("access_token").and_then(|t| t.as_str()).map(str::trim) {
        Some(t) if !t.is_empty() && !t.chars().any(char::is_whitespace) => Ok(t.to_string()),
        _ => Err("the response holds no access_token".into()),
    }
}

/// ` (invalid_client)` for an OAuth error body whose `error` is a plain code, else nothing: the body is not quoted.
pub fn oauth_error(body: &str) -> String {
    let code = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string));
    match code {
        Some(c) if !c.is_empty() && c.len() <= 40 && c.chars().all(|ch| ch.is_ascii_lowercase() || ch == '_') => {
            format!(" ({c})")
        }
        _ => String::new(),
    }
}

impl Get for Net {
    fn get(&self, url: &str) -> Result<Page> {
        let mut attempt = 0;
        let mut limited = Duration::ZERO; // time spent waiting on HTTP 429 (rate limit) for this request
        loop {
            let err = match self.agent.get(url).set("Accept", "application/json, application/xml;q=0.9").call() {
                Ok(r) => {
                    let link = r.header("Link").map(str::to_string);
                    match r.into_string() {
                        Ok(body) => return Ok(Page { body, link }),
                        Err(e) => format!("reading body: {e}"),
                    }
                }
                Err(ureq::Error::Status(code, r)) => {
                    let retry_after = r.header("Retry-After").and_then(|v| v.trim().parse::<u64>().ok());
                    let body: String = r.into_string().unwrap_or_default().chars().take(300).collect();
                    // A rate limit is not a failure of the request: OSF allows an anonymous client about 100 API
                    // calls an hour, and a recursive listing of a large project needs more. Wait as long as the
                    // server says (else 2 minutes) and ask again, without using up the retry budget, for up to
                    // RATE_LIMIT_PATIENCE in all.
                    if code == 429 && limited < RATE_LIMIT_PATIENCE {
                        let wait = Duration::from_secs(retry_after.unwrap_or(120).clamp(5, 900));
                        eprintln!("  rate limited (HTTP 429) listing {}: waiting {} s", redact(url), wait.as_secs());
                        std::thread::sleep(wait);
                        limited += wait;
                        continue;
                    }
                    if !retryable_status(code) {
                        bail!("GET {}: HTTP {code}: {}", redact(url), redact(body.trim()));
                    }
                    format!("HTTP {code}")
                }
                Err(e) => redact(&e.to_string()),
            };
            attempt += 1;
            if attempt > self.retries {
                bail!("GET {}: {err} (gave up after {attempt} attempts)", redact(url));
            }
            eprintln!("  retry {attempt}/{} listing {}: {err}", self.retries, redact(url));
            std::thread::sleep(backoff(attempt));
        }
    }
}

/// How long one listing request, or one file download, keeps waiting on HTTP 429 before it counts as an error.
pub const RATE_LIMIT_PATIENCE: Duration = Duration::from_secs(2 * 3600);

/// 1, 2, 4, ... seconds, capped at 64.
pub fn backoff(attempt: u32) -> Duration {
    Duration::from_secs(1u64 << attempt.saturating_sub(1).min(6))
}

/// Statuses worth retrying; everything else (401, 403, 404, ...) fails at once.
pub fn retryable_status(code: u16) -> bool {
    matches!(code, 408 | 425 | 429 | 500 | 502 | 503 | 504)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentRange {
    /// `bytes start-end/total` (total `*` = unknown).
    Bytes { start: u64, end: u64, total: Option<u64> },
    /// `bytes */total`, sent with 416.
    Unsatisfied { total: u64 },
}

pub fn parse_content_range(s: &str) -> Option<ContentRange> {
    let rest = s.trim().strip_prefix("bytes")?.trim_start();
    let (range, total) = rest.split_once('/')?;
    let total = total.trim();
    if range.trim() == "*" {
        return Some(ContentRange::Unsatisfied { total: total.parse().ok()? });
    }
    let (a, b) = range.trim().split_once('-')?;
    let (start, end): (u64, u64) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    if end < start {
        return None;
    }
    let total = if total == "*" { None } else { Some(total.parse().ok()?) };
    if total.is_some_and(|t| end >= t) {
        return None;
    }
    Some(ContentRange::Bytes { start, end, total })
}

/// Resolves a `Location` header against the URL that returned it.
pub fn resolve_location(base: &str, loc: &str) -> String {
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return loc.to_string();
    }
    let (scheme, rest) = base.split_once("://").unwrap_or(("https", base));
    if let Some(l) = loc.strip_prefix("//") {
        return format!("{scheme}://{l}");
    }
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if loc.starts_with('/') {
        return format!("{scheme}://{host}{loc}");
    }
    let path = rest[host.len()..].split(['?', '#']).next().unwrap_or("");
    let dir = &path[..path.rfind('/').map_or(0, |i| i + 1)];
    let dir = if dir.is_empty() { "/" } else { dir };
    format!("{scheme}://{host}{dir}{loc}")
}

/// Everything except RFC 3986 unreserved characters is percent-encoded.
const COMPONENT: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_').remove(b'.').remove(b'~');

/// Encodes one query value or path segment.
pub fn enc_component(s: &str) -> String {
    utf8_percent_encode(s, COMPONENT).to_string()
}

/// Encodes a slash-separated path segment by segment.
pub fn enc_path(s: &str) -> String {
    s.split('/').map(enc_component).collect::<Vec<_>>().join("/")
}

/// Host part of a URL, for messages.
pub fn host_of(url: &str) -> &str {
    url.split_once("://").map_or(url, |(_, r)| r).split(['/', '?', '#']).next().unwrap_or("")
}

/// The only place a Dryad bearer token may go: an `https` URL whose host is exactly `datadryad.org` (no port, no
/// user info, no other host that merely contains the name).
pub const TOKEN_HOST: &str = "datadryad.org";

pub fn token_allowed(url: &str) -> bool {
    url.get(..8).is_some_and(|s| s.eq_ignore_ascii_case("https://")) && host_of(url).eq_ignore_ascii_case(TOKEN_HOST)
}

/// `text` with the query string of every http(s) URL in it replaced by `?…`. Error and log lines may quote a
/// URL (ureq's transport errors do), and a presigned redirect URL carries its signature in the query.
pub fn redact(text: &str) -> String {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE
        .get_or_init(|| regex::Regex::new(r#"(?i)(https?://[^\s"'<>?#]*)\?(?:[^\s"'<>#]*[^\s"'<>#:,.;)])?"#).unwrap());
    re.replace_all(text, "$1?…").into_owned()
}

#[cfg(test)]
mod tests {

    #[test]
    fn token_only_for_https_datadryad() {
        for (u, ok) in [
            ("https://datadryad.org/api/v2/files/1/download", true),
            ("HTTPS://DataDryad.org/x", true),
            ("http://datadryad.org/x", false),
            ("https://datadryad.org.evil.example/x", false),
            ("https://evil.example/?h=datadryad.org", false),
            ("https://user@datadryad.org/x", false),
            ("https://datadryad.org:8443/x", false),
            ("https://sub.datadryad.org/x", false),
            ("http://127.0.0.1:8000/file", false),
        ] {
            assert_eq!(token_allowed(u), ok, "{u}");
        }
    }

    #[test]
    fn redact_strips_query_strings() {
        let e = "https://s3.example/b/k?X-Amz-Signature=abc&X-Amz-Credential=x: Connection reset";
        assert_eq!(redact(e), "https://s3.example/b/k?…: Connection reset");
        assert_eq!(redact("GET http://h/p?a=1 and https://g/q?b=2#f"), "GET http://h/p?… and https://g/q?…#f");
        assert_eq!(redact("no url ? here"), "no url ? here");
        assert_eq!(redact("https://h/p"), "https://h/p");
    }

    use super::*;

    #[test]
    fn content_range_forms() {
        assert_eq!(
            parse_content_range("bytes 100-199/1000"),
            Some(ContentRange::Bytes { start: 100, end: 199, total: Some(1000) })
        );
        assert_eq!(parse_content_range("bytes 0-0/*"), Some(ContentRange::Bytes { start: 0, end: 0, total: None }));
        assert_eq!(parse_content_range("bytes */1000"), Some(ContentRange::Unsatisfied { total: 1000 }));
        assert_eq!(
            parse_content_range(" bytes  5-9/10 "),
            Some(ContentRange::Bytes { start: 5, end: 9, total: Some(10) })
        );
        for bad in
            ["", "bytes", "items 0-1/2", "bytes 9-5/10", "bytes 0-10/10", "bytes a-b/c", "bytes 0-1", "bytes */*"]
        {
            assert_eq!(parse_content_range(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn locations_and_encoding() {
        let b = "https://datadryad.org/api/v2/files/1/download?x=1";
        assert_eq!(resolve_location(b, "https://s3.example/k?sig=1"), "https://s3.example/k?sig=1");
        assert_eq!(resolve_location(b, "//cdn.example/k"), "https://cdn.example/k");
        assert_eq!(resolve_location(b, "/other/path"), "https://datadryad.org/other/path");
        assert_eq!(resolve_location(b, "sibling"), "https://datadryad.org/api/v2/files/1/sibling");
        assert_eq!(resolve_location("https://h.example", "x"), "https://h.example/x");
        assert_eq!(enc_component("doi:10.5061/dryad.x"), "doi%3A10.5061%2Fdryad.x");
        assert_eq!(enc_path("task1- SR/a+b&c.mat"), "task1-%20SR/a%2Bb%26c.mat");
        assert_eq!(host_of("https://datadryad.org/api/v2"), "datadryad.org");
        assert_eq!(backoff(1), Duration::from_secs(1));
        assert_eq!(backoff(3), Duration::from_secs(4));
        assert_eq!(backoff(40), Duration::from_secs(64));
        assert!(retryable_status(503) && !retryable_status(404) && !retryable_status(401));
    }
}
