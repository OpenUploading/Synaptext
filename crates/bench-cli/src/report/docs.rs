//! The documentation pages of the site, under `docs/` next to the results page: the repository's Markdown rendered
//! with a sidebar, a CLI reference built from the CLI's own definition, and the Python API reference.
//!
//! - **Pages.** README.md (`index.html`), AGENTS.md, every `docs/*.md` but docs/README.md (the docs' index on the
//!   repository host; the sidebar is the site's), the design records `docs/design/*.md` (under their own heading, each
//!   at `docs/<name>.html`) and the CLI guide (crates/bench-cli/README.md)
//!   are rendered as GitHub renders them (tables, footnotes, task lists), each heading
//!   with GitHub's anchor, so a link written for GitHub works here. docs/python-api.md is written by
//!   scripts/docs/python_reference.py from the source and is rendered like the others.
//! - **CLI reference** (`cli.html`): every command and subcommand the CLI offers (hidden ones aside), with its usage,
//!   every argument and flag with its help, default and values, and a link to the CLI guide's section on its JSON
//!   fields and exit codes; the guide's "JSON output and exit codes" section heads the page. A command the guide does
//!   not name stops the build, so a new command cannot reach the site undocumented.
//! - **Links.** A relative link to a rendered page goes to its page; one to an image is copied under `docs/files/`;
//!   one to any other file or directory of the repository goes to it on the repository's host at the build's commit.
//!   A link to a path the repository does not hold stops the build. `check_links` then reads every page the build
//!   wrote, the results page too, and stops it when a local link names a file the site does not have or an anchor the
//!   page does not hold.
//!
//! - **No published value.** No human-facing page shows a published value (docs/protocol.md §1). Every page is read
//!   for a value of pipeline/published/targets.csv in a published context (`published_hits`): a number written as the target's
//!   value, or as its percentage, with "published", "reported" or "paper" in the same line or, in a Markdown table, in
//!   the header of its column. A `docs/*.md` page that
//!   has one is left out of the site (links to it go to the repository) and listed in the build's output; README.md,
//!   AGENTS.md, CONTRIBUTING.md and the CLI guide stop the build instead. `ALLOWED` names the few numbers that only look like one.
//!
//! Nothing is loaded from another host: the pages use the site's own stylesheets and no script, a Markdown image
//! from another host (a README badge) is shown as its alt text, and an HTML image from another host stops the build.

use super::site::esc;
use anyhow::{bail, Context, Result};
use clap::{Arg, ArgAction, Command};
use pulldown_cmark::{html, CowStr, Event, LinkType, Options, Parser, Tag, TagEnd};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::path::{Component, Path, PathBuf};

/// The page template, in docs/site/.
pub const TEMPLATE: &str = "docs.html";
/// Where the pages go in the site.
pub const OUT_DIR: &str = "docs";
/// The CLI guide: every command's JSON fields and exit codes.
pub const GUIDE: &str = "crates/bench-cli/README.md";
/// Numbers of a page that match a published value in a published context but are not one: (page, number, why).
const ALLOWED: [(&str, &str, &str); 2] = [
    ("docs/extending.md", "1.0", "ZuCo 1.0, the dataset's version"),
    ("docs/COVERAGE.md", "1.0", "ZuCo 1.0, the dataset's version"),
];
/// Words that make a number next to them a published value.
const PUBLISHED_CONTEXT: &str = r"(?i)\b(published|reported|paper|papers)\b";
/// How far, in characters on the same line, the context word may be from the number.
const CONTEXT_CHARS: usize = 120;
/// The contributor's guide, a Start page when the repository has one.
pub const CONTRIBUTING: &str = "CONTRIBUTING.md";
/// docs/*.md files listed under Start rather than Guides.
const START: [&str; 2] = ["docs/bring-your-data.md", "docs/maintainers.md"];
/// Sections of README.md that Start lists as entries of their own: (title, anchor).
const README_SECTIONS: [(&str, &str); 1] = [("Quick start", "quick-start")];
/// Start's order, the path a newcomer takes: what it is, run it, bring data, contribute. By page or `page#anchor`.
const START_ORDER: [&str; 6] = [
    "index.html",
    "index.html#quick-start",
    "bring-your-data.html",
    "contributing.html",
    "maintainers.html",
    "agents.html",
];
/// Guides' order: auditing, your own data, building on the methods, adding to the bench, the protocol and the
/// project, then running it elsewhere. A guide not named here follows, by file name.
const GUIDES_ORDER: [&str; 16] = [
    "audit.html",
    "audit-python.html",
    "data.html",
    "views.html",
    "protocols-local.html",
    "compare.html",
    "submit.html",
    "extending.html",
    "plugins.html",
    "protocol.html",
    "for-authors.html",
    "research.html",
    "references.html",
    "docker.html",
    "releasing.html",
    "ci.html",
];
/// The docs page that describes a command the CLI guide has no section of its own for: (top-level command, page).
const COMMAND_PAGES: [(&str, &str); 12] = [
    ("audit", "docs/audit.md"),
    ("compare", "docs/compare.md"),
    ("data", "docs/data.md"),
    ("dev", "docs/design/dev-layer.md"),
    ("method", "docs/extending.md"),
    ("plugins", "docs/plugins.md"),
    ("protocol", "docs/protocols-local.md"),
    ("recompute", "docs/submit.md"),
    ("submit", "docs/submit.md"),
    ("train", "docs/design/dev-layer.md"),
    ("tune", "docs/design/dev-layer.md"),
    ("zoo", "docs/design/dev-layer.md"),
];
/// The design records: how a part was designed and approved before it was built. Their pages keep the flat names
/// they had in docs/ (`docs/<name>.html`), so an address written before the move still works.
const DESIGN_DIR: &str = "docs/design";
/// The docs' own index, for readers on the repository host. Not a page of the site, whose sidebar does that job.
const DOCS_INDEX: &str = "docs/README.md";
/// The description of the generated CLI reference; a Markdown page gives its own (`<!-- description: … -->`).
const CLI_DESCRIPTION: &str =
    "Every synaptext command with its arguments and flags, generated from the CLI itself, with links to the CLI guide.";
/// The longest description a page may give: search engines cut longer ones.
const DESCRIPTION_CHARS: usize = 160;
/// docs/*.md files listed under Reference rather than Guides.
const REFERENCE: [&str; 4] =
    ["docs/python-api.md", "docs/results-schema.md", "docs/stability.md", "docs/third-party.md"];
/// The group of the design records (DESIGN_DIR), shown only when there is one.
const DESIGN_GROUP: &str = "Design records";
/// The sidebar's groups, in order.
const GROUPS: [&str; 4] = ["Start", "Guides", "Reference", DESIGN_GROUP];
/// The guide's section that heads the CLI reference.
const JSON_SECTION: &str = "JSON output and exit codes";

/// One page of the docs.
#[derive(Debug, Clone)]
struct Page {
    /// The Markdown source, relative to the repository; None for the generated CLI reference.
    src: Option<String>,
    /// The file name under docs/.
    out: String,
    title: String,
    group: &'static str,
    /// A section of the page rather than the page: Start's entries for README sections. Not written as a page.
    anchor: Option<&'static str>,
}

impl Page {
    /// The page's place in the sidebar, by its group's order list (by file name after those).
    fn key(&self) -> String {
        self.anchor.map_or_else(|| self.out.clone(), |a| format!("{}#{a}", self.out))
    }
}

/// A heading of a rendered page: level, text and anchor.
#[derive(Debug, Clone)]
struct Heading {
    level: usize,
    text: String,
    id: String,
}

/// Pages left out of the site for a published value: (page, what was found).
pub type LeftOut = Vec<(String, Vec<String>)>;

/// What `build` wrote.
#[derive(Debug)]
pub struct Built {
    pub pages: usize,
    pub commands: usize,
    /// docs/*.md pages left out because they show a published value, with what was found.
    pub left_out: LeftOut,
}

struct Ctx<'a> {
    repo: &'a Path,
    out: PathBuf,
    repository: &'a str,
    commit: &'a str,
    /// Markdown source -> page file.
    pages: BTreeMap<String, String>,
    /// Page file -> its sidebar title.
    titles: BTreeMap<String, String>,
    errors: Vec<String>,
}

/// Writes the docs pages into `<site>/docs/`. `repository` is the repository's address and `commit` the build's,
/// for links to files that are not pages. Does nothing (and returns None) without docs/site/docs.html.
pub fn build(repo: &Path, site: &Path, repository: &str, commit: &str, cli: &Command) -> Result<Option<Built>> {
    let tpath = repo.join(super::site::SITE_DIR).join(TEMPLATE);
    if !tpath.is_file() {
        return Ok(None);
    }
    let template = std::fs::read_to_string(&tpath).with_context(|| format!("reading {}", tpath.display()))?;
    for m in ["title", "description", "sidebar", "doc", "source"] {
        let marker = format!("<!-- synaptext:{m} -->");
        if template.matches(&marker).count() != 1 {
            bail!("{} needs exactly one `{marker}`", tpath.display());
        }
    }
    let template = template.replace("{{repository}}", &esc(repository)).replace("{{commit}}", &esc(commit));
    let published = published_values(repo)?;
    let (pages, left_out) = page_list(repo, &published)?;
    let mut ctx = Ctx {
        repo,
        out: site.join(OUT_DIR),
        repository: repository.trim_end_matches('/'),
        commit,
        pages: pages.iter().filter_map(|p| Some((p.src.clone()?, p.out.clone()))).collect(),
        titles: pages.iter().filter(|p| p.anchor.is_none()).map(|p| (p.out.clone(), p.title.clone())).collect(),
        errors: Vec::new(),
    };
    std::fs::create_dir_all(&ctx.out).with_context(|| format!("creating {}", ctx.out.display()))?;

    // Render every Markdown page first: the CLI reference links into the guide's headings.
    let mut rendered: BTreeMap<String, (String, Vec<Heading>)> = BTreeMap::new();
    let own_comments = Regex::new(r"(?s)<!--\s*(description|nav):.*?-->\n?").unwrap();
    let mut descriptions: BTreeMap<String, String> = BTreeMap::new();
    descriptions.insert("cli.html".into(), CLI_DESCRIPTION.into());
    for p in pages.iter().filter(|p| p.anchor.is_none()) {
        if let Some(src) = &p.src {
            let text = std::fs::read_to_string(repo.join(src)).with_context(|| format!("reading {src}"))?;
            match comment(&text, "description") {
                Some(d) if d.chars().count() <= DESCRIPTION_CHARS => {
                    descriptions.insert(p.out.clone(), d);
                }
                Some(d) => ctx.errors.push(format!(
                    "{src}: its description has {} characters, more than {DESCRIPTION_CHARS}",
                    d.chars().count()
                )),
                None => ctx.errors.push(format!(
                    "{src} gives no description: add `<!-- description: … -->`, one sentence for search results and \
                     link previews"
                )),
            }
            // The page's own description and sidebar title are in its <head> and the sidebar, not in its body.
            let body = own_comments.replace_all(&text, "");
            rendered.insert(p.out.clone(), ctx.markdown(src, &body));
        }
    }
    let guide_out = ctx.pages[GUIDE].clone();
    let guide_text = std::fs::read_to_string(repo.join(GUIDE)).with_context(|| format!("reading {GUIDE}"))?;
    let (cli_html, cli_headings, commands) =
        cli_reference(&mut ctx, cli, &guide_text, &guide_out, &rendered[&guide_out].1);
    rendered.insert("cli.html".into(), (cli_html, cli_headings));
    if !ctx.errors.is_empty() {
        bail!("the docs pages have {} problem(s):\n  {}", ctx.errors.len(), ctx.errors.join("\n  "));
    }

    for p in pages.iter().filter(|p| p.anchor.is_none()) {
        let (body, headings) = &rendered[&p.out];
        let source = match &p.src {
            Some(src) => format!("Source: <a href=\"{}\"><code>{}</code></a>", esc(&ctx.blob(src, false)), esc(src)),
            None => format!(
                "Generated by <code>synaptext site</code> from the CLI's own definition and <a href=\"{}\">{}</a>.",
                esc(&guide_out),
                esc(GUIDE)
            ),
        };
        let html = template
            .replacen("<!-- synaptext:title -->", &esc(&p.title), 1)
            .replacen("<!-- synaptext:description -->", &esc(&descriptions[&p.out]), 1)
            .replacen("<!-- synaptext:sidebar -->", &sidebar(&pages, &p.out, headings), 1)
            .replacen("<!-- synaptext:source -->", &source, 1)
            .replacen("<!-- synaptext:doc -->", body, 1);
        std::fs::write(ctx.out.join(&p.out), html)?;
    }
    let written = pages.iter().filter(|p| p.anchor.is_none()).count();
    Ok(Some(Built { pages: written, commands, left_out }))
}

/// Every page, in sidebar order, and the docs/*.md pages left out for a published value.
fn page_list(repo: &Path, published: &BTreeMap<String, Vec<String>>) -> Result<(Vec<Page>, LeftOut)> {
    // A page's sidebar title: its `<!-- nav: … -->`, else its first heading.
    let title = |src: &str, fallback: &str| -> String {
        let text = std::fs::read_to_string(repo.join(src)).unwrap_or_default();
        comment(&text, "nav")
            .or_else(|| text.lines().find_map(|l| l.strip_prefix("# ").map(|h| h.replace('`', "").trim().to_string())))
            .unwrap_or_else(|| fallback.to_string())
    };
    let page = |src: Option<&str>, out: &str, title: &str, group: &'static str| Page {
        src: src.map(String::from),
        out: out.into(),
        title: title.into(),
        group,
        anchor: None,
    };
    let mut pages = vec![
        page(Some("README.md"), "index.html", "Overview", "Start"),
        page(Some("AGENTS.md"), "agents.html", "For coding agents", "Start"),
        page(None, "cli.html", "CLI reference", "Reference"),
        page(Some(GUIDE), "cli-guide.html", "CLI guide", "Reference"),
    ];
    for (t, a) in README_SECTIONS {
        pages.push(Page { anchor: Some(a), ..page(None, "index.html", t, "Start") });
    }
    if repo.join(CONTRIBUTING).is_file() {
        pages.push(page(Some(CONTRIBUTING), "contributing.html", "Contributing", "Start"));
    }
    // The Markdown files of a directory, as repository paths; none when it does not exist (DESIGN_DIR is optional).
    let markdown_in = |dir: &str| -> Result<Vec<String>> {
        let path = repo.join(dir);
        if dir != "docs" && !path.is_dir() {
            return Ok(Vec::new());
        }
        let mut found: Vec<String> = std::fs::read_dir(&path)
            .with_context(|| format!("reading {dir}/"))?
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                (e.path().is_file() && name.ends_with(".md")).then(|| format!("{dir}/{name}"))
            })
            .collect();
        found.sort();
        Ok(found)
    };
    let mut docs: Vec<String> = markdown_in("docs")?.into_iter().filter(|src| src != DOCS_INDEX).collect();
    docs.extend(markdown_in(DESIGN_DIR)?);
    let hits_of = |src: &str| -> Vec<String> {
        let text = std::fs::read_to_string(repo.join(src)).unwrap_or_default();
        published_hits(src, &text, published)
    };
    for p in &pages {
        if let Some(src) = &p.src {
            let hits = hits_of(src);
            if !hits.is_empty() {
                bail!("{src} shows a published value, which no page of the site may: {}", hits.join("; "));
            }
        }
    }
    let mut left_out = Vec::new();
    docs.retain(|src| {
        let hits = hits_of(src);
        if hits.is_empty() {
            return true;
        }
        left_out.push((src.clone(), hits));
        false
    });
    let taken: BTreeSet<String> = pages.iter().map(|p| p.out.clone()).collect();
    for src in docs {
        let stem = src.rsplit('/').next().unwrap_or(src.as_str()).trim_end_matches(".md").to_string();
        let out = format!("{stem}.html");
        if taken.contains(&out) || pages.iter().any(|p| p.out == out) {
            bail!("{src} would be written to docs/{out}, which another page takes");
        }
        let group = if src.starts_with(&format!("{DESIGN_DIR}/")) {
            DESIGN_GROUP
        } else if START.contains(&src.as_str()) {
            "Start"
        } else if REFERENCE.contains(&src.as_str()) {
            "Reference"
        } else {
            "Guides"
        };
        pages.push(Page { title: title(&src, &stem), src: Some(src), out, group, anchor: None });
    }
    // By group, then by the group's order list; the rest keep their order (fixed pages first, then by file name).
    pages.sort_by_key(|p| {
        let order: &[&str] = match p.group {
            "Start" => &START_ORDER,
            "Guides" => &GUIDES_ORDER,
            _ => &[],
        };
        let key = p.key();
        (GROUPS.iter().position(|g| *g == p.group), order.iter().position(|k| *k == key).unwrap_or(usize::MAX))
    });
    Ok((pages, left_out))
}

/// The published values of pipeline/published/targets.csv as a page may write them, each with its target ids: the value as
/// written, and for a value of at most 1 with three or more decimals its percentage (0.3931 -> 39.31). Only numbers
/// with a decimal point: a bare integer is too common to tell.
fn published_values(repo: &Path) -> Result<BTreeMap<String, Vec<String>>> {
    let path = super::targets::path(repo);
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if !path.exists() {
        return Ok(out);
    }
    for t in super::targets::load(&path)? {
        let text = t.value_text.trim().to_string();
        let Some((_, decimals)) = text.split_once('.') else { continue };
        let mut forms = vec![text.clone()];
        let d = decimals.len();
        if t.value.abs() <= 1.0 && d >= 3 {
            forms.push(format!("{:.*}", d - 2, t.value * 100.0));
        }
        for f in forms {
            out.entry(f).or_default().push(t.target_id.clone());
        }
    }
    Ok(out)
}

/// Where `text` (the page `src`) shows a published value: "line N: 39.31 (target ids) near 'published'". The context
/// word is on the number's line, within `CONTEXT_CHARS`, or in the header cell of the number's column when the line is
/// a row of a Markdown table.
fn published_hits(src: &str, text: &str, published: &BTreeMap<String, Vec<String>>) -> Vec<String> {
    if published.is_empty() {
        return Vec::new();
    }
    let num = Regex::new(r"\d+\.\d+").unwrap();
    let ctx = Regex::new(PUBLISHED_CONTEXT).unwrap();
    let separator = Regex::new(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$").unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // the context word of each column of the table the current line is in, if any
    let mut columns: Option<Vec<Option<String>>> = None;
    let mut hits = Vec::new();
    // README.md's block of issue OpenUploading/Synaptext#27's published comparisons, between its markers: the one
    // exception to the measured-only rule (docs/protocol.md section 1), every row labelled published with its source
    // (report/published.rs). Only README.md has it, and only its lines between the two markers are passed over; a
    // start marker with no end marker after it exempts nothing.
    let marker = |m: &str| lines.iter().position(|l| l.trim() == m);
    let exempt = match (marker(super::published::START), marker(super::published::END)) {
        (Some(a), Some(b)) if src == "README.md" && a < b => Some(a..=b),
        _ => None,
    };
    for (i, line) in lines.iter().copied().enumerate() {
        if exempt.as_ref().is_some_and(|r| r.contains(&i)) {
            columns = None;
            continue;
        }
        if !line.contains('|') {
            columns = None;
        } else if lines.get(i + 1).is_some_and(|next| separator.is_match(next) && next.contains('-')) {
            columns = Some(table_cells(line).iter().map(|c| ctx.find(c).map(|w| w.as_str().to_string())).collect());
        } else if separator.is_match(line) {
            continue;
        }
        for m in num.find_iter(line) {
            // a whole number: not part of a longer one, a version (1.2.3) or a word
            let before = line[..m.start()].chars().next_back();
            let after = &line[m.end()..];
            if before.is_some_and(|c| c.is_alphanumeric() || c == '.' || c == '_')
                || after.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_')
                || (after.starts_with('.') && after[1..].starts_with(|c: char| c.is_ascii_digit()))
            {
                continue;
            }
            let Some(ids) = published.get(m.as_str()) else { continue };
            if ALLOWED.iter().any(|(p, n, _)| *p == src && *n == m.as_str()) {
                continue;
            }
            let lo = line.floor_char_boundary(m.start().saturating_sub(CONTEXT_CHARS));
            let hi = line.ceil_char_boundary((m.end() + CONTEXT_CHARS).min(line.len()));
            if let Some(w) = ctx.find(&line[lo..hi]) {
                hits.push(format!("line {}: {} ({}) near '{}'", i + 1, m.as_str(), ids.join(", "), w.as_str()));
            } else if let Some(Some(w)) = columns.as_ref().and_then(|c| c.get(table_column(line, m.start()))) {
                hits.push(format!("line {}: {} ({}) in a column headed '{w}'", i + 1, m.as_str(), ids.join(", ")));
            }
        }
    }
    hits
}

/// The positions of a table row's cell separators: every `|` not escaped as `\|`.
fn table_pipes(line: &str) -> Vec<usize> {
    let b = line.as_bytes();
    (0..b.len()).filter(|&k| b[k] == b'|' && (k == 0 || b[k - 1] != b'\\')).collect()
}

/// The cells of a Markdown table row, without the outer pipes.
fn table_cells(line: &str) -> Vec<&str> {
    let pipes = table_pipes(line);
    let mut cells = Vec::new();
    let mut start = 0;
    for &k in &pipes {
        cells.push(&line[start..k]);
        start = k + 1;
    }
    cells.push(&line[start..]);
    if line.trim_start().starts_with('|') {
        cells.remove(0);
    }
    if line.trim_end().ends_with('|') && line.trim_end().len() > 1 {
        cells.pop();
    }
    cells
}

/// The 0-based column of byte `pos` in a Markdown table row.
fn table_column(line: &str, pos: usize) -> usize {
    let before = table_pipes(line).iter().filter(|&&k| k < pos).count();
    if line.trim_start().starts_with('|') {
        before.saturating_sub(1)
    } else {
        before
    }
}

fn sidebar(pages: &[Page], current: &str, headings: &[Heading]) -> String {
    let mut s = String::new();
    for g in GROUPS {
        if g == DESIGN_GROUP && !pages.iter().any(|p| p.group == g) {
            continue;
        }
        let _ = write!(s, "<h2>{g}</h2>\n<ul>\n");
        for p in pages.iter().filter(|p| p.group == g) {
            let here = p.anchor.is_none() && p.out == current;
            let _ = write!(
                s,
                "<li><a href=\"{}\"{}>{}</a>",
                esc(&p.key()),
                if here { " aria-current=\"page\"" } else { "" },
                esc(&p.title)
            );
            let sections: Vec<&Heading> = headings.iter().filter(|h| h.level == 2).collect();
            if here && !sections.is_empty() {
                s.push_str("\n<ul>\n");
                for h in sections {
                    let _ = writeln!(s, "<li><a href=\"#{}\">{}</a></li>", esc(&h.id), esc(&h.text));
                }
                s.push_str("</ul>\n");
            }
            s.push_str("</li>\n");
        }
        s.push_str("</ul>\n");
    }
    s
}

impl Ctx<'_> {
    /// The address of a repository path on its host, at the build's commit.
    fn blob(&self, path: &str, dir: bool) -> String {
        format!("{}/{}/{}/{}", self.repository, if dir { "tree" } else { "blob" }, self.commit, path)
    }

    /// Markdown as HTML, with GitHub's heading anchors and the links rewritten for the site.
    fn markdown(&mut self, src: &str, text: &str) -> (String, Vec<Heading>) {
        let opts = Options::ENABLE_TABLES
            | Options::ENABLE_FOOTNOTES
            | Options::ENABLE_STRIKETHROUGH
            | Options::ENABLE_TASKLISTS
            | Options::ENABLE_GFM;
        let mut events: Vec<Event> = Parser::new_ext(text, opts).collect();
        let mut slugs = Slugs::default();
        let mut headings = Vec::new();
        for i in 0..events.len() {
            if let Event::Start(Tag::Heading { level, classes, attrs, .. }) = &events[i] {
                let mut t = String::new();
                for e in &events[i + 1..] {
                    match e {
                        Event::End(TagEnd::Heading(_)) => break,
                        Event::Text(x) | Event::Code(x) => t.push_str(x),
                        _ => {}
                    }
                }
                let id = slugs.next(&t);
                headings.push(Heading { level: *level as usize, text: t.trim().to_string(), id: id.clone() });
                events[i] = Event::Start(Tag::Heading {
                    level: *level,
                    id: Some(CowStr::from(id)),
                    classes: classes.clone(),
                    attrs: attrs.clone(),
                });
            }
        }
        let attr = Regex::new(r#"\b(href|src)="([^"]*)""#).unwrap();
        // An image from another host (a README badge) is shown as its alt text: the site loads nothing from
        // another host. Its link, if it is in one, stays.
        let mut external_image = false;
        let mut kept = Vec::with_capacity(events.len());
        for e in events {
            kept.push(match e {
                // An email autolink (`<name@host>`) is an address, written as `mailto:` by the renderer.
                Event::Start(Tag::Link { link_type: LinkType::Email, dest_url, title, id }) => {
                    Event::Start(Tag::Link { link_type: LinkType::Email, dest_url, title, id })
                }
                Event::Start(Tag::Link { link_type, dest_url, title, id }) => {
                    let dest_url = CowStr::from(self.href(src, &dest_url, false));
                    Event::Start(Tag::Link { link_type, dest_url, title, id })
                }
                Event::Start(Tag::Image { dest_url, .. }) if is_external(&dest_url) => {
                    external_image = true;
                    continue;
                }
                Event::End(TagEnd::Image) if external_image => {
                    external_image = false;
                    continue;
                }
                Event::Start(Tag::Image { link_type, dest_url, title, id }) => {
                    let dest_url = CowStr::from(self.href(src, &dest_url, true));
                    Event::Start(Tag::Image { link_type, dest_url, title, id })
                }
                Event::Html(h) | Event::InlineHtml(h) => {
                    let h = attr
                        .replace_all(&h, |c: &regex::Captures| {
                            let url = c[2].replace("&amp;", "&");
                            if &c[1] == "src" && is_external(&url) {
                                self.errors.push(format!("{src}: the HTML image {url} is on another host"));
                            }
                            format!("{}=\"{}\"", &c[1], esc(&self.href(src, &url, &c[1] == "src")))
                        })
                        .to_string();
                    Event::Html(CowStr::from(h))
                }
                e => e,
            });
        }
        let events = kept;
        let mut out = String::new();
        html::push_html(&mut out, events.into_iter());
        (out, headings)
    }

    /// A link of `src` as the site serves it: a page, a copied image, or the repository path on its host.
    fn href(&mut self, src: &str, url: &str, image: bool) -> String {
        if url.is_empty() || url.starts_with('#') || is_external(url) || is_email(url) {
            return url.to_string();
        }
        let (path, anchor) = match url.split_once('#') {
            Some((p, a)) => (p, format!("#{a}")),
            None => (url, String::new()),
        };
        let path = path.split('?').next().unwrap_or_default();
        let decoded = percent_encoding::percent_decode_str(path).decode_utf8_lossy().to_string();
        let base =
            if decoded.starts_with('/') { Path::new("") } else { Path::new(src).parent().unwrap_or(Path::new("")) };
        let Some(target) = normalize(&base.join(decoded.trim_start_matches('/'))) else {
            self.errors.push(format!("{src}: the link {url} leaves the repository"));
            return url.to_string();
        };
        if let Some(page) = self.pages.get(&target) {
            return format!("{page}{anchor}");
        }
        let full = self.repo.join(&target);
        if !full.exists() {
            self.errors.push(format!("{src}: the link {url} names {target}, which the repository does not hold"));
            return url.to_string();
        }
        if image && full.is_file() {
            let dst = self.out.join("files").join(&target);
            if let Some(d) = dst.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            if let Err(e) = std::fs::copy(&full, &dst) {
                self.errors.push(format!("{src}: copying {target}: {e}"));
            }
            return format!("files/{target}");
        }
        format!("{}{anchor}", self.blob(if target.is_empty() { "" } else { &target }, full.is_dir()))
    }
}

/// A URL with a scheme (https:, mailto:) or a host (//host).
fn is_external(url: &str) -> bool {
    url.starts_with("//") || Regex::new(r"^[A-Za-z][A-Za-z0-9+.-]*:").unwrap().is_match(url)
}

/// An email address written without `mailto:` (an autolink's target, `name@host.tld`): not a path.
fn is_email(url: &str) -> bool {
    Regex::new(r"^[^/@\s]+@[^/@\s]+\.[^/@\s]+$").unwrap().is_match(url)
}

/// `a/./b/../c` -> `a/c`; None when it climbs above the root.
/// The value of a page's `<!-- key: value -->` comment (the first one), whitespace collapsed. GitHub does not show
/// the comment, so a page carries its own description and sidebar title.
fn comment(text: &str, key: &str) -> Option<String> {
    let re = Regex::new(&format!(r"(?s)<!--\s*{}:\s*(.*?)\s*-->", regex::escape(key))).ok()?;
    let v = re.captures(text)?[1].split_whitespace().collect::<Vec<_>>().join(" ");
    (!v.is_empty()).then_some(v)
}

fn normalize(p: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for c in p.components() {
        match c {
            Component::Normal(x) => parts.push(x.to_string_lossy().to_string()),
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::CurDir => {}
            _ => return None,
        }
    }
    Some(parts.join("/"))
}

/// GitHub's heading anchors: lower case, punctuation dropped, spaces to hyphens; a repeated anchor gets -1, -2, ...
#[derive(Default)]
struct Slugs(HashMap<String, usize>);

impl Slugs {
    fn next(&mut self, text: &str) -> String {
        let base: String = text
            .trim()
            .to_lowercase()
            .chars()
            .filter_map(|c| match c {
                ' ' => Some('-'),
                c if c.is_alphanumeric() || c == '-' || c == '_' => Some(c),
                _ => None,
            })
            .collect();
        let n = self.0.entry(base.clone()).or_insert(0);
        let id = if *n == 0 { base.clone() } else { format!("{base}-{n}") };
        *n += 1;
        id
    }
}

// ----------------------------------------------------------------------------------------------------- the CLI

/// A visible command, by its path under the root (`dev new`).
struct Cmd<'a> {
    path: String,
    depth: usize,
    cmd: &'a Command,
}

/// Every command the CLI offers, depth first, without hidden ones and `help`.
fn commands(root: &Command) -> Vec<Cmd<'_>> {
    fn walk<'a>(c: &'a Command, prefix: &str, depth: usize, out: &mut Vec<Cmd<'a>>) {
        for s in c.get_subcommands().filter(|s| !s.is_hide_set() && s.get_name() != "help") {
            let path = if prefix.is_empty() { s.get_name().to_string() } else { format!("{prefix} {}", s.get_name()) };
            out.push(Cmd { path: path.clone(), depth, cmd: s });
            walk(s, &path, depth + 1, out);
        }
    }
    let mut out = Vec::new();
    walk(root, "", 0, &mut out);
    out
}

/// Whether `text` names `synaptext <path>` as a whole command (not a prefix of a longer word).
fn names(text: &str, path: &str) -> bool {
    let needle = format!("synaptext {path}");
    text.match_indices(&needle).any(|(i, _)| {
        !text[i + needle.len()..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '-' || c == '_')
    })
}

/// The CLI reference page: its HTML, its headings and its number of commands.
fn cli_reference(
    ctx: &mut Ctx,
    cli: &Command,
    guide: &str,
    guide_out: &str,
    guide_headings: &[Heading],
) -> (String, Vec<Heading>, usize) {
    let mut root = cli.clone().name("synaptext").bin_name("synaptext");
    root.build();
    let cmds = commands(&root);
    let mut s = String::new();
    let mut headings = Vec::new();
    let _ = writeln!(
        s,
        "<h1>CLI reference</h1>\n<p>Every command of <code>synaptext</code> {}, with its arguments and flags as \
         <code>synaptext &lt;command&gt; --help</code> gives them, built from the CLI's own definition. The \
         <a href=\"{}\">CLI guide</a> describes each command's JSON document and what it does; each entry below links \
         to its section.</p>",
        esc(&root.get_version().map(|v| v.to_string()).unwrap_or_default()),
        esc(guide_out)
    );

    // the guide's section on JSON output and exit codes, as it stands there
    let section = guide_section(guide, JSON_SECTION);
    match &section {
        Some(md) => {
            // Its heading is an h2 here, as the sections that follow it are, whatever its level in the guide.
            let (html, hs) = ctx.markdown(GUIDE, &shift_headings(md, 2));
            s.push_str(&html);
            headings.extend(hs.into_iter().filter(|h| h.level <= 3).map(|h| Heading { level: 2, ..h }));
        }
        None => ctx.errors.push(format!("{GUIDE} has no section \"{JSON_SECTION}\"")),
    }

    // the options every command takes
    let globals: Vec<&Arg> = root.get_arguments().filter(|a| a.is_global_set() && !a.is_hide_set()).collect();
    headings.push(Heading { level: 2, text: "Global options".into(), id: "global-options".into() });
    s.push_str("<h2 id=\"global-options\">Global options</h2>\n<p>Every command takes these.</p>\n");
    s.push_str(&args_table(&globals));

    headings.push(Heading { level: 2, text: "Commands".into(), id: "commands".into() });
    let json_id = guide_headings.iter().find(|h| h.text == JSON_SECTION).map(|h| h.id.clone()).unwrap_or_default();
    s.push_str("<h2 id=\"commands\">Commands</h2>\n<ul class=\"cmd-index\">\n");
    for c in cmds.iter().filter(|c| c.depth == 0) {
        let _ = writeln!(
            s,
            "<li><a href=\"#{}\"><code>synaptext {}</code></a>: {}</li>",
            anchor(&c.path),
            esc(&c.path),
            help_html(&about(c.cmd, false))
        );
    }
    s.push_str("</ul>\n");

    for c in &cmds {
        if !names(guide, &c.path) {
            ctx.errors.push(format!("{GUIDE} does not name `synaptext {}`, which the CLI offers", c.path));
        }
        let level = (c.depth + 3).min(6);
        let _ = writeln!(
            s,
            "<h{level} class=\"cmd\" id=\"{}\"><code>synaptext {}</code></h{level}>",
            anchor(&c.path),
            esc(&c.path)
        );
        if c.depth == 0 {
            headings.push(Heading { level: 3, text: format!("synaptext {}", c.path), id: anchor(&c.path) });
        }
        for para in about(c.cmd, true).split("\n\n").filter(|p| !p.trim().is_empty()) {
            let _ = writeln!(s, "<p>{}</p>", help_html(para.trim()));
        }
        let usage = c.cmd.clone().render_usage().to_string();
        let _ = writeln!(s, "<pre><code>{}</code></pre>", esc(usage.trim()));
        let args: Vec<&Arg> = c
            .cmd
            .get_arguments()
            .filter(|a| !a.is_hide_set() && !a.is_global_set() && !matches!(a.get_id().as_str(), "help" | "version"))
            .collect();
        if !args.is_empty() {
            s.push_str(&args_table(&args));
        }
        if let Some(after) = c.cmd.get_after_long_help().or(c.cmd.get_after_help()) {
            let _ = writeln!(s, "<pre class=\"after\">{}</pre>", esc(after.to_string().trim()));
        }
        let h = guide_heading(guide_headings, section.as_deref().unwrap_or_default(), &c.path);
        // The guide's own section of the command; else the docs page that describes it; else the guide's section on
        // JSON documents, when it names the command. Never the guide's whole command list.
        let top = c.path.split(' ').next().unwrap_or_default();
        let page = COMMAND_PAGES.iter().find(|(cmd, _)| *cmd == top).and_then(|(_, src)| ctx.pages.get(*src));
        match (h, page) {
            (Some(h), _) if h.text != "Commands" && h.text != JSON_SECTION => {
                let _ = writeln!(
                    s,
                    "<p class=\"cmd-meta\">JSON document and exit codes: <a href=\"{}#{}\">{}</a> in the CLI guide.</p>",
                    esc(guide_out),
                    esc(&h.id),
                    esc(&h.text)
                );
            }
            (_, Some(out)) => {
                let title = ctx.titles.get(out).cloned().unwrap_or_else(|| out.clone());
                let _ = writeln!(
                    s,
                    "<p class=\"cmd-meta\">How it works: <a href=\"{}\">{}</a>. JSON document and exit codes: \
                     <a href=\"{}#{}\">{JSON_SECTION}</a>.</p>",
                    esc(out),
                    esc(&title),
                    esc(guide_out),
                    esc(&json_id)
                );
            }
            (Some(h), None) if h.text == JSON_SECTION => {
                let _ = writeln!(
                    s,
                    "<p class=\"cmd-meta\">JSON document and exit codes: <a href=\"{}#{}\">{}</a> in the CLI guide.</p>",
                    esc(guide_out),
                    esc(&h.id),
                    esc(&h.text)
                );
            }
            _ => {}
        }
    }
    (s, headings, cmds.len())
}

/// Markdown with every heading moved so that its first is at `level` (code blocks untouched).
fn shift_headings(md: &str, level: usize) -> String {
    let hashes = |l: &str| {
        let n = l.chars().take_while(|c| *c == '#').count();
        (n > 0 && l[n..].starts_with(' ')).then_some(n)
    };
    let mut fence = false;
    let first = md.lines().find_map(hashes).unwrap_or(level);
    md.lines()
        .map(|l| {
            if l.trim_start().starts_with("```") {
                fence = !fence;
            }
            match hashes(l) {
                Some(n) if !fence => {
                    format!("{}{}", "#".repeat((n + level).saturating_sub(first).clamp(1, 6)), &l[n..])
                }
                _ => l.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn anchor(path: &str) -> String {
    format!("cmd-{}", path.replace(' ', "-"))
}

fn about(c: &Command, long: bool) -> String {
    let a = if long { c.get_long_about().or(c.get_about()) } else { c.get_about() };
    a.map(|x| x.to_string()).unwrap_or_default()
}

/// A guide section's Markdown: from the heading whose text is `title` to the next heading of its level or above.
fn guide_section(guide: &str, title: &str) -> Option<String> {
    let lines: Vec<&str> = guide.lines().collect();
    let start = lines.iter().position(|l| l.trim_start_matches('#').trim() == title && l.starts_with('#'))?;
    let level = lines[start].chars().take_while(|c| *c == '#').count();
    let end = lines[start + 1..]
        .iter()
        .position(|l| {
            let n = l.chars().take_while(|c| *c == '#').count();
            n > 0 && n <= level && l[n..].starts_with(' ')
        })
        .map_or(lines.len(), |i| start + 1 + i);
    Some(lines[start..end].join("\n"))
}

/// The guide heading for a command: the first that names it; else the JSON section, when its list of documents names
/// it; else its parent's; else the guide's command list.
fn guide_heading<'a>(headings: &'a [Heading], json_section: &str, path: &str) -> Option<&'a Heading> {
    let mut p = path.to_string();
    loop {
        if let Some(h) = headings.iter().find(|h| names(&h.text, &p)) {
            return Some(h);
        }
        if names(json_section, &p) {
            if let Some(h) = headings.iter().find(|h| h.text == JSON_SECTION) {
                return Some(h);
            }
        }
        match p.rsplit_once(' ') {
            Some((parent, _)) => p = parent.to_string(),
            None => return headings.iter().find(|h| h.text == "Commands"),
        }
    }
}

/// Help text as HTML: escaped, with `code` spans as code.
fn help_html(text: &str) -> String {
    let e = esc(text);
    Regex::new(r"`([^`]+)`").unwrap().replace_all(&e, "<code>$1</code>").to_string()
}

fn args_table(args: &[&Arg]) -> String {
    let mut s = String::from(
        "<table class=\"args\">\n<thead><tr><th>Argument</th><th>Description</th></tr></thead>\n<tbody>\n",
    );
    for a in args {
        let mut notes = Vec::new();
        if a.is_required_set() {
            notes.push("required".to_string());
        }
        let defaults: Vec<String> = a.get_default_values().iter().map(|v| v.to_string_lossy().to_string()).collect();
        if !defaults.is_empty() && takes_value(a) {
            notes.push(format!("default: {}", defaults.join(", ")));
        }
        let values: Vec<String> =
            a.get_possible_values().iter().filter(|v| !v.is_hide_set()).map(|v| v.get_name().to_string()).collect();
        if !values.is_empty() && takes_value(a) {
            notes.push(format!("one of: {}", values.join(", ")));
        }
        if matches!(a.get_action(), ArgAction::Append | ArgAction::Count) {
            notes.push("repeatable".into());
        }
        let help = a.get_long_help().or(a.get_help()).map(|h| h.to_string()).unwrap_or_default();
        let _ = writeln!(
            s,
            "<tr><td><code>{}</code></td><td>{}{}</td></tr>",
            esc(&arg_name(a)),
            help_html(help.trim()).replace("\n\n", "<br><br>"),
            if notes.is_empty() { String::new() } else { format!(" <small>({})</small>", esc(&notes.join("; "))) }
        );
    }
    s.push_str("</tbody>\n</table>\n");
    s
}

fn takes_value(a: &Arg) -> bool {
    matches!(a.get_action(), ArgAction::Set | ArgAction::Append)
}

/// `--gpu <N>`, `-o, --out <DIR>`, `<CONFIG>`.
fn arg_name(a: &Arg) -> String {
    let value = || -> String {
        let names: Vec<String> =
            a.get_value_names().map(|v| v.iter().map(|n| n.to_string()).collect()).unwrap_or_default();
        if names.is_empty() {
            format!("<{}>", a.get_id().as_str().to_uppercase())
        } else {
            names.iter().map(|n| format!("<{n}>")).collect::<Vec<_>>().join(" ")
        }
    };
    if a.is_positional() {
        let v = value();
        return if matches!(a.get_action(), ArgAction::Append) { format!("{v}...") } else { v };
    }
    let mut flags = Vec::new();
    if let Some(c) = a.get_short() {
        flags.push(format!("-{c}"));
    }
    if let Some(l) = a.get_long() {
        flags.push(format!("--{l}"));
    }
    let mut s = flags.join(", ");
    if takes_value(a) {
        s.push(' ');
        s.push_str(&value());
    }
    s
}

// ------------------------------------------------------------------------------------------------- link check

/// Every local link of the site's pages that does not resolve: a file the site does not have, or an anchor its page
/// does not hold. External links (https:, mailto:) are not followed. Reads every .html file under `site` but vendor/.
pub fn check_links(site: &Path) -> Vec<String> {
    let id_re = Regex::new(r#"\s(?:id|name)="([^"]+)""#).unwrap();
    let link_re = Regex::new(r#"\s(?:href|src)="([^"]*)""#).unwrap();
    let mut pages: BTreeMap<PathBuf, String> = BTreeMap::new();
    let mut stack = vec![site.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "vendor") {
                    stack.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "html") {
                pages.insert(p.clone(), std::fs::read_to_string(&p).unwrap_or_default());
            }
        }
    }
    let ids = |html: &str| -> BTreeSet<String> { id_re.captures_iter(html).map(|c| unescape(&c[1])).collect() };
    let mut page_ids: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    let mut broken = Vec::new();
    for (page, html) in &pages {
        let rel = page.strip_prefix(site).unwrap_or(page).display().to_string();
        for c in link_re.captures_iter(html) {
            let link = unescape(&c[1]);
            if link.is_empty() || link == "#" || is_external(&link) || is_email(&link) {
                continue;
            }
            if link.contains("{{") {
                broken.push(format!("{rel}: {link}: a placeholder left in a link"));
                continue;
            }
            let (path, anchor) = match link.split_once('#') {
                Some((p, a)) => (p, Some(percent_encoding::percent_decode_str(a).decode_utf8_lossy().to_string())),
                None => (link.as_str(), None),
            };
            let path = path.split('?').next().unwrap_or_default();
            let target = if path.is_empty() {
                page.clone()
            } else if path.starts_with('/') {
                broken.push(format!("{rel}: {link}: root-absolute; the site is served from a project path"));
                continue;
            } else {
                let decoded = percent_encoding::percent_decode_str(path).decode_utf8_lossy().to_string();
                let t = page.parent().unwrap_or(site).join(decoded);
                if t.is_dir() {
                    t.join("index.html")
                } else {
                    t
                }
            };
            let Some(target) = normalize(target.strip_prefix(site).unwrap_or(&target)).map(|t| site.join(t)) else {
                broken.push(format!("{rel}: {link}: outside the site"));
                continue;
            };
            if !target.is_file() {
                broken.push(format!("{rel}: {link}: the site has no such file"));
                continue;
            }
            if let Some(a) = anchor.filter(|a| !a.is_empty()) {
                let Some(html) = pages.get(&target) else { continue };
                let held = page_ids.entry(target.clone()).or_insert_with(|| ids(html));
                if !held.contains(&a) {
                    broken.push(format!("{rel}: {link}: no element with id \"{a}\""));
                }
            }
        }
    }
    broken
}

fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_are_github_s() {
        let mut s = Slugs::default();
        assert_eq!(s.next("3. Evaluation rules"), "3-evaluation-rules");
        assert_eq!(s.next("`synaptext site --out DIR`"), "synaptext-site---out-dir");
        assert_eq!(s.next("JSON output and exit codes"), "json-output-and-exit-codes");
        assert_eq!(s.next("3. Evaluation rules"), "3-evaluation-rules-1");
        assert_eq!(s.next("Données: Ü & ß"), "données-ü--ß");
    }

    #[test]
    fn a_path_climbing_above_the_root_is_refused() {
        assert_eq!(normalize(Path::new("docs/../README.md")).as_deref(), Some("README.md"));
        assert_eq!(normalize(Path::new("docs/./a/../b.md")).as_deref(), Some("docs/b.md"));
        assert_eq!(normalize(Path::new("../x")), None);
    }

    /// A repository with two docs, an image, a template and a CLI of two commands, one nested.
    fn repo() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let r = d.path();
        for (p, t) in [
            ("README.md", "# Thing\n\n<!-- description: A page. -->\n\n[![Release](https://img.example.org/v.svg)](https://example.org/rel)\n\nSee [the guide](docs/guide.md#2-usage), [code](crates/x/src/lib.rs), [top](#thing) and ![fig](docs/figures/a.svg).\n<a href=\"docs/guide.md\">raw</a>\n\n## Quick start\n\n### Your first dev run (CPU, a few minutes)\n"),
            ("AGENTS.md", "# For agents\n\n<!-- description: A page. -->\n\n`synaptext go`\n"),
            ("CONTRIBUTING.md", "# Contributing\n\n<!-- description: A page. -->\n\nSee [the maintainers](docs/maintainers.md), [the licence](LICENSE), [a test](tests/test_x.py), [security](.github/SECURITY.md) and [the templates](.github/ISSUE_TEMPLATE/).\n"),
            ("docs/maintainers.md", "# Maintainers\n\n<!-- nav: Who maintains it -->\n<!-- description: A page. -->\n\nWrite to [the maintainer](mailto:someone@example.org). How to help: [contributing](../CONTRIBUTING.md).\n"),
            ("LICENSE", ""),
            ("tests/test_x.py", ""),
            (".github/SECURITY.md", "# Security\n"),
            (".github/ISSUE_TEMPLATE/bug.md", ""),
            ("docs/guide.md", "# Guide\n\n<!-- description: How to use it,\n   in \"two\" lines. -->\n\n## 2. Usage\n\nBack to [the start](../README.md).\n\n## 2. Usage\n"),
            ("docs/COVERAGE.md", "# Coverage\n\n| Method | Published |\n|---|---|\n| A | 39.31 |\n"),
            ("docs/quotes.md", "# Quotes\n\nA published value within 2.0 points; our value 0.3931 is measured.\n"),
            ("pipeline/published/targets.csv", "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
             a,f,m,d,c,bleu1,sentence,10,0.3931,paper,Someone 2020 Table 2,\nb,f,m,d,c,bleu4,sentence,10,2.0,paper,Someone 2020,\n"),
            ("docs/figures/a.svg", "<svg/>"),
            ("crates/x/src/lib.rs", ""),
            (GUIDE, "# cli\n\n<!-- description: A page. -->\n\n## Commands\n\n### JSON output and exit codes\n\n| Code | Meaning |\n|---|---|\n| 0 | ok |\n\n### `synaptext go [--fast]`\n\n`synaptext go deep` too.\n"),
            ("docs/site/docs.html", "<html><head><title><!-- synaptext:title --></title><meta name=\"description\" content=\"<!-- synaptext:description -->\"></head><body><a href=\"{{repository}}\">r</a><nav><!-- synaptext:sidebar --></nav><main><!-- synaptext:doc --><p><!-- synaptext:source --></p></main></body></html>"),
        ] {
            std::fs::create_dir_all(r.join(p).parent().unwrap()).unwrap();
            std::fs::write(r.join(p), t).unwrap();
        }
        d
    }

    fn cli() -> Command {
        Command::new("x")
            .version("1.0")
            .arg(Arg::new("json").long("json").global(true).action(ArgAction::SetTrue).help("JSON"))
            .subcommand(
                Command::new("go")
                    .about("Go somewhere")
                    .arg(Arg::new("fast").long("fast").action(ArgAction::SetTrue).help("Faster"))
                    .arg(Arg::new("gpu").long("gpu").value_name("N").action(ArgAction::Append).help("A card"))
                    .subcommand(Command::new("deep").about("Deeper").arg(Arg::new("what").required(true).help("What"))),
            )
    }

    #[test]
    fn design_records_get_their_own_heading_and_the_docs_index_is_not_a_page() {
        let d = repo();
        let r = d.path();
        let site = r.join("out");
        let no_design = build(r, &site, "https://example.org/repo", "abc1234", &cli()).unwrap().unwrap();
        let index = std::fs::read_to_string(site.join(OUT_DIR).join("index.html")).unwrap();
        assert!(!index.contains(DESIGN_GROUP), "no design records, no heading: {index}");
        for (p, t) in [
            (
                "docs/design/plan.md",
                "# Plan\n\n<!-- description: A record. -->\n\nBuilt as [the guide](../guide.md#2-usage) says.\n",
            ),
            ("docs/README.md", "# Docs\n\n[Guide](guide.md) · [Plan](design/plan.md)\n"),
        ] {
            std::fs::create_dir_all(r.join(p).parent().unwrap()).unwrap();
            std::fs::write(r.join(p), t).unwrap();
        }
        let site = r.join("out2");
        let b = build(r, &site, "https://example.org/repo", "abc1234", &cli()).unwrap().unwrap();
        assert_eq!(b.pages, no_design.pages + 1, "the record is a page; docs/README.md is not");
        let docs = site.join(OUT_DIR);
        assert!(!docs.join("README.html").exists());
        let plan = std::fs::read_to_string(docs.join("plan.html")).unwrap();
        assert!(plan.contains("href=\"guide.html#2-usage\""), "{plan}");
        let sidebar = plan.split(&format!("<h2>{DESIGN_GROUP}</h2>")).nth(1).expect("the design heading");
        assert!(sidebar.contains("href=\"plan.html\""), "{sidebar}");
        let guides = plan.split("<h2>Guides</h2>").nth(1).unwrap().split("<h2>").next().unwrap();
        assert!(!guides.contains("plan.html"), "a design record is not a guide: {guides}");
    }

    #[test]
    fn the_docs_render_with_their_links_resolved_and_every_command_in_the_reference() {
        let d = repo();
        let r = d.path();
        let site = r.join("out");
        let b = build(r, &site, "https://example.org/repo", "abc1234", &cli()).unwrap().unwrap();
        assert_eq!((b.pages, b.commands), (7, 2), "README, AGENTS, CONTRIBUTING, maintainers, cli, cli-guide, guide");
        let left: Vec<&str> = b.left_out.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(left, ["docs/COVERAGE.md", "docs/quotes.md"], "{:?}", b.left_out);
        let docs = site.join(OUT_DIR);
        let index = std::fs::read_to_string(docs.join("index.html")).unwrap();
        assert!(index.contains("href=\"guide.html#2-usage\""), "{index}");
        assert!(index.contains("href=\"https://example.org/repo/blob/abc1234/crates/x/src/lib.rs\""));
        assert!(index.contains("src=\"files/docs/figures/a.svg\"") && docs.join("files/docs/figures/a.svg").is_file());
        assert!(index.contains("<a href=\"guide.html\">raw</a>"), "raw HTML links are rewritten too");
        assert!(index.contains("<h1 id=\"thing\">") && index.contains("href=\"https://example.org/repo\""));
        assert!(index.contains("<a href=\"https://example.org/rel\">Release</a>"), "a badge is its alt text: {index}");
        assert!(!index.contains("img.example.org"), "no image from another host");
        let guide = std::fs::read_to_string(docs.join("guide.html")).unwrap();
        assert!(
            guide.contains("id=\"2-usage\"")
                && guide.contains("id=\"2-usage-1\"")
                && guide.contains("href=\"index.html\"")
        );
        assert!(!docs.join("COVERAGE.html").exists());
        let cli = std::fs::read_to_string(docs.join("cli.html")).unwrap();
        for want in [
            "id=\"cmd-go\"",
            "id=\"cmd-go-deep\"",
            "--gpu &lt;N&gt;",
            "repeatable",
            "&lt;WHAT&gt;",
            "required",
            "Usage: synaptext go deep",
            "json-output-and-exit-codes",
            "<td>0</td>",
            "cli-guide.html#synaptext-go---fast",
            "<p>Go somewhere</p>",
        ] {
            assert!(cli.contains(want), "cli.html lacks {want}");
        }
        assert!(cli.contains("<li><a href=\"cli.html\" aria-current=\"page\">CLI reference</a>"));
        assert_eq!(check_links(&site), Vec::<String>::new());
    }

    #[test]
    fn contributing_and_the_maintainers_are_start_pages_with_their_links_resolved() {
        let d = repo();
        let r = d.path();
        let site = r.join("out");
        build(r, &site, "https://example.org/repo", "abc1234", &cli()).unwrap().unwrap();
        let docs = site.join(OUT_DIR);
        let page = std::fs::read_to_string(docs.join("contributing.html")).unwrap();
        // Start is the path a newcomer takes: the overview, its quick start, contributing, the maintainers (under
        // their `nav:` title), and the agents page last.
        let start = page.split("<h2>Start</h2>").nth(1).unwrap().split("<h2>").next().unwrap();
        let links: Vec<&str> = start
            .split("<li><a href=\"")
            .skip(1)
            .map(|l| l.split('<').next().unwrap())
            .filter(|l| !l.starts_with('#'))
            .collect();
        assert_eq!(
            links,
            [
                "index.html\">Overview",
                "index.html#quick-start\">Quick start",
                "contributing.html\" aria-current=\"page\">Contributing",
                "maintainers.html\">Who maintains it",
                "agents.html\">For coding agents",
            ],
            "{start}"
        );
        // A page is linked as a page; a root file, a test and .github/ as the repository's copy at the commit.
        for want in [
            "href=\"maintainers.html\"",
            "href=\"https://example.org/repo/blob/abc1234/LICENSE\"",
            "href=\"https://example.org/repo/blob/abc1234/tests/test_x.py\"",
            "href=\"https://example.org/repo/blob/abc1234/.github/SECURITY.md\"",
            "href=\"https://example.org/repo/tree/abc1234/.github/ISSUE_TEMPLATE\"",
        ] {
            assert!(page.contains(want), "contributing.html lacks {want}: {page}");
        }
        let maintainers = std::fs::read_to_string(docs.join("maintainers.html")).unwrap();
        assert!(maintainers.contains("href=\"mailto:someone@example.org\""), "{maintainers}");
        assert!(maintainers.contains("href=\"contributing.html\""), "{maintainers}");
        assert_eq!(check_links(&site), Vec::<String>::new());
        // A repository without CONTRIBUTING.md builds without the page.
        std::fs::remove_file(r.join("CONTRIBUTING.md")).unwrap();
        std::fs::write(r.join("docs/maintainers.md"), "# Maintainers\n\n<!-- description: A page. -->\n\n").unwrap();
        let b = build(r, &r.join("out2"), "https://example.org/repo", "abc1234", &cli()).unwrap().unwrap();
        assert_eq!(b.pages, 6);
        assert!(!r.join("out2").join(OUT_DIR).join("contributing.html").exists());
    }

    #[test]
    fn every_page_carries_its_description_and_a_page_without_one_stops_the_build() {
        let d = repo();
        let r = d.path();
        let site = r.join("out");
        build(r, &site, "https://example.org/repo", "abc", &cli()).unwrap().unwrap();
        let docs = site.join(OUT_DIR);
        let guide = std::fs::read_to_string(docs.join("guide.html")).unwrap();
        assert!(
            guide.contains(r#"<meta name="description" content="How to use it, in &quot;two&quot; lines.">"#),
            "{guide}"
        );
        let cli_page = std::fs::read_to_string(docs.join("cli.html")).unwrap();
        assert!(cli_page.contains(&format!("content=\"{CLI_DESCRIPTION}\"")));
        // Only in the head: the comment is not left in the page's body.
        assert_eq!(guide.matches("How to use it").count(), 1, "{guide}");
        // Missing, or longer than a search result shows.
        std::fs::write(r.join("docs/guide.md"), "# Guide\n\n## 2. Usage\n").unwrap();
        let long = format!("# For agents\n\n<!-- description: {} -->\n", "word ".repeat(40));
        std::fs::write(r.join("AGENTS.md"), long).unwrap();
        let e = build(r, &r.join("out2"), "https://example.org/repo", "abc", &cli()).unwrap_err().to_string();
        assert!(e.contains("docs/guide.md gives no description"), "{e}");
        assert!(e.contains("AGENTS.md: its description has 199 characters, more than 160"), "{e}");
    }

    #[test]
    fn guides_follow_their_order_and_the_rest_by_file_name() {
        let d = repo();
        let r = d.path();
        for (f, t) in [("ci", "CI"), ("audit", "Audit"), ("zeta", "Zeta"), ("alpha", "Alpha")] {
            let text = format!("# {t}\n\n<!-- description: {t}. -->\n");
            std::fs::write(r.join(format!("docs/{f}.md")), text).unwrap();
        }
        let site = r.join("out");
        build(r, &site, "https://example.org/repo", "abc", &cli()).unwrap().unwrap();
        let page = std::fs::read_to_string(site.join(OUT_DIR).join("audit.html")).unwrap();
        let guides = page.split("<h2>Guides</h2>").nth(1).unwrap().split("<h2>").next().unwrap();
        let at = |p: &str| guides.find(&format!("<a href=\"{p}\"")).unwrap_or_else(|| panic!("{p}: {guides}"));
        // audit and ci are in GUIDES_ORDER, audit first; the others follow by file name.
        assert!(at("audit.html") < at("ci.html") && at("ci.html") < at("alpha.html"), "{guides}");
        assert!(at("alpha.html") < at("guide.html") && at("guide.html") < at("zeta.html"), "{guides}");
    }

    #[test]
    fn a_command_without_its_own_guide_section_links_its_docs_page_and_the_headings_nest() {
        let d = repo();
        let r = d.path();
        let guide = std::fs::read_to_string(r.join(GUIDE)).unwrap();
        std::fs::write(r.join(GUIDE), format!("{guide}\n`synaptext audit` is described in docs/audit.md.\n")).unwrap();
        std::fs::write(
            r.join("docs/audit.md"),
            "# Audit\n\n<!-- description: Audit. -->\n<!-- nav: Audit a decoder -->\n",
        )
        .unwrap();
        let cli = cli().subcommand(Command::new("audit").about("Audit a decoder"));
        let site = r.join("out");
        build(r, &site, "https://example.org/repo", "abc", &cli).unwrap().unwrap();
        let page = std::fs::read_to_string(site.join(OUT_DIR).join("cli.html")).unwrap();
        let entry = page.split("id=\"cmd-audit\"").nth(1).unwrap();
        assert!(entry.contains("How it works: <a href=\"audit.html\">Audit a decoder</a>"), "{entry}");
        assert!(!page.contains("href=\"cli-guide.html#commands\""), "never the guide's whole command list");
        // h1, then h2 for the JSON section, the global options and the command list, and h3 for each command
        let levels: Vec<&str> = Regex::new(r"<h([1-6])")
            .unwrap()
            .captures_iter(page.split("<main").nth(1).unwrap())
            .map(|c| c.get(1).unwrap().as_str())
            .collect();
        assert_eq!(&levels[..4], ["1", "2", "2", "2"], "{levels:?}");
        assert!(levels[4..].iter().all(|l| *l >= "3"), "{levels:?}");
        assert_eq!(check_links(&site), Vec::<String>::new());
    }

    #[test]
    fn headings_move_to_a_level_and_code_blocks_stay() {
        let md = "### JSON\n\ntext\n\n#### Codes\n\n```bash\n# a comment\n```\n";
        assert_eq!(shift_headings(md, 2), "## JSON\n\ntext\n\n### Codes\n\n```bash\n# a comment\n```");
        assert_eq!(shift_headings("# A\n## B", 2), "## A\n### B");
    }

    #[test]
    fn an_email_address_is_a_mailto_link_not_a_path() {
        assert!(is_email("someone@example.org") && !is_email("docs/a@b.md") && !is_email("a@b"));
        let d = repo();
        let r = d.path();
        // The heading stays: README.md links to guide.html#2-usage.
        let text = "# Guide\n\n<!-- description: A page. -->\n\n## 2. Usage\n\nWrite to <someone@example.org> or [the list](mailto:list@example.org).\n";
        std::fs::write(r.join("docs/guide.md"), text).unwrap();
        let site = r.join("out");
        build(r, &site, "https://example.org/repo", "abc", &cli()).unwrap().unwrap();
        let guide = std::fs::read_to_string(site.join(OUT_DIR).join("guide.html")).unwrap();
        assert!(guide.contains("href=\"mailto:someone@example.org\""), "{guide}");
        assert!(guide.contains("href=\"mailto:list@example.org\""), "{guide}");
        assert_eq!(check_links(&site), Vec::<String>::new());
    }

    #[test]
    fn a_link_to_a_missing_file_or_a_command_the_guide_does_not_name_stops_the_build() {
        let d = repo();
        let r = d.path();
        std::fs::write(
            r.join("docs/guide.md"),
            "# Guide\n\n[gone](missing.md) and [out](../../etc/passwd)\n\n<img src=\"https://img.example.org/a.png\">\n",
        )
        .unwrap();
        let cli = cli().subcommand(Command::new("secret").about("Undocumented"));
        let e = build(r, &r.join("out"), "https://example.org/repo", "abc", &cli).unwrap_err().to_string();
        assert!(e.contains("docs/missing.md, which the repository does not hold"), "{e}");
        assert!(e.contains("leaves the repository"), "{e}");
        assert!(e.contains("the HTML image https://img.example.org/a.png is on another host"), "{e}");
        assert!(e.contains("does not name `synaptext secret`"), "{e}");
    }

    #[test]
    fn the_link_check_finds_missing_files_and_anchors() {
        let d = tempfile::tempdir().unwrap();
        let s = d.path();
        std::fs::create_dir_all(s.join("docs")).unwrap();
        std::fs::write(s.join("index.html"), "<a href=\"docs/a.html#here\">a</a><a href=\"#top\">t</a><a href=\"https://x.org/#no\">x</a><p id=\"top\"></p>").unwrap();
        std::fs::write(
            s.join("docs/a.html"),
            "<h2 id=\"here\"></h2><a href=\"b.html\">b</a><a href=\"../index.html#gone\">g</a><a href=\"/abs\">r</a>",
        )
        .unwrap();
        let b = check_links(s);
        assert_eq!(b.len(), 3, "{b:?}");
        assert!(b.iter().any(|m| m.contains("b.html: the site has no such file")));
        assert!(b.iter().any(|m| m.contains("no element with id \"gone\"")));
        assert!(b.iter().any(|m| m.contains("root-absolute")));
    }

    #[test]
    fn a_published_value_is_found_in_its_context_and_only_there() {
        let d = repo();
        let values = published_values(d.path()).unwrap();
        let keys: Vec<&str> = values.keys().map(String::as_str).collect();
        assert_eq!(keys, ["0.3931", "2.0", "39.31"], "as written, and 0.3931 as its percentage");
        assert_eq!(values["39.31"], ["a"]);
        let empty = tempfile::tempdir().unwrap();
        assert!(published_values(empty.path()).unwrap().is_empty(), "no targets.csv: no values");

        let hits = |src: &str, text: &str| published_hits(src, text, &values);
        assert_eq!(
            hits("docs/a.md", "x\nThe paper reports 39.31 on the test set."),
            ["line 2: 39.31 (a) near 'paper'"]
        );
        assert_eq!(hits("docs/a.md", "Published: 0.3931").len(), 1);
        for quiet in [
            "We measured 39.31 on the test set.",         // no context word
            "The published value; 139.31 is ours.",       // part of a longer number
            "Published with version 2.0.1 of the tool.",  // a version
            "The paper's 39.315 is rounded differently.", // a longer number
        ] {
            assert!(hits("docs/a.md", quiet).is_empty(), "{quiet}");
        }
        // "paper" ends 118 characters after the number with ten repeats, 128 with eleven
        let apart = |k: usize| format!("39.31 is ours{} the paper.", " and so on".repeat(k));
        assert_eq!(hits("docs/a.md", &apart(10)).len(), 1, "a context word within {CONTEXT_CHARS} characters");
        assert!(hits("docs/a.md", &apart(11)).is_empty(), "a context word further away");
        // a table: the header of the number's column is its context, and only that column's
        let table = "| Method | Published | Ours |\n|---|:---:|---|\n| A | 39.31 | 0.3931 |\n| B \\| C | 39.31 | x |\n\nAfter: 39.31";
        assert_eq!(
            hits("docs/a.md", table),
            ["line 3: 39.31 (a) in a column headed 'Published'", "line 4: 39.31 (a) in a column headed 'Published'"],
            "the escaped pipe keeps row 4's value in the Published column; the table ends at the blank line"
        );
        assert!(hits("docs/a.md", "| Method | Ours |\n|---|---|\n| A | 39.31 |\n").is_empty(), "no context column");
        let zuco = BTreeMap::from([("1.0".to_string(), vec!["z".to_string()])]);
        assert!(published_hits("docs/extending.md", "The paper used ZuCo 1.0.", &zuco).is_empty(), "allowed");
        assert_eq!(published_hits("docs/other.md", "The paper used ZuCo 1.0.", &zuco).len(), 1, "only on its page");
        // Issue Synaptext#27's labelled block in README.md: passed over between its markers, and only there and only in README.md
        let block = format!(
            "{}\n| Method | Published score |\n|---|---:|\n| A | 39.31 |\n{}\nThe paper reports 39.31.",
            super::super::published::START,
            super::super::published::END
        );
        assert_eq!(hits("README.md", &block), ["line 6: 39.31 (a) near 'paper'"], "after the block, checked");
        assert_eq!(hits("docs/a.md", &block).len(), 2, "another page has no exception");
        let unclosed = format!("{}\nThe published 39.31.", super::super::published::START);
        assert_eq!(hits("README.md", &unclosed).len(), 1, "a start marker alone exempts nothing");
    }

    #[test]
    fn readme_agents_contributing_and_the_guide_with_a_published_value_stop_the_build() {
        for page in ["README.md", "AGENTS.md", CONTRIBUTING, GUIDE] {
            let d = repo();
            let r = d.path();
            let text = std::fs::read_to_string(r.join(page)).unwrap();
            std::fs::write(r.join(page), format!("{text}\nThe paper reports 39.31.\n")).unwrap();
            let e = build(r, &r.join("out"), "https://example.org/repo", "abc", &cli()).unwrap_err().to_string();
            assert!(e.contains(&format!("{page} shows a published value")) && e.contains("39.31 (a)"), "{e}");
        }
    }

    /// The real CLI: every command it offers is in the reference and named in the guide.
    #[test]
    fn every_command_the_cli_offers_is_in_the_reference_and_the_guide() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(guide) = std::fs::read_to_string(repo.join(GUIDE)) else { return };
        let root = crate::cli_command();
        let cmds = commands(&root);
        assert!(cmds.len() >= 40, "{}", cmds.len());
        let missing: Vec<&str> = cmds.iter().map(|c| c.path.as_str()).filter(|p| !names(&guide, p)).collect();
        assert!(missing.is_empty(), "commands the CLI offers but {GUIDE} does not name: {missing:?}");
        let pages = BTreeMap::new();
        let mut ctx = Ctx {
            repo: &repo,
            out: std::env::temp_dir(),
            repository: "https://example.org/repo",
            commit: "main",
            pages,
            titles: BTreeMap::new(),
            errors: Vec::new(),
        };
        let (html, _, n) = cli_reference(&mut ctx, &root, &guide, "cli-guide.html", &[]);
        assert_eq!(n, cmds.len());
        for c in &cmds {
            assert!(html.contains(&format!("id=\"{}\"", anchor(&c.path))), "{} has no entry", c.path);
        }
    }

    /// Where a page shows the comparison with a published value: a column headed with a published value or a
    /// criterion, a tolerance state, a met or missed criterion, or "within N points".
    fn comparison_hits(text: &str) -> Vec<String> {
        let separator = Regex::new(r"^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*$").unwrap();
        let column = Regex::new(r"(?i)^(target|criterion|criteria|survey number|published)").unwrap();
        let state = Regex::new(
            r"(?i)within tolerance|outside tolerance|outside its tolerance|criterion (is |was )?(not )?met|did not hold|within \d",
        )
        .unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let mut hits = Vec::new();
        for (i, line) in lines.iter().copied().enumerate() {
            let is_header = line.contains('|') && lines.get(i + 1).is_some_and(|next| separator.is_match(next));
            if is_header && table_cells(line).iter().any(|c| column.is_match(c.trim())) {
                hits.push(format!("line {}: a column of published values or criteria: {line}", i + 1));
            }
            if let Some(m) = state.find(line) {
                hits.push(format!("line {}: {:?}", i + 1, m.as_str()));
            }
        }
        hits
    }

    #[test]
    fn the_comparison_guard_catches_columns_and_states() {
        for page in [
            "| ID | Experiment | Target (source) | Status |\n|---|---|---|---|\n",
            "| Method | Survey number | Status |\n|---|---|---|\n",
            "| E2.1 | ✅ within tolerance |\n",
            "| E4.5 | ✅ Measured, criterion met on both sides |\n",
            "| E5.5 | The preregistered criterion did not hold |\n",
            "| E2.2 | within 2 points |\n",
        ] {
            assert!(!comparison_hits(page).is_empty(), "{page}");
        }
        let fine = "| ID | Experiment | Source | Status |\n|---|---|---|---|\n\
                    | E1.2 | Targets and tolerances are in targets.csv | labels permuted within session | ✅ |\n";
        assert!(comparison_hits(fine).is_empty(), "{:?}", comparison_hits(fine));
    }

    /// The plan and the coverage page show measured values only: no published value next to a word that names one,
    /// no column of published values or criteria, and no comparison state.
    #[test]
    fn the_plan_and_the_coverage_page_show_measured_values_only() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let published = published_values(&repo).unwrap();
        for page in ["docs/experiments.md", "docs/COVERAGE.md"] {
            let Ok(text) = std::fs::read_to_string(repo.join(page)) else { continue };
            let mut hits = published_hits(page, &text, &published);
            hits.extend(comparison_hits(&text));
            assert!(hits.is_empty(), "{page}: {}", hits.join("\n"));
        }
    }
}
