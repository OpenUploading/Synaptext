//! The "Community results" section of results/README.md (`synaptext dashboard`), and the results site's community board
//! (`community.html`, `synaptext site`) with its link from the main page: every submission under results/submissions/, apart
//! from the bench's own measurements. The board has one overview row per submission, in the order `load_all` gives
//! (kind, protocol, submission time): never ranked by value. Measured values with their controls only
//! (docs/protocol.md §1): no published value, no tolerance, no drift row and no outcome label. Each block names the
//! submitter's fork and commit, the project, the preregistration and the test-use counts.

use super::Entry;
use serde_json::Value;
use std::fmt::Write;

pub const HEADING: &str = "Community results";
pub const ANCHOR: &str = "community";
const INTRO: &str =
    "Results that other researchers measured with the toolkit and submitted under results/submissions/. They \
are not the bench's measurements: `synaptext check` verified the files (hashes, schema, protocol, controls, test-use \
ledger), not the runs. Measured values with their controls only. How to submit one: docs/submit.md.";
const EMPTY: &str = "No community results yet.";
/// The board's overview columns after the submission's title: plain text cells of `View::board`, in this order.
pub const BOARD_HEAD: [&str; 9] = [
    "protocol or data",
    "held-out unit · n · seeds",
    "value, real input",
    "chance or null",
    "real minus each control",
    "tier",
    "preregistered",
    "test uses",
    "submitted by · licence",
];
/// The board page's file in the built site.
pub const BOARD_PAGE: &str = "community.html";
/// More test evaluations of one config than this are flagged (docs/design/dev-layer.md section 7, decision 8).
const MANY_TEST_USES: u64 = 5;

/// What one submission shows, for both renderers: plain text, escaped by each.
pub struct View {
    pub id: String,
    pub title: String,
    pub tag: String,
    pub facts: Vec<String>,
    pub head: Vec<&'static str>,
    pub rows: Vec<Vec<String>>,
    pub notes: Vec<String>,
    pub rel: String,
    /// The board's overview row, one cell per BOARD_HEAD column.
    pub board: Vec<String>,
}

/// The kind-specific cells of the overview row (the tier and the credit are the manifest's).
#[derive(Default)]
struct Board {
    what: String,
    unit: String,
    value: String,
    chance: String,
    controls: String,
    prereg: String,
    test_uses: String,
}

pub fn view(e: &Entry) -> View {
    let m = &e.manifest;
    let mut v = View {
        id: format!("{ANCHOR}-{}-{}", m.family, m.slug),
        title: m.title.clone(),
        tag: String::new(),
        facts: Vec::new(),
        head: Vec::new(),
        rows: Vec::new(),
        notes: Vec::new(),
        rel: e.rel.clone(),
        board: Vec::new(),
    };
    let b = if m.kind == "audit" { audit_view(e, &mut v) } else { dev_view(e, &mut v) };
    v.board = vec![
        b.what,
        b.unit,
        b.value,
        b.chance,
        b.controls,
        m.tier.clone(),
        b.prereg,
        b.test_uses,
        format!("{} · {}", m.submitter.as_deref().unwrap_or("not named"), m.licence),
    ];
    let mut by = format!(
        "Submitted{} on {} · licence {} (declared) · tier {} · Synaptext {}",
        m.submitter.as_deref().map(|s| format!(" by {s}")).unwrap_or_default(),
        m.created_utc.get(..10).unwrap_or(&m.created_utc),
        m.licence,
        m.tier,
        m.synaptext_version
    );
    if let Some(c) = &m.bench_commit {
        let _ = write!(by, " (bench {})", short(c));
    }
    v.facts.push(by);
    if let Some(n) = &m.notes {
        v.facts.push(format!("Note: {n}"));
    }
    v
}

fn dev_view(e: &Entry, v: &mut View) -> Board {
    let m = &e.manifest;
    let r = &e.record;
    let empty = Value::Null;
    let cmp = e.compare.as_ref().unwrap_or(&empty);
    let res = &cmp["result"];
    let pid = m.protocol.as_ref().map(|p| p.id.as_str()).unwrap_or_default();
    v.tag = format!("{pid} · dev run");
    let seeds: Vec<String> = res["seeds"].as_array().into_iter().flatten().map(|s| s.to_string()).collect::<Vec<_>>();
    v.facts.push(format!(
        "Protocol {pid} · held-out unit: {} · {} units, {} participants · seeds {}",
        s(&r["protocol"]["held_out_unit"]),
        num(&res["n_units"]),
        num(&res["n_participants"]),
        seeds.join(", ")
    ));
    if let Some(c) = &m.code {
        let code = match (&c.fork_head, &c.diff_sha256) {
            (Some(h), Some(d)) => format!(
                "fork {} at {} (diff sha256 {}) on {}",
                c.fork_remote.as_deref().unwrap_or("(not public)"),
                short(h),
                d.get(..12).unwrap_or(d),
                c.upstream
            ),
            _ => {
                let knobs: Vec<String> = r
                    .pointer("/lineage/changed_knobs")
                    .and_then(Value::as_object)
                    .map(|o| o.iter().map(|(k, x)| format!("{k} = {x}")).collect())
                    .unwrap_or_default();
                format!(
                    "{} with knob changes ({}), no fork",
                    c.upstream,
                    if knobs.is_empty() { "none".into() } else { knobs.join(", ") }
                )
            }
        };
        v.facts.push(format!("Code: {} · method {}", code, c.method));
        let mut run = format!("Config {}, run {}; anchor run {}, same machine", c.config, c.run_id, c.anchor_run_id);
        if let Some(g) = res.pointer("/arms/variant/gpu").and_then(Value::as_str) {
            let _ = write!(run, " ({g})");
        }
        let _ = write!(run, " · project {}", c.project);
        match (&c.project_remote, &c.project_commit) {
            (Some(rm), Some(cm)) => {
                let _ = write!(run, " ({rm} at {})", short(cm));
            }
            (None, Some(cm)) => {
                let _ = write!(run, " (commit {})", short(cm));
            }
            _ => {}
        }
        v.facts.push(run);
    }
    let pr = &cmp["preregistration"];
    v.facts.push(match pr["state"].as_str() {
        Some(st @ ("before_first_test_use" | "after_first_test_use")) => format!(
            "Preregistered {} the first test use: \"{}\" (expected direction: {}, headline {})",
            if st == "before_first_test_use" { "before" } else { "after" },
            s(&pr["hypothesis"]),
            s(&pr["direction"]),
            s(&pr["headline"])
        ),
        _ => "Not preregistered".into(),
    });
    let tu = &res["test_use"];
    v.facts.push(format!(
        "Test uses: this config {}, configs of the project {}, against this anchor {}{}",
        num(&tu["config"]),
        num(&tu["project"]),
        num(&tu["against_this_anchor"]),
        if tu["config"].as_u64().is_some_and(|n| n > MANY_TEST_USES) {
            format!(" (more than {MANY_TEST_USES} test evaluations of this config)")
        } else {
            String::new()
        }
    ));

    v.head = vec!["quantity", "submitted run", "anchor, same machine", "difference", "p"];
    let headline = res.pointer("/rule/headline").and_then(Value::as_str).unwrap_or_default().to_string();
    let metrics = res["metrics"].as_object().cloned().unwrap_or_default();
    let mut order: Vec<(&String, &Value)> = metrics.iter().collect();
    order.sort_by_key(|(k, x)| (k.as_str() != headline, x["primary"] != Value::Bool(true), k.to_string()));
    for (k, x) in order {
        let label = format!("{k}, {}{}", s(&x["cell"]), if k.as_str() == headline { " (headline)" } else { "" });
        let p = if x["primary"] == Value::Bool(true) { format!("{} (Holm)", p(&x["p_holm"])) } else { p(&x["p_raw"]) };
        v.rows.push(vec![
            label,
            pm(&x["variant"], &x["diff_seed_sd"]["variant"]),
            pm(&x["against"], &x["diff_seed_sd"]["against"]),
            signed(&x["diff"]),
            p,
        ]);
    }
    for (cell, c) in res["cells"].as_object().into_iter().flatten() {
        if c["in_verdict"] == Value::Bool(true) {
            continue;
        }
        let x = &c["metrics"][headline.as_str()];
        if x.is_null() {
            continue;
        }
        v.rows.push(vec![
            format!("control {cell}, {headline}"),
            pm(&x["variant"], &x["variant_sd"]),
            pm(&x["against"], &x["against_sd"]),
            signed(&x["diff"]),
            String::new(),
        ]);
    }
    for (ctrl, d) in res["did"].as_object().into_iter().flatten() {
        v.rows.push(vec![
            format!("real minus {ctrl}, {headline} (difference in differences)"),
            signed(&d["variant_real_minus_ctrl"]),
            signed(&d["against_real_minus_ctrl"]),
            signed(&d["diff"]),
            format!("{} (one-sided)", p(&d["p"])),
        ]);
    }
    let pp = &res["per_participant"];
    if !pp.is_null() {
        v.notes.push(format!(
            "Per participant, {headline}: q < {} for {} of {} participants ({} higher for the submitted run, {} for \
             the anchor; Benjamini-Hochberg).",
            num(&res["rule"]["alpha"]),
            num(&pp["k"]),
            num(&pp["n"]),
            num(&pp["k_better"]),
            num(&pp["k_worse"])
        ));
    }
    v.notes.push(
        "Values in points (fractions × 100); ± is one standard deviation across seeds. p: paired swap test over units \
         (synaptext compare)."
            .into(),
    );
    let hx = &res["metrics"][headline.as_str()];
    let null = &cmp["nulls"]["variant"];
    let controls: Vec<String> = res["did"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(ctrl, d)| format!("{ctrl} {}", signed(&d["variant_real_minus_ctrl"])))
        .collect();
    Board {
        what: format!("{pid} · dev run"),
        unit: format!(
            "{} · {} units, {} participants · seeds {}",
            s(&r["protocol"]["held_out_unit"]),
            num(&res["n_units"]),
            num(&res["n_participants"]),
            seeds.join(", ")
        ),
        value: format!("{headline}: {}", pm(&hx["variant"], &hx["diff_seed_sd"]["variant"])),
        chance: match pts(&null["mean"]) {
            Some(m) => format!("null mean {m}"),
            None => "none in the record; see the controls".into(),
        },
        controls: if controls.is_empty() { "none".into() } else { controls.join("; ") },
        prereg: match pr["state"].as_str() {
            Some("before_first_test_use") => "before the first test use".into(),
            Some("after_first_test_use") => "after the first test use".into(),
            _ => "no".into(),
        },
        test_uses: format!("{} (this config)", num(&tu["config"])),
    }
}

fn audit_view(e: &Entry, v: &mut View) -> Board {
    let r = &e.record;
    let a = e.manifest.audit.as_ref();
    let metric = a.map(|a| a.metric.clone()).unwrap_or_default();
    let held = a.map(|a| a.held_out_unit.clone()).unwrap_or_default();
    v.tag = "synaptext audit".into();
    v.facts.push(format!(
        "Audit of {} ({} mode) · task {} · metric {metric} · held-out unit: {held} · {} test items, {} seed(s)",
        a.map(|a| a.label.as_str()).unwrap_or_default(),
        s(&r["mode"]),
        s(&r["task"]),
        num(&r["n"]["test_items"]),
        num(&r["n"]["seeds"])
    ));
    if let Some(d) = r["dataset"].as_str() {
        v.facts.push(format!("Data: {d}"));
    }
    v.head = vec!["quantity", "value", "p"];
    let sm = &r["summary"];
    v.rows.push(vec![format!("{metric}, real input (mean over seeds)"), f4(&sm["real"]["value"]), String::new()]);
    if let Some(c) = r["chance"]["nominal"].as_f64() {
        v.rows.push(vec!["nominal chance".into(), format!("{c:.4}"), String::new()]);
    }
    let null = &sm["null"];
    if !null.is_null() {
        v.rows.push(vec![
            format!(
                "pairing null{}: mean (5th to 95th percentile)",
                null["within"].as_str().map(|w| format!(" within {w}")).unwrap_or_default()
            ),
            format!("{} ({} to {})", f4(&null["mean"]), f4(&null["q05"]), f4(&null["q95"])),
            p(&null["p"]),
        ]);
    }
    if let Some(x) = r["chance"]["refit_null_mean"].as_f64() {
        v.rows.push(vec!["refit null: mean".into(), format!("{x:.4}"), String::new()]);
    }
    for (name, c) in sm["controls"].as_object().into_iter().flatten() {
        v.rows.push(vec![
            format!("control {name}"),
            f4(&c["value"]),
            format!("{} (real against control, swap test)", p(&c["swap_p"])),
        ]);
        v.rows.push(vec![
            format!("real minus control {name}"),
            pm4(&c["real_minus_control"], &c["gap_seed_sd"]),
            String::new(),
        ]);
    }
    let lk = &r["split_leakage"]["per_unit"][held.as_str()];
    if !lk.is_null() {
        v.rows.push(vec![
            format!("test rows whose {held} is in that fold's training set"),
            format!("{} of {}", num(&lk["test_rows_affected"]), num(&r["split_leakage"]["n_test_rows"])),
            String::new(),
        ]);
    }
    v.notes.push(
        "Values on the metric's own scale, as `synaptext audit` computed them; ± is one standard deviation across seeds."
            .into(),
    );
    let seeds: Vec<String> =
        sm["real"]["per_seed"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    let controls: Vec<String> = sm["controls"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, c)| format!("{name} {}", pm4(&c["real_minus_control"], &c["gap_seed_sd"])))
        .collect();
    let mut chance = Vec::new();
    if let Some(c) = r["chance"]["nominal"].as_f64() {
        chance.push(format!("nominal {c:.4}"));
    }
    if !null.is_null() {
        chance.push(format!("null mean {} ({} to {})", f4(&null["mean"]), f4(&null["q05"]), f4(&null["q95"])));
    }
    Board {
        what: format!("{} · audit", r["dataset"].as_str().unwrap_or("data not named")),
        unit: format!(
            "{held} · {} test items · {}",
            num(&r["n"]["test_items"]),
            if seeds.is_empty() {
                format!("{} seed(s)", num(&r["n"]["seeds"]))
            } else {
                format!("seeds {}", seeds.join(", "))
            }
        ),
        value: format!("{metric}: {}", pm4(&sm["real"]["value"], &seed_sd(&sm["real"]["per_seed"]))),
        chance: if chance.is_empty() { "n/a".into() } else { chance.join("; ") },
        controls: if controls.is_empty() { "none".into() } else { controls.join("; ") },
        prereg: "n/a (audit)".into(),
        test_uses: "n/a (audit)".into(),
    }
}

// ------------------------------------------------------------------------------------------------------- markdown

/// The section for results/README.md.
pub fn markdown(entries: &[Entry]) -> String {
    let mut s = format!(
        "\n## {HEADING}\n\n{}\n",
        md(INTRO)
            .replace("results/submissions/", "[results/submissions/](results/submissions/)")
            .replace("docs/submit.md", "[docs/submit.md](docs/submit.md)",)
    );
    if entries.is_empty() {
        let _ = writeln!(s, "\n{EMPTY}");
        return s;
    }
    for e in entries {
        let v = view(e);
        let _ = write!(s, "\n### {}\n\n", md(&v.title));
        let _ = writeln!(s, "<small>{} · [files]({}/)</small>\n", md(&v.tag), v.rel);
        for f in &v.facts {
            let _ = writeln!(s, "- {}", md(f));
        }
        s.push('\n');
        let _ = writeln!(s, "| {} |", v.head.join(" | "));
        let _ = writeln!(s, "|{}", "---|".repeat(v.head.len()));
        for row in &v.rows {
            let _ = writeln!(s, "| {} |", row.iter().map(|c| md(c)).collect::<Vec<_>>().join(" | "));
        }
        for n in &v.notes {
            let _ = write!(s, "\n{}\n", md(n));
        }
    }
    s
}

/// Text from a submission, safe in Markdown and in a table cell.
fn md(t: &str) -> String {
    t.replace('\n', " ").replace('|', "\\|").replace('<', "&lt;").replace('>', "&gt;")
}

// ----------------------------------------------------------------------------------------------------------- html

/// Each submission's block; with `commit`, a line saying how to cite it.
fn blocks(views: &[View], files: &str, commit: Option<&str>) -> String {
    let mut s = String::from("<section class=\"family\" data-family=\"community\">");
    for v in views {
        let _ = write!(
            s,
            "<details class=\"exp\" id=\"{}\"><summary><span class=\"exp-name\">{}</span> <small>{}</small></summary>",
            esc(&v.id),
            esc(&v.title),
            esc(&v.tag)
        );
        s.push_str("<ul class=\"facts\">");
        for f in &v.facts {
            let _ = write!(s, "<li>{}</li>", esc(f));
        }
        s.push_str("</ul><table class=\"community\"><thead><tr>");
        for h in &v.head {
            let _ = write!(s, "<th>{}</th>", esc(h));
        }
        s.push_str("</tr></thead><tbody>");
        for row in &v.rows {
            s.push_str("<tr>");
            for c in row {
                let _ = write!(s, "<td>{}</td>", esc(c));
            }
            s.push_str("</tr>");
        }
        s.push_str("</tbody></table>");
        for n in &v.notes {
            let _ = write!(s, "<p class=\"note\">{}</p>", esc(n));
        }
        if let Some(c) = commit {
            let _ = write!(
                s,
                "<p class=\"note\">Cite as: Synaptext community submission {}, at commit {}.</p>",
                esc(&v.rel),
                esc(short(c))
            );
        }
        let _ = write!(s, "<p><a href=\"{}/{}\">files</a></p></details>", esc(files), esc(&v.rel));
    }
    s.push_str("</section>");
    s
}

/// The main page's community section: the heading, the intro and a link to the board, which holds the submissions.
pub fn link_html(entries: &[Entry]) -> String {
    let n = entries.len();
    format!(
        "<h2>{HEADING}</h2><p class=\"sub\">{}</p><p class=\"links\"><a href=\"{BOARD_PAGE}\">{}</a></p>",
        esc(INTRO),
        match n {
            0 => "The community board: no submissions yet".to_string(),
            1 => "The community board: 1 submission".to_string(),
            n => format!("The community board: {n} submissions"),
        }
    )
}

/// The board page's body (`<!-- synaptext:board -->` of docs/site/community.html): the overview table, one row per
/// submission in `load_all`'s order, then each submission's block. `files` is the URL prefix of the repository at the
/// page's commit, `commit` that commit.
pub fn board_html(entries: &[Entry], files: &str, commit: &str) -> String {
    let mut s = format!("<h1>{HEADING}</h1><p class=\"sub\">{}</p>", esc(INTRO));
    if entries.is_empty() {
        let _ = write!(
            s,
            "<p class=\"sub\">{EMPTY} To add one, see <a href=\"{}/docs/submit.md\">docs/submit.md</a>.</p>",
            esc(files)
        );
        return s;
    }
    s.push_str(
        "<p class=\"sub\">One row per submission, in order of kind, protocol and submission date, not ranked: the \
         measured value with the controls the bench shows for its own runs, the tier, the preregistration, the test \
         uses and the credit.</p><div class=\"tablewrap\"><table class=\"board\"><thead><tr><th>submission</th>",
    );
    for h in BOARD_HEAD {
        let _ = write!(s, "<th>{}</th>", esc(h));
    }
    s.push_str("</tr></thead><tbody>");
    let views: Vec<View> = entries.iter().map(view).collect();
    for v in &views {
        let _ = write!(s, "<tr><td><a href=\"#{}\">{}</a></td>", esc(&v.id), esc(&v.title));
        for c in &v.board {
            let _ = write!(s, "<td>{}</td>", esc(c));
        }
        s.push_str("</tr>");
    }
    s.push_str("</tbody></table></div>");
    s.push_str(&blocks(&views, files, Some(commit)));
    s
}

fn esc(t: &str) -> String {
    t.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

// --------------------------------------------------------------------------------------------------------- format

fn s(v: &Value) -> String {
    v.as_str().map(String::from).unwrap_or_else(|| if v.is_null() { "n/a".into() } else { v.to_string() })
}

fn num(v: &Value) -> String {
    match v {
        Value::Null => "n/a".into(),
        Value::String(x) => x.clone(),
        x => x.to_string(),
    }
}

fn short(c: &str) -> &str {
    c.get(..7).unwrap_or(c)
}

/// A fraction in points, two decimals.
fn pts(v: &Value) -> Option<String> {
    v.as_f64().map(|x| format!("{:.2}", x * 100.0))
}

fn pm(v: &Value, sd: &Value) -> String {
    match (pts(v), pts(sd)) {
        (Some(a), Some(b)) => format!("{a} ± {b}"),
        (Some(a), None) => a,
        _ => "n/a".into(),
    }
}

fn signed(v: &Value) -> String {
    v.as_f64().map_or("n/a".into(), |x| format!("{:+.2}", x * 100.0))
}

fn p(v: &Value) -> String {
    v.as_f64().map_or("n/a".into(), |x| if x < 0.001 { format!("{x:.1e}") } else { format!("{x:.3}") })
}

/// A value on the metric's own scale, four decimals, with its spread across seeds where there is one.
fn pm4(v: &Value, sd: &Value) -> String {
    match (v.as_f64(), sd.as_f64()) {
        (Some(a), Some(b)) => format!("{a:.4} ± {b:.4}"),
        (Some(a), None) => format!("{a:.4}"),
        _ => "n/a".into(),
    }
}

/// The standard deviation across seeds (n − 1) of a `{seed: value}` map; null for fewer than two seeds.
fn seed_sd(per_seed: &Value) -> Value {
    let xs: Vec<f64> = per_seed.as_object().into_iter().flatten().filter_map(|(_, x)| x.as_f64()).collect();
    if xs.len() < 2 {
        return Value::Null;
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    serde_json::json!(var.sqrt())
}

fn f4(v: &Value) -> String {
    v.as_f64().map_or("n/a".into(), |x| format!("{x:.4}"))
}
