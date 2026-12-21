//! `synaptext audit --export latex|markdown`: an audit record as text for a paper. Three parts, all from the record:
//! (a) a table of every check (measured value, what it is compared with, p, outcome), (b) a Methods paragraph made of
//! the record's facts and each check's own reason, and (c) a BibTeX entry for the bench. Nothing is added that the
//! record does not hold: no adjectives, nothing about the paper. The same record and citation give the same bytes.
//!
//! The citation is the repository's CITATION.cff when it has one, else the BibTeX block of README.md's "Citing"
//! section (what the repository asks to be cited until then).

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Format {
    Latex,
    Markdown,
}

impl Format {
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Latex => "latex",
            Format::Markdown => "markdown",
        }
    }
}

/// What the export cites for the bench.
#[derive(Clone, Debug, PartialEq)]
pub struct Citation {
    /// "CITATION.cff" or "README.md".
    pub source: String,
    pub key: String,
    /// The entry; from CITATION.cff it is built per record (the version and commit that ran), so it is kept as fields.
    pub entry: Entry,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    /// A BibTeX entry used as written (README.md's).
    Verbatim(String),
    /// A @software entry from CITATION.cff.
    Software {
        title: String,
        authors: Vec<String>,
        year: Option<String>,
        version: Option<String>,
        url: Option<String>,
        doi: Option<String>,
    },
}

impl Citation {
    /// CITATION.cff in `repo`, else README.md's "Citing" BibTeX block; None when neither is there.
    pub fn from_repo(repo: &Path) -> Result<Option<Self>> {
        let cff = repo.join("CITATION.cff");
        if cff.is_file() {
            let text = std::fs::read_to_string(&cff).with_context(|| format!("reading {}", cff.display()))?;
            return Ok(Some(from_cff(&text)?));
        }
        let readme = repo.join("README.md");
        if readme.is_file() {
            return Ok(from_readme(&std::fs::read_to_string(&readme)?));
        }
        Ok(None)
    }

    /// The BibTeX entry, for this record.
    pub fn bibtex(&self, rec: &Value) -> String {
        match &self.entry {
            Entry::Verbatim(s) => s.trim_end().to_string() + "\n",
            Entry::Software { title, authors, year, version, url, doi } => {
                let mut f: Vec<(&str, String)> = vec![("title", title.clone())];
                if !authors.is_empty() {
                    f.push(("author", authors.join(" and ")));
                }
                if let Some(y) = year {
                    f.push(("year", y.clone()));
                }
                if let Some(v) = crate::legacy::field(rec, "synaptext_version")
                    .as_str()
                    .map(str::to_string)
                    .or_else(|| version.clone())
                {
                    f.push(("version", v));
                }
                if let Some(u) = url {
                    f.push(("url", u.clone()));
                }
                if let Some(d) = doi {
                    f.push(("doi", d.clone()));
                }
                if let Some(c) = commit(rec) {
                    f.push(("note", format!("commit {c}")));
                }
                let w = f.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
                let body: Vec<String> = f.iter().map(|(k, v)| format!("  {k:w$} = {{{v}}}")).collect();
                format!("@software{{{},\n{}\n}}\n", self.key, body.join(",\n"))
            }
        }
    }
}

/// A minimal reader of the CITATION.cff keys the entry needs: top-level scalars and the `authors` list. Folded and
/// literal blocks (`>-`, `|`) are skipped.
pub fn from_cff(text: &str) -> Result<Citation> {
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    let mut top = std::collections::BTreeMap::new();
    let mut authors: Vec<(Option<String>, Option<String>, Option<String>)> = Vec::new();
    let mut section = String::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('-') {
            let (k, v) = line.split_once(':').unwrap_or((line, ""));
            section = k.trim().to_string();
            let v = v.trim();
            if !v.is_empty() && !v.starts_with('>') && !v.starts_with('|') {
                top.insert(section.clone(), unquote(v));
            }
            continue;
        }
        if section != "authors" {
            continue;
        }
        let t = line.trim_start();
        let item = t.strip_prefix("- ");
        if item.is_some() {
            authors.push((None, None, None));
        }
        let Some((k, v)) = item.unwrap_or(t).split_once(':') else { continue };
        if let Some(a) = authors.last_mut() {
            match k.trim() {
                "family-names" => a.0 = Some(unquote(v)),
                "given-names" => a.1 = Some(unquote(v)),
                "name" => a.2 = Some(unquote(v)),
                _ => {}
            }
        }
    }
    let Some(title) = top.get("title").cloned() else { bail!("CITATION.cff has no title") };
    let authors = authors
        .into_iter()
        .filter_map(|(f, g, n)| match (f, g, n) {
            (Some(f), Some(g), _) => Some(format!("{f}, {g}")),
            (Some(f), None, _) => Some(f),
            (None, _, Some(n)) => Some(format!("{{{n}}}")),
            _ => None,
        })
        .collect();
    let year = top.get("date-released").map(|d| d.chars().take(4).collect());
    Ok(Citation {
        source: "CITATION.cff".into(),
        key: "synaptext".into(),
        entry: Entry::Software {
            title,
            authors,
            year,
            version: top.get("version").cloned(),
            url: top.get("repository-code").or_else(|| top.get("url")).cloned(),
            doi: top.get("doi").cloned(),
        },
    })
}

/// The first ```bibtex block of README.md's "## Citing" section.
pub fn from_readme(text: &str) -> Option<Citation> {
    let sec = &text[text.find("\n## Citing")?..];
    let start = sec.find("```bibtex\n")? + "```bibtex\n".len();
    let block = &sec[start..start + sec[start..].find("```")?];
    let key = regex::Regex::new(r"@\w+\{([^,\s]+),").ok()?.captures(block)?[1].to_string();
    Some(Citation { source: "README.md".into(), key, entry: Entry::Verbatim(block.to_string()) })
}

fn commit(rec: &Value) -> Option<&str> {
    rec["bench_commit"].as_str().filter(|c| !c.is_empty() && *c != "unknown")
}

// ----------------------------------------------------------------------------- numbers and names

/// A number as Python's `%.4f`.
fn f4(v: &Value) -> Option<String> {
    v.as_f64().map(|x| format!("{x:.4}"))
}

/// A number as Python's `%.3g` (what the check reasons print p-values with).
pub fn g3(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    let exp = x.abs().log10().floor() as i32;
    if !(-4..3).contains(&exp) {
        let s = format!("{x:.2e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
        let e: i32 = e.parse().unwrap_or(0);
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let s = format!("{x:.*}", (2 - exp).max(0) as usize);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// The readable name of a check.
pub fn check_name(id: &str, held: &str) -> String {
    let control = |c: &str| match c {
        "noise" => "Noise-input control".to_string(),
        "zero" => "All-zero-input control".to_string(),
        "shuffled_input" => "Shuffled-input control (another item's input)".to_string(),
        "shuffled_train" => "Shuffled-pairs training control".to_string(),
        "lm_only" => "Language-model-only control".to_string(),
        "peripheral_only" => "Peripheral-channels-only control".to_string(),
        other => format!("Control: {other}"),
    };
    match id {
        "split_leakage" => format!("Split leakage (held-out unit: {held})"),
        "sentence_overlap" => "Target text shared across a fold".into(),
        "permutation_null" => "Pairing permutation null".into(),
        "retrieval_chance" => "Retrieval against chance".into(),
        "per_group" => "Per-group nulls".into(),
        "refit_null" => "Refit null (labels permuted, model refitted)".into(),
        "split_comparison" => "Given folds against folds grouped by the held-out unit".into(),
        "input_controls" => "Input controls".into(),
        "missing_predictions" => "Rows without a prediction".into(),
        "distinct_outputs" => "Distinct outputs".into(),
        "decoding" => "Decoding mode".into(),
        "same_output" => "Same text with and without the signal".into(),
        _ => id.strip_prefix("control_").map(control).unwrap_or_else(|| id.to_string()),
    }
}

/// One row of the check table: name, measured, compared with, p, outcome.
pub fn row(rec: &Value, c: &Value) -> [String; 5] {
    let id = c["id"].as_str().unwrap_or("?");
    let held = rec["held_out_unit"].as_str().unwrap_or("?");
    let dash = || "–".to_string();
    let real = f4(&rec["summary"]["real"]["value"]).unwrap_or_else(dash);
    let p = |v: &Value| v.as_f64().map(g3).unwrap_or_else(dash);
    let status = c["status"].as_str().unwrap_or("?");
    let outcome = if c["required"] == json!(false) && status != "pass" {
        format!("{status} (advisory)")
    } else {
        status.to_string()
    };
    let (measured, against, pv) = match id {
        "split_leakage" => {
            let u = &rec["split_leakage"]["per_unit"][held];
            match (u["test_rows_affected"].as_u64(), rec["split_leakage"]["n_test_rows"].as_u64()) {
                (Some(a), Some(n)) => (format!("{a} of {n} test rows share a {held}"), "0".to_string(), dash()),
                _ => (dash(), dash(), dash()),
            }
        }
        "permutation_null" if status != "skipped" => {
            let n = &rec["summary"]["null"];
            let q = if rec["higher_is_better"] == json!(false) { "q05" } else { "q95" };
            let mean = f4(&n["mean"]).unwrap_or_else(dash);
            let qv = f4(&n[q]).unwrap_or_else(dash);
            (real, format!("null mean {mean} ({q} {qv})"), p(&n["p"]))
        }
        "retrieval_chance" => {
            // the p the outcome rests on: the largest over the seeds, and over the units when a unit has several rows
            let ps = ["binomial_p_per_seed", "unit_p_per_seed"].map(|k| rec["summary"][k].as_object());
            let pmax = ps.into_iter().flatten().flat_map(|m| m.values().filter_map(Value::as_f64)).reduce(f64::max);
            (
                real,
                format!("chance {}", f4(&rec["chance"]["nominal"]).unwrap_or_else(dash)),
                pmax.map(g3).unwrap_or_else(dash),
            )
        }
        "per_group" => {
            let d = &c["detail"];
            match (d["n_sig"].as_u64(), d["n_groups"].as_u64()) {
                (Some(s), Some(g)) => (format!("{s} of {g} groups with p < {}", rec["alpha"]), dash(), dash()),
                _ => (dash(), dash(), dash()),
            }
        }
        "refit_null" => {
            let r = &rec["model"]["refit_null"];
            (real, format!("refit null mean {}", f4(&r["mean"]).unwrap_or_else(dash)), p(&r["p"]))
        }
        "split_comparison" => {
            let s = &rec["model"]["split_comparison"];
            (
                f4(&s["user_split"]).unwrap_or_else(dash),
                format!("grouped {}", f4(&s["grouped_split"]).unwrap_or_else(dash)),
                dash(),
            )
        }
        "same_output" => {
            let per = c["detail"]["per_control"].as_object();
            let m: Vec<String> = per
                .into_iter()
                .flatten()
                .map(|(k, d)| format!("{}: {} of {} items", control_input(k), d["same"], d["n"]))
                .collect();
            let max = c["detail"]["max_share"].as_f64().map(|x| format!("at most {}%", pct(x))).unwrap_or_else(dash);
            (if m.is_empty() { dash() } else { m.join("; ") }, max, dash())
        }
        "decoding" => {
            (rec["decoding"].as_str().unwrap_or("unknown").replace('_', " "), "autoregressive".to_string(), dash())
        }
        "distinct_outputs" => {
            let d = c["detail"]["distinct_per_seed"].as_object();
            let v: Vec<u64> = d.into_iter().flatten().filter_map(|(_, x)| x.as_u64()).collect();
            let n = rec["n"]["test_items"].as_u64();
            match (v.iter().min(), v.iter().max(), n) {
                (Some(a), Some(b), Some(n)) => {
                    let range = if a == b { a.to_string() } else { format!("{a} to {b}") };
                    let warn = rec["thresholds"]["distinct_warn"].as_f64().map(|x| format!("at least {}%", pct(x)));
                    (format!("{range} distinct of {n} items"), warn.unwrap_or_else(dash), dash())
                }
                _ => (dash(), dash(), dash()),
            }
        }
        _ => match id.strip_prefix("control_") {
            Some(name) => {
                let k = &rec["summary"]["controls"][name];
                (real, f4(&k["value"]).unwrap_or_else(dash), p(&k["swap_p"]))
            }
            None => (dash(), dash(), dash()),
        },
    };
    [check_name(id, held), measured, against, pv, outcome]
}

/// A share as a percentage without trailing zeros: 0.5 -> "50", 0.125 -> "12.5".
fn pct(x: f64) -> String {
    let s = format!("{:.1}", x * 100.0);
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

/// What a control feeds the decoder, as the check reasons name it.
fn control_input(name: &str) -> String {
    match name {
        "noise" => "noise input".into(),
        "zero" => "all-zero input".into(),
        "shuffled_input" => "another item's input".into(),
        other => other.replace('_', " "),
    }
}

/// The text metrics of a generation record (summary.text_metrics): one row per input, real first, then the input
/// controls in a fixed order, then any other control by name.
fn text_rows(rec: &Value) -> Vec<(String, Vec<String>)> {
    let Some(tm) = rec["summary"]["text_metrics"].as_object() else { return Vec::new() };
    let mut names: Vec<&String> = tm.keys().filter(|k| *k != "real").collect();
    let rank = |k: &str| ["noise", "zero", "shuffled_input"].iter().position(|x| *x == k).unwrap_or(3);
    names.sort_by(|a, b| (rank(a), a.as_str()).cmp(&(rank(b), b.as_str())));
    let row = |v: &Value| TEXT_METRICS.iter().map(|(k, _)| f4(&v[*k]).unwrap_or_else(|| "–".into())).collect();
    let mut out = Vec::new();
    if let Some(v) = tm.get("real") {
        out.push(("real input".to_string(), row(v)));
    }
    for k in names {
        out.push((control_input(k), row(&tm[k.as_str()])));
    }
    out
}

const TEXT_METRICS: [(&str, &str); 6] = [
    ("bleu1", "BLEU-1"),
    ("bleu2", "BLEU-2"),
    ("bleu3", "BLEU-3"),
    ("bleu4", "BLEU-4"),
    ("rouge1_f", "ROUGE-1 F"),
    ("wer", "WER"),
];

/// The text-metrics table, or "" for a record without text metrics.
fn text_table(rec: &Value, fmt: Format) -> String {
    let rows = text_rows(rec);
    if rows.is_empty() {
        return String::new();
    }
    let label = rec["method"].as_str().unwrap_or("?");
    // The aggregation as the record states it ("bleu1 over all predictions of a seed (pooled)"), for every metric.
    let metric = rec["metric"].as_str().unwrap_or("");
    let how = rec["aggregate"]["description"]
        .as_str()
        .map(|d| d.replace(metric, "each metric"))
        .unwrap_or_else(|| "each metric over all predictions of a seed".into());
    let caption = format!("Text metrics of {label} on the real input and on each control input; {how}.");
    let heads: Vec<&str> = TEXT_METRICS.iter().map(|(_, h)| *h).collect();
    match fmt {
        Format::Latex => {
            let mut s = String::from("\\begin{table}[t]\n\\centering\n");
            s += &format!("\\caption{{{}}}\n", tex(&caption));
            s += &format!("\\label{{tab:audit-text-{}}}\n", label.replace(|c: char| !c.is_ascii_alphanumeric(), "-"));
            s += &format!("\\begin{{tabular}}{{l{}}}\n\\toprule\n", "r".repeat(heads.len()));
            s += &format!("Input & {} \\\\\n\\midrule\n", heads.join(" & "));
            for (name, v) in &rows {
                s += &format!("{} & {} \\\\\n", tex(name), v.join(" & "));
            }
            s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n";
            s
        }
        Format::Markdown => {
            let mut s =
                format!("Table: {caption}\n\n| Input | {} |\n|---|{}\n", heads.join(" | "), "---|".repeat(heads.len()));
            for (name, v) in &rows {
                s += &format!("| {} | {} |\n", md_cell(name), v.join(" | "));
            }
            s
        }
    }
}

// ----------------------------------------------------------------------------- the three parts

fn tex(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => o += r"\textbackslash{}",
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => {
                o.push('\\');
                o.push(ch);
            }
            '~' => o += r"\textasciitilde{}",
            '^' => o += r"\textasciicircum{}",
            '<' => o += r"\textless{}",
            '>' => o += r"\textgreater{}",
            '–' => o += "--",
            '—' => o += "---",
            _ => o.push(ch),
        }
    }
    o
}

fn md_cell(s: &str) -> String {
    s.replace('|', r"\|")
}

/// What the table's caption and the paragraph say the bench is: "Synaptext 0.1.0 (commit abc1234)".
fn bench_name(rec: &Value) -> String {
    let mut s = "Synaptext".to_string();
    if let Some(v) = crate::legacy::field(rec, "synaptext_version").as_str() {
        s += &format!(" {v}");
    }
    if let Some(c) = commit(rec) {
        s += &format!(" (commit {c})");
    }
    s
}

pub fn table(rec: &Value, fmt: Format) -> String {
    let label = rec["method"].as_str().unwrap_or("?");
    let run = rec["run_id"].as_str().unwrap_or("?");
    let caption = format!("Leakage and shortcut audit of {label} with {}; record {run}.", bench_name(rec));
    let rows: Vec<[String; 5]> = rec["checks"].as_array().into_iter().flatten().map(|c| row(rec, c)).collect();
    let metric = rec["metric"].as_str().unwrap_or("?");
    match fmt {
        Format::Latex => {
            let mut s = String::from("\\begin{table}[t]\n\\centering\n");
            s += &format!("\\caption{{{}}}\n", tex(&caption));
            s += &format!("\\label{{tab:audit-{}}}\n", label.replace(|c: char| !c.is_ascii_alphanumeric(), "-"));
            s += "\\begin{tabular}{llllp{0.14\\linewidth}}\n\\toprule\n";
            s += &format!("Check & Measured ({}) & Compared with & $p$ & Outcome \\\\\n\\midrule\n", tex(metric));
            for r in &rows {
                s += &format!("{} \\\\\n", r.iter().map(|x| tex(x)).collect::<Vec<_>>().join(" & "));
            }
            s += "\\bottomrule\n\\end{tabular}\n\\end{table}\n";
            let text = text_table(rec, fmt);
            if !text.is_empty() {
                s += &format!("\n{text}");
            }
            s
        }
        Format::Markdown => {
            let mut s = format!("Table: {caption}\n\n");
            s += &format!("| Check | Measured ({metric}) | Compared with | p | Outcome |\n|---|---|---|---|---|\n");
            for r in &rows {
                s += &format!("| {} |\n", r.iter().map(|x| md_cell(x)).collect::<Vec<_>>().join(" | "));
            }
            let text = text_table(rec, fmt);
            if !text.is_empty() {
                s += &format!("\n{text}");
            }
            s
        }
    }
}

/// The Methods paragraph: the record's facts, then each check's reason as the record states it.
pub fn methods(rec: &Value, fmt: Format, cite: Option<&Citation>) -> String {
    let label = rec["method"].as_str().unwrap_or("?");
    let held = rec["held_out_unit"].as_str().unwrap_or("?");
    let model = rec["mode"] == json!("model");
    let n = &rec["n"];
    let mut parts = Vec::new();
    let citation = match (cite, fmt) {
        (Some(c), Format::Latex) => format!("~\\cite{{{}}}", c.key),
        (Some(c), Format::Markdown) => format!(" [@{}]", c.key),
        (None, _) => String::new(),
    };
    let refits = rec["thresholds"]["n_refit"].as_u64().filter(|r| model && *r > 0);
    parts.push(format!(
        "We audited {label} with {}{citation}{}.",
        bench_name(rec),
        match (model, refits) {
            (true, Some(_)) =>
                ", which ran its fit_predict function on every fold and under every control, and refitted \
                                it on permuted labels",
            (true, None) => ", which ran its fit_predict function on every fold and under every control",
            (false, _) => " on its test predictions",
        }
    ));
    let seeds = n["seeds"].as_u64().filter(|s| *s > 1).map(|s| format!(" in each of {s} seeds")).unwrap_or_default();
    parts.push(format!(
        "The {} predictions were scored by {} on {} test items{seeds}, with the {held} as the held-out unit{}.",
        rec["task"].as_str().unwrap_or("?"),
        rec["metric"].as_str().unwrap_or("?"),
        n["test_items"],
        n["folds"].as_u64().map(|f| format!(" and {f} folds")).unwrap_or_default(),
    ));
    if let Some(d) = rec["dataset"].as_str().filter(|d| !d.is_empty()) {
        parts.push(format!("Dataset: {}.", d.trim_end_matches('.')));
    }
    parts.push(format!(
        "Every test used {} = {}, {} permutations{} and seed {}.",
        if fmt == Format::Latex { "$\\alpha$" } else { "α" },
        rec["alpha"],
        rec["n_perm"],
        refits.map(|r| format!(", {r} refits")).unwrap_or_default(),
        rec["seed"]
    ));
    for c in rec["checks"].as_array().into_iter().flatten() {
        let id = c["id"].as_str().unwrap_or("?");
        let reason = c["reason"].as_str().unwrap_or("").lines().next().unwrap_or("").trim_end_matches('.');
        parts.push(format!("{}: {reason}.", check_name(id, held)));
    }
    let failed: Vec<String> = rec["checks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["status"] == json!("fail"))
        .map(|c| check_name(c["id"].as_str().unwrap_or("?"), held))
        .collect();
    let outcome = rec["verdict"].as_str().unwrap_or("?");
    parts.push(if failed.is_empty() {
        format!("Outcome: {outcome}.")
    } else {
        format!("Outcome: {outcome}; checks that did not pass: {}.", failed.join("; "))
    });
    parts.push(format!("Audit record: {}.", rec["run_id"].as_str().unwrap_or("?")));
    let text = parts.join(" ");
    match fmt {
        Format::Latex => {
            // Escape the record's text, but keep the \cite and $\alpha$ written above.
            let mut s = tex(&text);
            if let Some(c) = cite {
                s = s.replace(&tex(&format!("~\\cite{{{}}}", c.key)), &format!("~\\cite{{{}}}", c.key));
            }
            s.replace(&tex("$\\alpha$"), "$\\alpha$") + "\n"
        }
        Format::Markdown => text + "\n",
    }
}

/// The whole export: table, paragraph and BibTeX, as one text; and its parts for `--json`.
pub fn render(rec: &Value, fmt: Format, cite: Option<&Citation>) -> Result<Value> {
    if rec["kind"] != json!("audit") {
        bail!("not an audit record (kind {}): --export reads records that `synaptext audit` wrote", rec["kind"]);
    }
    let table = table(rec, fmt);
    let methods = methods(rec, fmt, cite);
    let bibtex = cite.map(|c| c.bibtex(rec));
    let run = rec["run_id"].as_str().unwrap_or("?");
    let mut text = match fmt {
        Format::Latex => format!("% synaptext audit --export latex: audit record {run}\n{table}\n{methods}"),
        Format::Markdown => format!("{table}\n{methods}"),
    };
    if let (Some(b), Some(c)) = (&bibtex, cite) {
        text += &match fmt {
            Format::Latex => format!(
                "\n% BibTeX for \\cite{{{}}} (from {}); add it to your .bib file:\n{}",
                c.key,
                c.source,
                b.lines().map(|l| format!("% {l}\n")).collect::<String>()
            ),
            Format::Markdown => format!("\n```bibtex\n{b}```\n"),
        };
    }
    Ok(json!({
        "format": fmt.as_str(), "table": table, "methods": methods, "bibtex": bibtex,
        "citation_source": cite.map(|c| c.source.clone()), "text": text,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
    }

    const CFF: &str = r#"cff-version: 1.2.0
message: >-
  If you use a measured number, cite the repository.
title: "A bench: with a colon"
type: software
authors:
  - family-names: Zhou
    given-names: Xinliang
  - name: "The Bench Team"
repository-code: "https://github.com/OpenUploading/Synaptext"
keywords:
  - EEG
version: 0.1.0
date-released: "2026-12-08"
"#;

    /// A retrieval row's p is the one the outcome rests on: over the units when a unit has several rows.
    #[test]
    fn retrieval_p_is_the_largest_of_the_binomial_and_the_units() {
        let c = json!({"id": "retrieval_chance", "status": "fail", "reason": "r", "required": true});
        let mut rec = json!({"chance": {"nominal": 0.25}, "summary": {"real": {"value": 0.5},
            "binomial_p_per_seed": {"0": 0.001, "1": 0.002}}});
        assert_eq!(row(&rec, &c)[3], g3(0.002));
        rec["summary"]["unit_p_per_seed"] = json!({"0": 0.17, "1": 0.09});
        assert_eq!(row(&rec, &c)[3], g3(0.17));
    }

    #[test]
    fn citation_from_cff_names_the_version_and_commit_of_the_record() {
        let c = from_cff(CFF).unwrap();
        let rec = json!({"synaptext_version": "0.2.0", "bench_commit": "abc1234"});
        // A record written before the rename names the version under the field's older id (src/legacy.rs).
        let mut old = rec.clone();
        old[crate::legacy::older("synaptext_version").unwrap()] = old["synaptext_version"].take();
        old.as_object_mut().unwrap().remove("synaptext_version");
        assert_eq!(c.bibtex(&old), c.bibtex(&rec));
        assert_eq!(
            c.bibtex(&rec),
            "@software{synaptext,\n  title   = {A bench: with a colon},\n  author  = {Zhou, Xinliang and {The Bench Team}},\n  \
             year    = {2026},\n  version = {0.2.0},\n  url     = {https://github.com/OpenUploading/Synaptext},\n  \
             note    = {commit abc1234}\n}\n"
        );
        // without a version in the record, the file's; without a commit, no note
        let b = c.bibtex(&json!({"bench_commit": "unknown"}));
        assert!(b.contains("version = {0.1.0}") && !b.contains("note"), "{b}");
    }

    #[test]
    fn without_citation_cff_the_readme_citing_block_is_cited_as_written() {
        let text = "# x\n\n## Citing\n\nPlease cite:\n\n```bibtex\n@misc{yang2026brain,\n  title = {T}\n}\n```\n\n## Licence\n";
        let c = from_readme(text).unwrap();
        assert_eq!((c.source.as_str(), c.key.as_str()), ("README.md", "yang2026brain"));
        assert_eq!(c.bibtex(&json!({})), "@misc{yang2026brain,\n  title = {T}\n}\n");
        assert!(from_readme("# x\n## Other\n").is_none());
        // the repository: CITATION.cff when it has one, else README.md's block
        let r = Citation::from_repo(&repo()).unwrap().expect("a citation");
        let expect = if repo().join("CITATION.cff").is_file() { "CITATION.cff" } else { "README.md" };
        assert_eq!(r.source, expect);
    }

    #[test]
    fn p_values_print_as_the_reasons_do() {
        for (x, s) in [
            (0.000999, "0.000999"),
            (0.0196, "0.0196"),
            (0.606, "0.606"),
            (0.05, "0.05"),
            (1.0, "1"),
            (0.00001234, "1.23e-05"),
            (0.0, "0"),
        ] {
            assert_eq!(g3(x), s, "{x}");
        }
    }

    #[test]
    fn latex_escapes_the_records_text_but_not_its_own_markup() {
        assert_eq!(
            tex("a_b & 50% <x> {y} $z ~^ \\"),
            r"a\_b \& 50\% \textless{}x\textgreater{} \{y\} \$z \textasciitilde{}\textasciicircum{} \textbackslash{}"
        );
        let rec = json!({"kind": "audit", "method": "m_1", "mode": "files", "task": "classification", "metric": "accuracy",
            "held_out_unit": "trial", "alpha": 0.05, "n_perm": 99, "seed": 0, "n": {"test_items": 10, "seeds": 1},
            "run_id": "r", "verdict": "pass", "checks": [], "summary": {"real": {"value": 0.5}}, "thresholds": {}});
        let c = from_readme("\n## Citing\n```bibtex\n@misc{k_1,\n}\n```\n").unwrap();
        let m = methods(&rec, Format::Latex, Some(&c));
        assert!(m.starts_with(r"We audited m\_1 with Synaptext~\cite{k_1} on its test predictions."), "{m}");
        assert!(m.contains(r"Every test used $\alpha$ = 0.05, 99 permutations and seed 0."), "{m}");
        assert!(render(&json!({"kind": "run"}), Format::Latex, None).is_err());
    }

    /// The records of the README's two examples and of the teacher-forcing example, as `synaptext audit --example` wrote them,
    /// give exactly the committed exports.
    #[test]
    fn the_examples_records_give_the_golden_exports() {
        let dir = repo().join("crates/bench-cli/tests/fixtures/audit_export");
        let cite = Citation::from_repo(&repo()).unwrap();
        for name in ["planted_leak", "honest", "generation_teacher_forcing"] {
            let rec: Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap()).unwrap();
            for (fmt, ext) in [(Format::Latex, "tex"), (Format::Markdown, "md")] {
                let got = render(&rec, fmt, cite.as_ref()).unwrap()["text"].as_str().unwrap().to_string();
                let golden = dir.join(format!("{name}.{ext}"));
                let want = std::fs::read_to_string(&golden).unwrap();
                assert!(
                    got == want,
                    "{} differs from this export; write it again with `synaptext audit --record {} --export {}`:\n{got}",
                    golden.display(),
                    dir.join(format!("{name}.json")).display(),
                    fmt.as_str()
                );
            }
        }
    }
}
