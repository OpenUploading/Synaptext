//! `pipeline/published/targets.csv`: the published numbers each run is compared against (docs/protocol.md §4).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Columns every targets.csv must have. Extra columns are allowed and ignored, except the optional
/// `tolerance_points` and `computed_from` (see `Target`).
pub const COLUMNS: [&str; 12] = [
    "target_id",
    "family",
    "method",
    "dataset",
    "condition",
    "metric_key",
    "split_unit",
    "n",
    "value",
    "kind",
    "source",
    "notes",
];

/// One published target. `value` uses the same unit as the record's `measured` (e.g. a fraction for
/// accuracy); gaps are reported in percentage points.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Target {
    pub target_id: String,
    pub family: String,
    pub method: String,
    pub dataset: String,
    pub condition: String,
    pub metric_key: String,
    pub split_unit: String,
    /// Free text, e.g. "10 participants".
    pub n: String,
    pub value: f64,
    pub kind: String,
    pub source: String,
    #[serde(default)]
    pub notes: String,
    /// Optional per-target tolerance in percentage points. When set, it replaces the owning experiment's
    /// `tolerance_points` for this target only (some papers set a stricter criterion for one metric, e.g.
    /// BERTScore within 1 point while the other metrics get 2). Empty cell or no column: the experiment's
    /// value applies. Must be finite and positive; `synaptext check` also requires the experiment to have a
    /// tolerance and the target to be in points (not a count).
    #[serde(default)]
    pub tolerance_points: Option<f64>,
    /// Set when `value` is not printed in the source but computed by the bench from values that are: the printed
    /// values and the arithmetic, e.g. "51.22 − 17.41". Every page that shows `value` then says "computed by the bench"
    /// and shows this. Empty cell or no column: `value` is printed in the source.
    #[serde(default)]
    pub computed_from: String,
    /// `value` exactly as written in the file (keeps the source's precision, e.g. "0.2520").
    #[serde(skip)]
    pub value_text: String,
    /// 1-based line in the file, for messages.
    #[serde(skip)]
    pub line: u64,
}

impl Target {
    /// `value` as a page shows it: as written, or "0.3381 (computed by the bench: 51.22 − 17.41)".
    pub fn published_text(&self) -> String {
        if self.computed_from.is_empty() {
            self.value_text.clone()
        } else {
            format!("{} (computed by the bench: {})", self.value_text, self.computed_from)
        }
    }

    /// A count target (e.g. `session_C1.n_sig`, the number of participants above chance): the last dotted
    /// component of `metric_key` starts with `n_`. Counts are compared in absolute counts, not points.
    pub fn is_count(&self) -> bool {
        self.metric_key.rsplit('.').next().is_some_and(|m| m.starts_with("n_"))
    }

    /// The number of participants the target covers, from `n` ("10 participants"); None when `n` says
    /// something else.
    pub fn participants(&self) -> Option<usize> {
        let mut words = self.n.split_whitespace();
        let k = words.next()?.parse().ok()?;
        words.next().filter(|w| w.starts_with("participant")).map(|_| k)
    }
}

/// The published values, relative to the checkout.
pub const REL: &str = "pipeline/published/targets.csv";

pub fn path(repo: &Path) -> PathBuf {
    repo.join(REL)
}

pub fn load(path: &Path) -> Result<Vec<Target>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    parse(f).with_context(|| format!("parsing {}", path.display()))
}

/// Parses and checks the whole file: required columns, a finite value, a finite positive tolerance_points
/// when one is given, non-empty keys and unique target ids.
pub fn parse<R: std::io::Read>(r: R) -> Result<Vec<Target>> {
    let mut rdr = csv::ReaderBuilder::new().trim(csv::Trim::All).from_reader(r);
    let headers = rdr.headers().context("reading the header row")?.clone();
    let missing: Vec<_> = COLUMNS.iter().filter(|c| !headers.iter().any(|h| h == **c)).copied().collect();
    if !missing.is_empty() {
        bail!("missing column(s) {} (need {})", missing.join(", "), COLUMNS.join(","));
    }
    let value_col = headers.iter().position(|h| h == "value").unwrap();
    let mut out: Vec<Target> = Vec::new();
    let mut seen: BTreeMap<String, u64> = BTreeMap::new();
    for rec in rdr.records() {
        let rec = rec?;
        let line = rec.position().map(|p| p.line()).unwrap_or(0);
        let mut t: Target = rec.deserialize(Some(&headers)).with_context(|| format!("line {line}"))?;
        t.value_text = rec.get(value_col).unwrap_or("").to_string();
        t.line = line;
        for (k, v) in [("target_id", &t.target_id), ("family", &t.family), ("method", &t.method)] {
            if v.is_empty() {
                bail!("line {line}: {k} is empty");
            }
        }
        if !t.value.is_finite() {
            bail!("line {line}: value {:?} is not a finite number", t.value_text);
        }
        if let Some(tol) = t.tolerance_points {
            if !(tol.is_finite() && tol > 0.0) {
                bail!("line {line}: tolerance_points must be a finite positive number, not {tol}");
            }
        }
        if let Some(first) = seen.insert(t.target_id.clone(), line) {
            bail!("line {line}: duplicate target_id {:?} (first on line {first})", t.target_id);
        }
        out.push(t);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n";

    #[test]
    fn parses_rows_with_quotes_empty_notes_and_extra_columns() {
        let text = format!(
            "{HEADER}a,fam,m1,ds,inner,trial_cv,trial,10 participants,0.2520,own_prior,\"x.json, table 2\",\n\
             b,fam,m1,ds,pron,loso,participant,10 participants,0.7,paper,same file,\"p < 0.05; 1000 perms\"\n"
        );
        let t = parse(text.as_bytes()).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].target_id, "a");
        assert_eq!(t[0].value, 0.252);
        assert_eq!(t[0].value_text, "0.2520");
        assert_eq!(t[0].source, "x.json, table 2");
        assert_eq!(t[0].notes, "");
        assert_eq!(t[0].line, 2);
        assert_eq!(t[1].notes, "p < 0.05; 1000 perms");
        assert_eq!(t[1].n, "10 participants");

        let extra = "extra,target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
                     z,a,fam,m,ds,c,k,trial,5,0.5,paper,src,\n";
        assert_eq!(parse(extra.as_bytes()).unwrap()[0].value, 0.5);
    }

    #[test]
    fn rejects_missing_columns_bad_values_and_duplicates() {
        let e = parse("target_id,family,method\na,b,c\n".as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("missing column(s) dataset"), "{e:#}");

        let e = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,abc,paper,src,\n").as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("line 2"), "{e:#}");

        let e = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,NaN,paper,src,\n").as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("not a finite number"), "{e:#}");

        let e = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,0.1,p,s,\na,f,m,ds,c,k,trial,5,0.2,p,s,\n").as_bytes())
            .unwrap_err();
        assert!(format!("{e:#}").contains("duplicate target_id \"a\" (first on line 2)"), "{e:#}");

        let e = parse(format!("{HEADER},f,m,ds,c,k,trial,5,0.1,p,s,\n").as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("target_id is empty"), "{e:#}");

        let e = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,0.1,p\n").as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("found record with 10 fields"), "{e:#}");
    }

    #[test]
    fn computed_from_is_optional_and_shown_with_the_value() {
        let h =
            "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes,computed_from\n";
        let t = parse(
            format!("{h}a,f,m,ds,c,k,trial,5,0.3381,p,s,,51.22 − 17.41\nb,f,m,ds,c,k,trial,5,0.10,p,s,,\n").as_bytes(),
        )
        .unwrap();
        assert_eq!(t[0].published_text(), "0.3381 (computed by the bench: 51.22 − 17.41)");
        assert_eq!(t[1].published_text(), "0.10");
        let t = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,0.1,p,s,\n").as_bytes()).unwrap();
        assert_eq!((t[0].computed_from.as_str(), t[0].published_text()), ("", "0.1".to_string()));
    }

    #[test]
    fn tolerance_points_is_optional_per_row_and_per_file() {
        let h = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,tolerance_points,kind,source,notes\n";
        let t = parse(format!("{h}a,f,m,ds,c,k,trial,5,0.1,,p,s,\nb,f,m,ds,c,k,trial,5,0.1,1.0,p,s,\n").as_bytes())
            .unwrap();
        assert_eq!((t[0].tolerance_points, t[1].tolerance_points), (None, Some(1.0)));
        // A file without the column: every target uses its experiment's tolerance.
        let t = parse(format!("{HEADER}a,f,m,ds,c,k,trial,5,0.1,p,s,\n").as_bytes()).unwrap();
        assert_eq!(t[0].tolerance_points, None);

        for bad in ["0", "-1", "NaN", "inf"] {
            let e = parse(format!("{h}a,f,m,ds,c,k,trial,5,0.1,{bad},p,s,\n").as_bytes()).unwrap_err();
            assert!(
                format!("{e:#}").contains("line 2: tolerance_points must be a finite positive number"),
                "{bad}: {e:#}"
            );
        }
        let e = parse(format!("{h}a,f,m,ds,c,k,trial,5,0.1,one,p,s,\n").as_bytes()).unwrap_err();
        assert!(format!("{e:#}").contains("line 2"), "{e:#}");
    }

    #[test]
    fn empty_file_after_header_has_no_targets() {
        assert!(parse(HEADER.as_bytes()).unwrap().is_empty());
    }
}
