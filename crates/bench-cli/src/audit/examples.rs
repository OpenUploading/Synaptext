//! `synaptext audit --example NAME`: one of the synthetic examples in examples/audit/, end to end, compared with the result
//! it was built to give (docs/audit.md "Try it"). `make_synthetic.py` writes the data and the specs into
//! `<workspace>/examples/audit/` with the audit's Python, then the spec is audited as `synaptext audit SPEC` would.
//! The command exits 0 when the audit gives the known result and 1 when it does not, whether that result is pass or
//! flagged: an example shows the audit working, so a flagged example that is flagged is a success.

use serde_json::{json, Value};
use std::path::Path;

/// One shipped example and the result it was built to give (examples/audit/make_synthetic.py).
#[derive(Debug)]
pub struct Example {
    pub name: &'static str,
    pub mode: &'static str,
    /// `pass` or `flagged`.
    pub result: &'static str,
    /// Checks that must fail (tests/audit_cli.rs asserts the same).
    pub fails: &'static [&'static str],
    pub built: &'static str,
    /// What the example demonstrates: the check or mode it is there to show. The same words head its spec
    /// (`# Demonstrates: ...`) and its row in docs/audit.md (tests below).
    pub shows: &'static str,
}

/// The order and names of `EXAMPLES` in examples/audit/make_synthetic.py.
pub const EXAMPLES: [Example; 7] = [
    Example {
        name: "leaky_windows",
        mode: "model, built-in logreg",
        result: "flagged",
        fails: &["split_leakage"],
        built: "windows of one trial fall in both train and test; there is no class signal",
        shows: "the split-leakage check, on windows of one trial that fall in both train and test (evaluation rule 3)",
    },
    Example {
        name: "peripheral_shortcut",
        mode: "model, my_decoder.py",
        result: "flagged",
        fails: &["control_peripheral_only"],
        built: "the class sits only in two EOG-like channels",
        shows: "the peripheral-only control, on a user's own fit_predict file (evaluation rule 4)",
    },
    Example {
        name: "honest",
        mode: "model, built-in riemann_lr",
        result: "pass",
        fails: &[],
        built: "the class is a covariance difference on the neural channels",
        shows:
            "a decoder that passes every check in model mode: refit null and the noise, zero and peripheral controls",
    },
    Example {
        name: "planted_leak",
        mode: "files, with a split file",
        result: "flagged",
        fails: &["split_leakage", "control_noise"],
        built: "trials are shared between train and test, and a noise control scores like the real input",
        shows:
            "file mode with a split file: the split-leakage check, and a noise control beyond the null (rules 3 and 5)",
    },
    Example {
        name: "generation_collapsed",
        mode: "files",
        result: "flagged",
        fails: &["permutation_null"],
        built: "the decoder writes the same sentence for every input",
        shows:
            "text generation: the pairing null and the noise and zero controls flag a decoder that ignores its input",
    },
    Example {
        name: "generation_honest",
        mode: "files",
        result: "pass",
        fails: &[],
        built: "predictions follow the reference; folds are sentence-disjoint",
        shows: "text generation that passes: sentence-disjoint folds, distinct outputs, controls below the real score",
    },
    Example {
        name: "generation_teacher_forcing",
        mode: "files",
        result: "flagged",
        fails: &["decoding", "same_output", "control_noise"],
        built: "the output follows the reference it is given; the input changes 1 item in 10",
        shows: "text generation scored with teacher forcing: the decoding check, the same text with and without the signal, and controls that score like the real input",
    },
];

pub fn find(name: &str) -> anyhow::Result<&'static Example> {
    EXAMPLES.iter().find(|e| e.name == name).ok_or_else(|| {
        let names: Vec<&str> = EXAMPLES.iter().map(|e| e.name).collect();
        anyhow::anyhow!("no audit example {name:?}; the examples are: {}", names.join(", "))
    })
}

impl Example {
    /// "flagged (split_leakage)" or "pass".
    pub fn known(&self) -> String {
        if self.fails.is_empty() {
            self.result.to_string()
        } else {
            format!("{} ({})", self.result, self.fails.join(", "))
        }
    }

    /// Whether a finished audit's record gives this example's result: the same overall result, and every check in
    /// `fails` failed.
    pub fn matches(&self, record: &Value) -> bool {
        let failed = |id: &str| {
            record["checks"].as_array().into_iter().flatten().any(|c| c["id"] == id && c["status"] == "fail")
        };
        record["verdict"] == self.result && self.fails.iter().all(|id| failed(id))
    }

    pub fn json(&self) -> Value {
        json!({"name": self.name, "mode": self.mode, "expected": self.result, "expected_failures": self.fails,
               "built_so_that": self.built, "demonstrates": self.shows})
    }
}

/// The text list of `--example` without a name.
pub fn render_list() -> String {
    let w = EXAMPLES.iter().map(|e| e.name.len()).max().unwrap_or(0);
    let mut s = String::from("Synthetic audit examples (examples/audit/), each with its known result:\n");
    for e in &EXAMPLES {
        s += &format!(
            "  {:w$}  {}\n  {:w$}    demonstrates {}\n  {:w$}    {}; {}\n",
            e.name,
            e.known(),
            "",
            e.shows,
            "",
            e.mode,
            e.built
        );
    }
    s += "Run one: synaptext audit --example NAME (needs the core env: synaptext setup core)\n";
    s
}

/// The `--json` document of `--example` without a name.
pub fn list_json() -> Value {
    json!({"command": "audit", "ok": true, "verdict": null, "exit_code": 0,
           "examples": EXAMPLES.iter().map(Example::json).collect::<Vec<_>>()})
}

/// Where the example data and specs go.
pub fn dir(workspace: &Path) -> std::path::PathBuf {
    workspace.join("examples").join("audit")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
    }

    /// The table names exactly the examples make_synthetic.py writes, in its order, and each has its spec.
    #[test]
    fn the_table_matches_make_synthetic() {
        let src = std::fs::read_to_string(repo().join("examples/audit/make_synthetic.py")).unwrap();
        let start = src.find("EXAMPLES = (").unwrap();
        let tuple = &src[start..start + src[start..].find(')').unwrap()];
        let names: Vec<&str> = tuple.split('"').skip(1).step_by(2).collect();
        assert_eq!(names, EXAMPLES.iter().map(|e| e.name).collect::<Vec<_>>());
        for e in &EXAMPLES {
            assert!(repo().join("examples/audit").join(format!("{}.toml", e.name)).is_file(), "{}", e.name);
        }
    }

    /// Every example says what it demonstrates, in the same words, in its spec's header and in docs/audit.md's table.
    #[test]
    fn every_example_names_what_it_demonstrates() {
        let docs = std::fs::read_to_string(repo().join("docs/audit.md")).unwrap();
        for e in &EXAMPLES {
            assert!(!e.shows.is_empty() && !e.shows.contains('|'), "{}", e.name);
            let spec = std::fs::read_to_string(repo().join("examples/audit").join(format!("{}.toml", e.name))).unwrap();
            assert!(spec.starts_with(&format!("# Demonstrates: {}.\n", e.shows)), "{}: {spec}", e.name);
            let row = docs.lines().find(|l| l.starts_with(&format!("| `{}` |", e.name))).expect(e.name);
            assert!(row.contains(&format!("| {} |", e.shows)), "{}: {row}", e.name);
        }
        assert!(render_list().contains(&format!("demonstrates {}", EXAMPLES[0].shows)));
        assert_eq!(list_json()["examples"][2]["demonstrates"], EXAMPLES[2].shows);
    }

    #[test]
    fn a_flagged_example_matches_only_with_its_failing_checks() {
        let e = find("planted_leak").unwrap();
        let rec = |verdict: &str, noise: &str| {
            json!({"verdict": verdict, "checks": [
                {"id": "split_leakage", "status": "fail"}, {"id": "control_noise", "status": noise}]})
        };
        assert!(e.matches(&rec("flagged", "fail")));
        assert!(!e.matches(&rec("flagged", "pass")));
        assert!(!e.matches(&rec("pass", "fail")));
        assert!(find("honest").unwrap().matches(&json!({"verdict": "pass", "checks": []})));
        assert!(find("nope").unwrap_err().to_string().contains("leaky_windows"));
        let list = render_list();
        let line = list.lines().find(|l| l.trim_start().starts_with("leaky_windows ")).unwrap();
        assert!(line.trim_end().ends_with(" flagged (split_leakage)"), "{list}");
    }
}
