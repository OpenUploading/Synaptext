//! `device`: the hardware a run used, read from its record and never typed by hand (decided on
//! 2026-12-11). Run modules record it in different shapes, so the whole record is searched, except its `comparison`
//! and `summary`:
//! * the device kind: every `device` value (`cuda`, `cpu`, `mps`), and "device cuda" in a launcher line;
//! * the card model: "NVIDIA <model>" in any string (`gpu_launch` lines), or a `gpu_name` value;
//! * the cards granted: the indices in every `bench_granted` and `gpu_granted` list, a `gpu` object's `index` and
//!   `gpus` list, and `'index': N` in a launcher line;
//! * the software: every `torch` version (a `+cuXYZ` suffix gives the CUDA build), and any `cuda_version` or
//!   `driver` / `driver_version` value.
//!
//! A record with none of these says "device not recorded". Card indices are per node: two runs on index 0 of
//! different nodes used different cards.

use regex::Regex;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// What a record says about the hardware of its run. Every list is sorted and holds each value once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Device {
    /// `cuda`, `cpu`, `mps`.
    pub kinds: BTreeSet<String>,
    /// e.g. "NVIDIA A100-SXM4-80GB".
    pub cards: BTreeSet<String>,
    pub card_indices: BTreeSet<u64>,
    pub torch: BTreeSet<String>,
    /// CUDA versions: stated, or the build of a `+cuXYZ` torch.
    pub cuda: BTreeSet<String>,
    pub driver: BTreeSet<String>,
}

fn card_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"NVIDIA [A-Za-z0-9][A-Za-z0-9.\-]*(?: [A-Za-z0-9][A-Za-z0-9.\-]*)*").unwrap())
}

fn index_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"'index': (\d+)").unwrap())
}

fn device_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"\bdevice (cuda|cpu|mps)\b").unwrap())
}

/// "12.6" from a torch version such as "2.7.1+cu126"; None without a CUDA build suffix.
pub fn cuda_of_torch(torch: &str) -> Option<String> {
    let digits = torch.split_once("+cu")?.1;
    if digits.len() < 3 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (major, minor) = digits.split_at(digits.len() - 1);
    Some(format!("{major}.{minor}"))
}

fn text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

impl Device {
    /// Reads a whole record.
    pub fn of_record(record: &Value) -> Device {
        let mut d = Device::default();
        if let Value::Object(m) = record {
            for (k, v) in m {
                if k != "comparison" && k != "summary" {
                    d.visit(k, v, false);
                }
            }
        }
        d
    }

    /// `key` is the key `v` sits under; `in_gpu` is true under a key named `gpu`.
    fn visit(&mut self, key: &str, v: &Value, in_gpu: bool) {
        let kind = |s: &str| matches!(s, "cuda" | "cpu" | "mps");
        match (key, v) {
            ("device", Value::String(s)) if kind(s) => {
                self.kinds.insert(s.clone());
            }
            ("bench_granted" | "gpu_granted", Value::Array(a)) => {
                self.card_indices.extend(a.iter().filter_map(Value::as_u64));
            }
            ("gpus", Value::Array(a)) if in_gpu => {
                self.card_indices.extend(a.iter().filter_map(Value::as_u64));
            }
            ("index", Value::Number(n)) if in_gpu => {
                self.card_indices.extend(n.as_u64());
            }
            ("gpu_name", _) => {
                self.cards.extend(text(v));
            }
            ("torch", _) => {
                if let Some(t) = text(v) {
                    self.cuda.extend(cuda_of_torch(&t));
                    self.torch.insert(t);
                }
            }
            ("cuda_version" | "cuda", Value::String(_) | Value::Number(_)) => {
                self.cuda.extend(text(v));
            }
            ("driver" | "driver_version" | "nvidia_driver", _) => {
                self.driver.extend(text(v));
            }
            _ => {}
        }
        match v {
            Value::String(s) => {
                self.cards.extend(card_re().find_iter(s).map(|m| m.as_str().trim_end_matches(['.', '-']).to_string()));
                if s.contains("gpu_launch") {
                    self.card_indices.extend(index_re().captures_iter(s).filter_map(|c| c[1].parse::<u64>().ok()));
                    self.kinds.extend(device_re().captures_iter(s).map(|c| c[1].to_string()));
                }
            }
            Value::Array(a) => a.iter().for_each(|x| self.visit(key, x, in_gpu)),
            Value::Object(m) => {
                let under_gpu = in_gpu || key == "gpu";
                m.iter().for_each(|(k, x)| self.visit(k, x, under_gpu));
            }
            _ => {}
        }
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty() && self.cards.is_empty() && self.card_indices.is_empty() && self.torch.is_empty()
    }

    /// One line, e.g. "CUDA; NVIDIA A100-SXM4-80GB; 1 card granted (index 0); torch 2.7.1+cu126, CUDA 12.6"; "device
    /// not recorded" when the record says nothing about it.
    pub fn text(&self) -> String {
        if self.is_empty() {
            return "device not recorded".into();
        }
        let join = |s: &BTreeSet<String>| s.iter().cloned().collect::<Vec<_>>().join(", ");
        let mut parts = Vec::new();
        let cuda = self.kinds.contains("cuda") || !self.card_indices.is_empty() || !self.cards.is_empty();
        let others: Vec<&str> = self.kinds.iter().map(String::as_str).filter(|k| *k != "cuda").collect();
        match (cuda, others.as_slice()) {
            (true, []) => parts.push("CUDA".to_string()),
            (true, o) => parts.push(format!("CUDA, some steps on {}", o.join(", ").to_uppercase())),
            (false, []) => parts.push("device kind not recorded".to_string()),
            (false, o) => parts.push(o.join(", ").to_uppercase()),
        }
        if cuda {
            parts.push(if self.cards.is_empty() { "card model not recorded".into() } else { join(&self.cards) });
        }
        if !self.card_indices.is_empty() {
            let n = self.card_indices.len();
            let idx = self.card_indices.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
            let (card, index) = if n == 1 { ("card", "index") } else { ("cards", "indices") };
            parts.push(format!("{n} {card} granted ({index} {idx})"));
        }
        let mut sw = Vec::new();
        if !self.torch.is_empty() {
            sw.push(format!("torch {}", join(&self.torch)));
        }
        if !self.cuda.is_empty() {
            sw.push(format!("CUDA {}", join(&self.cuda)));
        }
        if !self.driver.is_empty() {
            sw.push(format!("driver {}", join(&self.driver)));
        }
        if !sw.is_empty() {
            parts.push(sw.join(", "));
        }
        parts.join("; ")
    }

    /// results/index.json's `device`: `{text, kinds, cards, card_indices, torch, cuda, driver}`.
    pub fn json(&self) -> Value {
        json!({
            "text": self.text(),
            "kinds": self.kinds,
            "cards": self.cards,
            "card_indices": self.card_indices,
            "torch": self.torch,
            "cuda": self.cuda,
            "driver": self.driver,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(v: Value) -> Device {
        Device::of_record(&v)
    }

    #[test]
    fn nothing_recorded_says_so() {
        // E1.1's record: python only, and a comparison/summary that are not searched.
        let d = dev(json!({"environment": {"python": "3.10.12"}, "comparison": [{"device": "cuda"}],
                           "summary": {"gpu": {"index": 3}}}));
        assert!(d.is_empty());
        assert_eq!(d.text(), "device not recorded");
        assert_eq!(d.json()["text"], "device not recorded");
        assert_eq!(d.json()["card_indices"], json!([]));
    }

    #[test]
    fn a_launcher_line_gives_the_card_model_and_index() {
        // Tang 2023 S2 (results/semantic_fmri/tang2023_decoder_s2/20261209T050232Z-tang2023-s2.json).
        let d = dev(json!({
            "environment": {"python": "3.10.12", "torch": "2.0.0"},
            "decode_run": {"gpu": [
                "[gpu_launch] {'index': 0, 'shared': False, 'memory_used_mib_at_launch': 0, 'memory_total_mib': 81920}",
                "[gpu_launch] device cuda: NVIDIA A100-SXM4-80GB (CUDA_VISIBLE_DEVICES=0), cap 16384 MiB = 0.2019 of the card, torch 2.0.0"
            ]}
        }));
        assert_eq!(d.text(), "CUDA; NVIDIA A100-SXM4-80GB; 1 card granted (index 0); torch 2.0.0");
    }

    #[test]
    fn granted_lists_gpu_index_and_torch_build() {
        // E1.6: a `gpu` object with `index`, torch with a CUDA build.
        let d = dev(json!({"gpu": {"index": 0, "shared": true, "memory_total_mib": 81920}, "device": "cuda",
                           "environment": {"torch": "2.7.1+cu126"}}));
        assert_eq!(d.text(), "CUDA; card model not recorded; 1 card granted (index 0); torch 2.7.1+cu126, CUDA 12.6");
        // E2.2: invocations on CUDA and on CPU, granted lists; an `index` outside a gpu object is not a card.
        let d = dev(json!({"device": "cpu", "gpu": null, "split": {"index": 7}, "invocations": [
            {"gpu_granted": [4], "device": "cuda"}, {"gpu_granted": [5], "device": "cuda"},
            {"gpu_granted": null, "device": "cpu"}]}));
        assert_eq!(d.text(), "CUDA, some steps on CPU; card model not recorded; 2 cards granted (indices 4, 5)");
        // E4.4: per-seed stages, the same card granted twice counts once; a driver when stated.
        let d = dev(json!({"gpu": {"2036": {"train": {"bench_granted": [0]}, "eval": {"bench_granted": [0]}},
                                   "2037": {"train": {"bench_granted": [1]}}},
                           "env": {"driver_version": "550.54.15", "gpu_name": "NVIDIA A100-SXM4-80GB"}}));
        assert_eq!(d.text(), "CUDA; NVIDIA A100-SXM4-80GB; 2 cards granted (indices 0, 1); driver 550.54.15");
        // E9.1: a card per unit, in a `gpus` list; a `gpus` outside a gpu object is not a list of cards.
        let d = dev(json!({"gpus": [9], "gpu": {"units": {"probe:main:33": {"job": "j1", "gpus": [3]},
                                                "probe:main:34": {"job": "j2", "gpus": [4]}}, "aggregate": null}}));
        assert_eq!(d.text(), "CUDA; card model not recorded; 2 cards granted (indices 3, 4)");
        // A CPU-only run.
        assert_eq!(dev(json!({"device": "cpu"})).text(), "CPU");
        assert_eq!(dev(json!({"torch": "2.0.0"})).text(), "device kind not recorded; torch 2.0.0");
    }

    #[test]
    fn per_seed_stage_files_and_an_aggregate_on_cpu() {
        // E4.13/E4.14 from issue Synaptext#27's follow-ups on: each seed's train and eval stage (the bench grant and
        // the card model), the torch of the method's env under `upstream_env`, and the aggregate step on CPU.
        let stage = |card: u64| {
            json!({"bench_granted": [card], "bench_job": "j1", "mem_cap_mib": "40960",
                   "gpu_name": "NVIDIA A100-SXM4-80GB"})
        };
        let d = dev(json!({
            "device": "cuda",
            "gpu": {"42": {"train": stage(0), "eval": stage(0)}, "43": {"train": stage(1), "eval": stage(1)},
                    "44": {"train": stage(2), "eval": stage(3)}},
            "upstream_env": {"env": "listening_meg_whisper", "torch": "2.3.0+cu121", "transformers": "4.39.3"},
            "wall_secs": 17000,
            "seed_invocations": {"42": {"train_secs": 2880, "train_attempts": 1, "eval_secs": 600}},
            "aggregate": {"device": "cpu", "utc": "2026-12-18T00:00:00Z", "secs": 40, "what": "scored the saved texts"},
        }));
        assert_eq!(
            d.text(),
            "CUDA, some steps on CPU; NVIDIA A100-SXM4-80GB; 4 cards granted (indices 0, 1, 2, 3); \
             torch 2.3.0+cu121, CUDA 12.1"
        );
    }

    #[test]
    fn cuda_builds_from_torch_versions() {
        assert_eq!(cuda_of_torch("2.7.1+cu126").as_deref(), Some("12.6"));
        assert_eq!(cuda_of_torch("1.12.1+cu113").as_deref(), Some("11.3"));
        assert_eq!(cuda_of_torch("1.9.0+cu111").as_deref(), Some("11.1"));
        for none in ["2.0.0", "2.3.1+cpu", "2.1+cu", "x+cu1a2"] {
            assert_eq!(cuda_of_torch(none), None, "{none}");
        }
    }
}
