//! GPU guard (docs/protocol.md §2), same rules as `synaptext/gpu.py`:
//!   1. the card must be in the profile's `gpu.approved` list (or `SYNAPTEXT_GPU_APPROVED`);
//!   2. an idle card (no compute process, less than `idle_mib` in use) passes;
//!   3. a card other processes are on passes only with `[gpu.share]` set, and only when it is not full: at least
//!      max(min_free_mib, the experiment's gpu_mem_mib + headroom_mib) free, and mean utilization over a short
//!      sample at most max_util_pct.
//!
//! nvidia-smi gives no number for some values (`[N/A]`: the utilization of a card in MIG mode). A card whose memory it
//! does not give is refused, and so is a card in use whose utilization it does not give; the other cards are judged as
//! usual.
//!
//! The last `GUARD_RESERVED:` line of the reservations file only explains a refusal: a card on it is refused
//! only if it is not approved, so with every card approved the line has no effect (as in `synaptext/gpu.py`). The
//! gate's PASS line still says when an approved card is on it. The guard never waits for a card and never
//! touches other users' processes.

use crate::config::ShareRules;
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq)]
pub struct GpuState {
    pub index: u32,
    pub memory_used_mib: u64,
    pub memory_total_mib: u64,
    pub n_procs: usize,
    /// Mean utilization over the launch sample; only measured for a busy card when sharing is enabled, and None when
    /// nvidia-smi gives none.
    pub util_pct: Option<f64>,
}

impl GpuState {
    pub fn busy(&self, idle_mib: u64) -> bool {
        self.n_procs > 0 || self.memory_used_mib >= idle_mib
    }
    pub fn free_mib(&self) -> u64 {
        self.memory_total_mib.saturating_sub(self.memory_used_mib)
    }
}

/// How a card passed the gate.
#[derive(Debug, Clone, PartialEq)]
pub enum Grant {
    Idle,
    /// Shared with other users' processes: free memory and mean utilization at launch, and what was required.
    Shared {
        free_mib: u64,
        need_mib: u64,
        util_pct: f64,
    },
}

/// Indices on the last `GUARD_RESERVED:` line (the convention other tenants' guards read).
pub fn guard_reserved(text: &str) -> BTreeSet<u32> {
    text.lines()
        .filter_map(|l| l.strip_prefix("GUARD_RESERVED:"))
        .next_back()
        .map(|rest| rest.split('#').next().unwrap_or("").split_whitespace().filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_default()
}

/// Free memory a shared card needs for a job expecting `gpu_mem_mib` at peak.
pub fn share_need_mib(rules: &ShareRules, gpu_mem_mib: u64) -> u64 {
    rules.min_free_mib.max(gpu_mem_mib.saturating_add(rules.headroom_mib))
}

/// Pure decision, separated for tests. Err carries the reason.
pub fn decide(
    state: &GpuState,
    reserved: &BTreeSet<u32>,
    approved: &[u32],
    idle_mib: u64,
    share: Option<&ShareRules>,
    gpu_mem_mib: u64,
) -> Result<Grant, String> {
    let i = state.index;
    if !approved.contains(&i) {
        let why = if reserved.contains(&i) {
            " (and the reservations file's GUARD_RESERVED line keeps it for other users)"
        } else {
            ""
        };
        return Err(format!(
            "GPU {i} is not approved{why}: it is not in the profile's gpu.approved list (SYNAPTEXT_GPU_APPROVED replaces \
             that list); not starting"
        ));
    }
    if !state.busy(idle_mib) {
        return Ok(Grant::Idle);
    }
    let what = format!("{} processes, {} MiB in use", state.n_procs, state.memory_used_mib);
    let Some(rules) = share else {
        return Err(format!("GPU {i} is busy ({what}); not starting, not waiting"));
    };
    let need = share_need_mib(rules, gpu_mem_mib);
    let free = state.free_mib();
    if free < need {
        return Err(format!(
            "GPU {i} is full for this job ({what}, {free} MiB free; sharing needs {need} MiB: max(min_free_mib {}, \
             gpu_mem_mib {gpu_mem_mib} + headroom_mib {})); not starting, not waiting",
            rules.min_free_mib, rules.headroom_mib
        ));
    }
    let Some(util) = state.util_pct else {
        return Err(format!(
            "GPU {i} is busy ({what}) and its utilization was not sampled, or nvidia-smi gives none; not starting"
        ));
    };
    if util > rules.max_util_pct as f64 {
        return Err(format!(
            "GPU {i} is full ({what}, mean utilization {util:.0}% over the sample, above max_util_pct {}); \
             not starting, not waiting",
            rules.max_util_pct
        ));
    }
    Ok(Grant::Shared { free_mib: free, need_mib: need, util_pct: util })
}

/// One card as nvidia-smi reports it; None for a value it gives no number for (`[N/A]`, `[Not Supported]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub bus: String,
    pub used_mib: Option<u64>,
    pub total_mib: Option<u64>,
    pub util_pct: Option<u32>,
}

/// `index, pci.bus_id, memory.used, memory.total, utilization.gpu` rows -> index -> reading.
pub fn parse_gpus(csv: &str) -> Result<BTreeMap<u32, Reading>> {
    let mut out = BTreeMap::new();
    for line in csv.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() != 5 {
            bail!("unexpected nvidia-smi gpu row {line:?}");
        }
        let index = f[0].parse().with_context(|| format!("unexpected nvidia-smi gpu row {line:?}"))?;
        let reading = Reading {
            bus: f[1].to_lowercase(),
            used_mib: f[2].parse().ok(),
            total_mib: f[3].parse().ok(),
            util_pct: f[4].parse().ok(),
        };
        out.insert(index, reading);
    }
    Ok(out)
}

/// The state of card `index` from one reading of all cards and the bus ids of the compute processes, without a
/// utilization sample. An error when the card does not exist or its memory is unknown.
fn state_of(index: u32, gpus: &BTreeMap<u32, Reading>, apps: &[String]) -> Result<GpuState> {
    let Some(g) = gpus.get(&index) else { bail!("GPU {index} does not exist") };
    let (Some(used), Some(total)) = (g.used_mib, g.total_mib) else {
        bail!("nvidia-smi gives no memory reading for GPU {index}; not starting")
    };
    Ok(GpuState {
        index,
        memory_used_mib: used,
        memory_total_mib: total,
        n_procs: apps.iter().filter(|b| **b == g.bus).count(),
        util_pct: None,
    })
}

/// The mean of the utilization readings; None when one of them is unknown.
fn mean_util(readings: &[Option<u32>]) -> Option<f64> {
    let known: Vec<u32> = readings.iter().copied().collect::<Option<_>>()?;
    (!known.is_empty()).then(|| known.iter().map(|&u| u as f64).sum::<f64>() / known.len() as f64)
}

/// `gpu_bus_id, pid` rows -> bus ids (one per compute process).
pub fn parse_apps(csv: &str) -> Vec<String> {
    csv.lines()
        .filter_map(|l| l.split(',').next())
        .map(|b| b.trim().to_lowercase())
        .filter(|b| !b.is_empty() && !b.starts_with("no running"))
        .collect()
}

fn smi(query: &str) -> Result<String> {
    let out = match Command::new("nvidia-smi").args([query, "--format=csv,noheader,nounits"]).output() {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("nvidia-smi not found: GPU work needs an NVIDIA driver; see `synaptext doctor`")
        }
        Err(e) => return Err(e).context("running nvidia-smi"),
    };
    if !out.status.success() {
        bail!("nvidia-smi {query} failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

const GPU_QUERY: &str = "--query-gpu=index,pci.bus_id,memory.used,memory.total,utilization.gpu";

/// The card's state. With `share` set and the card busy, utilization is sampled `util_samples` times,
/// `util_interval_ms` apart (the first reading included), and averaged.
pub fn query(index: u32, idle_mib: u64, share: Option<&ShareRules>) -> Result<GpuState> {
    let gpus = parse_gpus(&smi(GPU_QUERY)?)?;
    let apps = parse_apps(&smi("--query-compute-apps=gpu_bus_id,pid")?);
    let mut st = state_of(index, &gpus, &apps)?;
    if let (true, Some(rules)) = (st.busy(idle_mib), share) {
        let mut readings = vec![gpus[&index].util_pct];
        for _ in 1..rules.util_samples.max(1) {
            if readings.contains(&None) {
                break; // no mean without every reading
            }
            std::thread::sleep(std::time::Duration::from_millis(rules.util_interval_ms));
            let g = parse_gpus(&smi(GPU_QUERY)?)?;
            readings.push(g.get(&index).with_context(|| format!("GPU {index} disappeared"))?.util_pct);
            st.memory_used_mib = st.memory_used_mib.max(state_of(index, &g, &[])?.memory_used_mib);
        }
        st.util_pct = mean_util(&readings);
    }
    Ok(st)
}

pub fn reserved_from(path: Option<&Path>) -> BTreeSet<u32> {
    path.and_then(|p| std::fs::read_to_string(p).ok()).map(|t| guard_reserved(&t)).unwrap_or_default()
}

/// Append one UTC-stamped line to the shared reservations file (taking or releasing a card). Without a file (the
/// profile names none) there is nothing to note.
pub fn note(path: Option<&Path>, tag: &str, text: &str) -> Result<()> {
    let Some(path) = path else { return Ok(()) };
    let stamp = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ");
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .with_context(|| format!("opening {} for append", path.display()))?;
    writeln!(f, "- {stamp} {tag}: {text}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(index: u32, mem: u64, procs: usize) -> GpuState {
        GpuState { index, memory_used_mib: mem, memory_total_mib: 81920, n_procs: procs, util_pct: None }
    }

    fn rules() -> ShareRules {
        ShareRules { min_free_mib: 20480, headroom_mib: 10240, max_util_pct: 90, util_samples: 5, util_interval_ms: 1 }
    }

    #[test]
    fn last_guard_line_wins_and_comments_are_ignored() {
        let text =
            "GUARD_RESERVED: 0 1 2\nnotes\nGUARD_RESERVED: 3 5 # MEGXL keep 3/5\n- later prose GUARD_RESERVED: 7\n";
        assert_eq!(guard_reserved(text), BTreeSet::from([3, 5]));
        assert!(guard_reserved("nothing here").is_empty());
    }

    #[test]
    fn unapproved_card_is_refused_and_says_reserved() {
        let reserved = BTreeSet::from([4]);
        let e = decide(&st(4, 0, 0), &reserved, &[2], 1000, Some(&rules()), 0).unwrap_err();
        assert!(e.contains("not approved") && e.contains("GUARD_RESERVED"), "{e}");
        let e = decide(&st(6, 0, 0), &reserved, &[2], 1000, None, 0).unwrap_err();
        assert!(e.contains("not approved") && !e.contains("GUARD_RESERVED"), "{e}");
    }

    #[test]
    fn busy_card_is_refused_without_sharing() {
        assert!(decide(&st(4, 0, 1), &BTreeSet::new(), &[4], 1000, None, 0).unwrap_err().contains("busy"));
        assert!(decide(&st(4, 54539, 0), &BTreeSet::new(), &[4], 1000, None, 0).unwrap_err().contains("busy"));
        assert!(decide(&st(4, 1000, 0), &BTreeSet::new(), &[4], 1000, None, 0).is_err(), "threshold is exclusive");
    }

    #[test]
    fn approved_idle_card_is_allowed_even_if_reserved() {
        let all = BTreeSet::from([0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(decide(&st(4, 3, 0), &all, &[4], 1000, None, 0), Ok(Grant::Idle));
        assert_eq!(decide(&st(4, 3, 0), &all, &[4], 1000, Some(&rules()), 0), Ok(Grant::Idle));
    }

    #[test]
    fn shared_card_needs_free_memory_for_the_job_plus_headroom() {
        let mut s = st(0, 47131, 1);
        s.util_pct = Some(0.0);
        // 34789 MiB free: passes the 20480 floor and a 12 GiB job (12288 + 10240 = 22528).
        assert_eq!(
            decide(&s, &BTreeSet::new(), &[0], 1000, Some(&rules()), 12288),
            Ok(Grant::Shared { free_mib: 34789, need_mib: 22528, util_pct: 0.0 })
        );
        // A 30 GiB job needs 40960 MiB free.
        let e = decide(&s, &BTreeSet::new(), &[0], 1000, Some(&rules()), 30720).unwrap_err();
        assert!(e.contains("full for this job") && e.contains("40960"), "{e}");
        // About 11 GiB free fails the floor even for a tiny job.
        let mut small = st(3, 70773, 1);
        small.util_pct = Some(10.0);
        assert!(decide(&small, &BTreeSet::new(), &[3], 1000, Some(&rules()), 0).unwrap_err().contains("20480"));
    }

    #[test]
    fn shared_card_is_full_above_the_utilization_cap_or_unsampled() {
        let mut s = st(4, 45797, 1);
        s.util_pct = Some(100.0);
        assert!(decide(&s, &BTreeSet::new(), &[4], 1000, Some(&rules()), 0).unwrap_err().contains("utilization 100%"));
        s.util_pct = Some(90.0);
        assert!(decide(&s, &BTreeSet::new(), &[4], 1000, Some(&rules()), 0).is_ok(), "the cap is inclusive");
        s.util_pct = None;
        assert!(decide(&s, &BTreeSet::new(), &[4], 1000, Some(&rules()), 0).unwrap_err().contains("not sampled"));
    }

    #[test]
    fn parses_nvidia_smi_output() {
        let g = parse_gpus("0, 00000000:26:00.0, 47131, 81920, 0\n4, 00000000:A3:00.0, 54539, 81920, 100\n").unwrap();
        let four = Reading {
            bus: "00000000:a3:00.0".into(),
            used_mib: Some(54539),
            total_mib: Some(81920),
            util_pct: Some(100),
        };
        assert_eq!(g[&4], four);
        assert!(parse_gpus("0, 00000000:26:00.0, 47131\n").is_err(), "old three-column rows are refused");
        let apps = parse_apps("00000000:A3:00.0, 1541652\n00000000:26:00.0, 642897\n");
        assert_eq!(state_of(4, &g, &apps).unwrap(), st(4, 54539, 1));
        assert!(parse_apps("").is_empty());
    }

    /// Card 1 is in MIG mode (no utilization), card 2 gives no memory: each is judged by itself, and card 0 as usual.
    #[test]
    fn a_card_without_a_reading_does_not_refuse_the_others() {
        let g = parse_gpus(
            "0, 00000000:26:00.0, 3, 81920, 0\n1, 00000000:2B:00.0, 3, 81920, [N/A]\n\
             2, 00000000:A3:00.0, [N/A], [Not Supported], 0\n",
        )
        .unwrap();
        let grant = |s: &GpuState| decide(s, &BTreeSet::new(), &[0, 1, 2], 1000, Some(&rules()), 0);
        assert_eq!(grant(&state_of(0, &g, &[]).unwrap()), Ok(Grant::Idle));
        // No process and known free memory: no utilization is needed.
        assert_eq!(grant(&state_of(1, &g, &[]).unwrap()), Ok(Grant::Idle));
        // In use: refused, since its utilization is unknown.
        let mut used = state_of(1, &g, &["00000000:2b:00.0".to_string()]).unwrap();
        used.util_pct = mean_util(&[g[&1].util_pct]);
        assert!(grant(&used).unwrap_err().contains("nvidia-smi gives none"));
        let e = state_of(2, &g, &[]).unwrap_err().to_string();
        assert!(e.contains("GPU 2") && e.contains("no memory reading"), "{e}");
        assert!(state_of(3, &g, &[]).unwrap_err().to_string().contains("does not exist"));
        assert!(parse_gpus("[N/A], 00000000:26:00.0, 3, 81920, 0\n").is_err(), "a row without an index is refused");
        assert_eq!((mean_util(&[Some(10), Some(20)]), mean_util(&[Some(10), None])), (Some(15.0), None));
    }

    #[test]
    fn note_appends_one_stamped_line() {
        let t = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(t.path(), "existing\n").unwrap();
        note(Some(t.path()), "Bench (test)", "took GPU 4").unwrap();
        let s = std::fs::read_to_string(t.path()).unwrap();
        let last = s.lines().last().unwrap();
        assert!(s.starts_with("existing\n") && last.starts_with("- 20") && last.ends_with("Bench (test): took GPU 4"));
    }

    #[test]
    fn without_a_reservations_file_nothing_is_noted_or_reserved() {
        note(None, "Bench (test)", "took GPU 4").unwrap();
        assert!(reserved_from(None).is_empty());
        let t = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(t.path(), "GUARD_RESERVED: 3\n").unwrap();
        assert!(!reserved_from(Some(t.path())).is_empty(), "a named file is still read");
    }
}
