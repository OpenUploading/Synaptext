//! Resource gates checked by `synaptext run` before anything starts: module, Python env, CPU share, disk floor,
//! dataset manifests and GPUs. Every gate is printed PASS/FAIL (or WARN) with its numbers.

use super::registry::Usage;
use super::Sizing;
use crate::config::{Config, Experiment};
use crate::fetch::manifest;
use crate::gpu;
use crate::paths::Paths;
use crate::sys;
use std::collections::BTreeSet;

use crate::config::GIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    Warn,
}

#[derive(Debug, Clone)]
pub struct Gate {
    pub name: &'static str,
    pub verdict: Verdict,
    pub detail: String,
}

impl Gate {
    fn new(name: &'static str, verdict: Verdict, detail: impl Into<String>) -> Self {
        Self { name, verdict, detail: detail.into() }
    }
    fn from(name: &'static str, r: Result<String, String>) -> Self {
        match r {
            Ok(d) => Self::new(name, Verdict::Pass, d),
            Err(d) => Self::new(name, Verdict::Fail, d),
        }
    }
}

pub fn failures(gates: &[Gate]) -> usize {
    gates.iter().filter(|g| g.verdict == Verdict::Fail).count()
}

pub fn print(gates: &[Gate]) {
    for l in lines(gates) {
        println!("{l}");
    }
}

/// One line per gate: "  PASS  gpu     GPU 3 approved and idle (...)", each ending in a newline.
pub fn render(gates: &[Gate]) -> String {
    lines(gates).into_iter().map(|l| l + "\n").collect()
}

/// One line per gate, as `print` shows them.
pub fn lines(gates: &[Gate]) -> Vec<String> {
    gates
        .iter()
        .map(|g| {
            let v = match g.verdict {
                Verdict::Pass => "PASS",
                Verdict::Fail => "FAIL",
                Verdict::Warn => "WARN",
            };
            format!("  {v}  {:<7} {}", g.name, g.detail)
        })
        .collect()
}

/// Bench jobs together may use at most `budget` cores; exactly the budget is allowed.
pub fn cpu_gate(used: u32, need: u32, budget: u32) -> Result<String, String> {
    let total = used.saturating_add(need);
    let msg = format!("{used} in use by bench jobs + {need} for this job = {total} of {budget} cores");
    if total <= budget {
        Ok(msg)
    } else {
        Err(format!("{msg}: over the budget (cpu.budget_cores); wait for a job to finish or stop one"))
    }
}

/// The `--gpu` flags must name exactly the number of distinct cards the experiment needs.
pub fn check_gpu_args(requested: &[u32], needed: u32) -> Result<(), String> {
    if needed == 0 && !requested.is_empty() {
        return Err("this experiment is CPU-only (gpus = 0); drop --gpu".into());
    }
    let distinct: BTreeSet<_> = requested.iter().collect();
    if distinct.len() != requested.len() {
        return Err(format!("--gpu names a GPU twice: {requested:?}"));
    }
    if requested.len() != needed as usize {
        return Err(format!(
            "this experiment needs {needed} GPU(s); got {} --gpu flag(s); pick approved GPUs that are idle or not full \
             (`synaptext doctor` lists them)",
            requested.len()
        ));
    }
    Ok(())
}

/// Evaluates every gate. `usage` is what live bench jobs hold (Err if the registry cannot be read). Only the
/// GPU gate has side effects outside the process: it runs nvidia-smi (read-only).
pub fn evaluate(
    paths: &Paths,
    cfg: &Config,
    exp: &Experiment,
    sizing: &Sizing,
    gpus: &[u32],
    usage: &Result<Usage, String>,
) -> Vec<Gate> {
    let b = &cfg.bench;
    let mut out = Vec::new();

    let mf = exp.module_file(paths);
    out.push(if mf.is_file() {
        Gate::new("module", Verdict::Pass, mf.display().to_string())
    } else {
        Gate::new("module", Verdict::Fail, format!("{} not found in this checkout", mf.display()))
    });

    out.push(Gate::from(
        "python",
        match paths.python(&exp.env) {
            Ok(py) if py.exists() => Ok(py.display().to_string()),
            Ok(py) => Err(format!("{} not found (env {:?} not built)", py.display(), exp.env)),
            Err(e) => Err(format!("{e:#}")),
        },
    ));

    out.push(Gate::from(
        "cpu",
        match usage {
            Ok(u) => {
                let size = format!(
                    "({} procs x {} cores; thread cap {} per pool)",
                    sizing.procs, sizing.cores_per_proc, sizing.threads
                );
                cpu_gate(u.cores, sizing.cores, b.cpu.budget_cores)
                    .map(|m| format!("{m} {size}"))
                    .map_err(|m| format!("{m} {size}"))
            }
            Err(e) => Err(format!("cannot read the job registry: {e}")),
        },
    ));

    out.push(Gate::from(
        "disk",
        match paths.data().and_then(|d| sys::free_bytes(&d).map(|f| (d, f))) {
            Ok((d, free)) => {
                let msg = format!(
                    "{:.1} GiB free on {}, floor {} GiB",
                    free as f64 / GIB as f64,
                    d.display(),
                    b.disk.min_free_gb
                );
                if free >= b.disk.min_free_bytes() {
                    Ok(msg)
                } else {
                    Err(format!("{msg}: below the floor (disk.min_free_gb)"))
                }
            }
            Err(e) => Err(format!("{e:#}")),
        },
    ));

    out.push(data_gate(paths, exp));
    out.extend(gpu_gates(cfg, gpus, exp.gpus, exp.gpu_mem_mib.unwrap_or(0), usage));

    // Measuring a done experiment again is what `synaptext measure` is for, so this is information, not a warning: an
    // outsider saw "WARN" on every run (a fresh-machine run).
    if exp.status == "done" {
        out.push(Gate::new(
            "status",
            Verdict::Pass,
            "experiment is done; this run measures it again and writes a record of its own",
        ));
    }
    out
}

/// The GPU gates of a job that needs `needed` cards and expects `need_mib` at peak on each, given the cards named
/// with `--gpu`: the flags name exactly that many distinct cards, and each card is approved, not granted to a live
/// bench job, and idle or not full (gpu.share). `synaptext run` and `synaptext audit` (model mode) use the same gates.
pub fn gpu_gates(cfg: &Config, gpus: &[u32], needed: u32, need_mib: u64, usage: &Result<Usage, String>) -> Vec<Gate> {
    let b = &cfg.bench;
    let mut out = Vec::new();
    match check_gpu_args(gpus, needed) {
        Err(e) => out.push(Gate::new("gpu", Verdict::Fail, e)),
        Ok(()) if gpus.is_empty() => {
            out.push(Gate::new("gpu", Verdict::Pass, "CPU-only job; CUDA_VISIBLE_DEVICES will be empty"))
        }
        Ok(()) => {
            let reserved = gpu::reserved_from(b.gpu.reservations.as_deref());
            let approved = cfg.approved_gpus();
            for &i in gpus {
                let share = b.gpu.share.as_ref();
                let r = match (usage, gpu::query(i, b.gpu.idle_mib, share)) {
                    (Ok(u), _) if u.gpus.contains(&i) => {
                        Err(format!("GPU {i} is already granted to a running bench job"))
                    }
                    (Err(e), _) => Err(format!("GPU {i}: cannot read the job registry: {e}")),
                    (_, Err(e)) => Err(format!("GPU {i}: {e:#}")),
                    (_, Ok(st)) => {
                        gpu::decide(&st, &reserved, &approved, b.gpu.idle_mib, share, need_mib).map(|grant| {
                            let on_line = if reserved.contains(&i) {
                                "; the reservations file's GUARD_RESERVED line keeps it for other users, but an \
                                 approved GPU is used all the same"
                            } else {
                                ""
                            };
                            match grant {
                                gpu::Grant::Idle => format!(
                                    "GPU {i} approved and idle ({} MiB in use, {} compute processes){on_line}",
                                    st.memory_used_mib, st.n_procs
                                ),
                                gpu::Grant::Shared { free_mib, need_mib, util_pct } => format!(
                                    "GPU {i} approved and shared with {} foreign compute processes: {free_mib} MiB free \
                                     (needs {need_mib}), mean utilization {util_pct:.0}% (the profile's [gpu.share] \
                                     rules let a GPU that is not full be shared){on_line}",
                                    st.n_procs
                                ),
                            }
                        })
                    }
                };
                out.push(Gate::from("gpu", r));
            }
        }
    }
    out
}

/// Every dataset's manifest must be complete. Files verified by size only (no checksum listed) are a warning:
/// their content was never checked.
fn data_gate(paths: &Paths, exp: &Experiment) -> Gate {
    if exp.datasets.is_empty() {
        return Gate::new("data", Verdict::Pass, "no datasets");
    }
    let (mut ok, mut bad, mut weak) = (Vec::new(), Vec::new(), Vec::new());
    for d in &exp.datasets {
        match manifest::status(paths, d) {
            Ok(st) if st.complete() => {
                ok.push(format!("{d} ({} files)", st.total));
                if st.size_only > 0 {
                    weak.push(format!(
                        "{d}: {} of {} files verified by size only, not by checksum",
                        st.size_only, st.total
                    ));
                }
            }
            Ok(st) if !st.exists => bad.push(format!("{d}: no manifest (run `synaptext fetch {d}`)")),
            Ok(st) => bad.push(format!("{d}: {} of {} files verified (run `synaptext fetch {d}`)", st.ok, st.total)),
            Err(e) => bad.push(format!("{d}: {e:#}")),
        }
    }
    if !bad.is_empty() {
        Gate::new("data", Verdict::Fail, bad.join("; "))
    } else if !weak.is_empty() {
        Gate::new("data", Verdict::Warn, format!("manifests complete: {}; {}", ok.join(", "), weak.join("; ")))
    } else {
        Gate::new("data", Verdict::Pass, format!("manifests complete: {}", ok.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::tests::TestEnv;

    #[test]
    fn cpu_gate_allows_exactly_the_budget() {
        assert!(cpu_gate(28, 4, 32).is_ok());
        assert!(cpu_gate(0, 32, 32).is_ok());
        assert!(cpu_gate(29, 4, 32).unwrap_err().contains("33 of 32"));
        assert!(cpu_gate(4, 4, 4).is_err(), "budget 4 with a 4-core job running refuses another 4");
        assert!(cpu_gate(0, 33, 32).is_err());
        assert!(cpu_gate(u32::MAX, 1, 32).is_err(), "no overflow");
    }

    #[test]
    fn gpu_flags_must_match_the_experiment() {
        assert!(check_gpu_args(&[], 0).is_ok());
        assert!(check_gpu_args(&[4], 1).is_ok());
        assert!(check_gpu_args(&[4, 5], 2).is_ok());
        assert!(check_gpu_args(&[4], 0).unwrap_err().contains("CPU-only"));
        assert!(check_gpu_args(&[], 1).unwrap_err().contains("needs 1 GPU"));
        assert!(check_gpu_args(&[4], 2).unwrap_err().contains("got 1"));
        assert!(check_gpu_args(&[4, 4], 2).unwrap_err().contains("twice"));
    }

    #[test]
    fn evaluate_reports_every_gate() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-cpu").unwrap();
        let free = Ok(Usage::default());
        let sz = crate::jobs::size_launch(&t.cfg, exp, &[], None).unwrap();
        let g = evaluate(&t.paths, &t.cfg, exp, &sz, &[], &free);
        let names: Vec<_> = g.iter().map(|g| g.name).collect();
        assert_eq!(names, ["module", "python", "cpu", "disk", "data", "gpu"]);
        assert_eq!(failures(&g), 0, "{g:?}");

        // --gpu on a CPU-only experiment fails without calling nvidia-smi.
        let g = evaluate(&t.paths, &t.cfg, exp, &sz, &[4], &free);
        let gpu: Vec<_> = g.iter().filter(|g| g.name == "gpu").collect();
        assert_eq!(gpu.len(), 1);
        assert!(gpu[0].verdict == Verdict::Fail && gpu[0].detail.contains("CPU-only"));

        // The budget is 8: 4 cores in use + 4 fits exactly, 5 + 4 does not.
        let used = |c| Ok(Usage { cores: c, gpus: BTreeSet::new() });
        let cpu = |u| evaluate(&t.paths, &t.cfg, exp, &sz, &[], &u).into_iter().find(|g| g.name == "cpu").unwrap();
        assert_eq!(cpu(used(4)).verdict, Verdict::Pass);
        assert_eq!(cpu(used(5)).verdict, Verdict::Fail);
        assert_eq!(cpu(Err("broken".into())).verdict, Verdict::Fail);

        // A done experiment says so and passes (it is measured again); a missing manifest fails the data gate.
        let done = t.cfg.experiment("T-done").unwrap();
        let dsz = crate::jobs::size_launch(&t.cfg, done, &[], None).unwrap();
        let g = evaluate(&t.paths, &t.cfg, done, &dsz, &[], &free);
        let status = g.iter().find(|g| g.name == "status").unwrap();
        assert!(status.verdict == Verdict::Pass && status.detail.contains("measures it again"), "{status:?}");
        let data = g.iter().find(|g| g.name == "data").unwrap();
        assert!(data.verdict == Verdict::Fail && data.detail.contains("no manifest"), "{data:?}");
    }

    #[test]
    fn data_gate_warns_about_files_verified_by_size_only() {
        use crate::fetch::manifest::{self, Algo, Row, Status};
        let t = TestEnv::new();
        let done = t.cfg.experiment("T-done").unwrap();
        let row = |path: &str, algo| Row {
            path: path.into(),
            bytes: 1,
            mtime: "1.0".into(),
            algo,
            hash: if algo == Algo::Size { "-".into() } else { "ab".into() },
            status: Status::Ok,
            url: "https://x.example/f".into(),
        };
        let m = t.paths.manifest("ds-test").unwrap();
        let rows = [row("a", Algo::Sha256), row("b", Algo::Size)].map(|r| (r.path.clone(), r)).into_iter().collect();
        manifest::write(&m, &rows).unwrap();
        let d = data_gate(&t.paths, done);
        assert_eq!(d.verdict, Verdict::Warn, "{d:?}");
        assert!(d.detail.contains("1 of 2 files verified by size only"), "{d:?}");
        let rows = [row("a", Algo::Sha256)].map(|r| (r.path.clone(), r)).into_iter().collect();
        manifest::write(&m, &rows).unwrap();
        assert_eq!(data_gate(&t.paths, done).verdict, Verdict::Pass);
    }
}
