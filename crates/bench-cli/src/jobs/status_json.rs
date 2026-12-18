//! `synaptext status --json`: the same jobs and warnings as `synaptext status`, as one JSON document.

use super::registry::{self, Job, Live};
use super::supervise::gpu_list;
use crate::config::Config;
use crate::output::Doc;
use crate::paths::Paths;
use crate::sys;
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde_json::{json, Value};

pub fn json(paths: &Paths, cfg: &Config, all: bool) -> Result<Doc> {
    let reg = super::registry(paths)?;
    let jobs = reg.list()?;
    let mut v = value(&jobs, Utc::now(), all, cfg.bench.cpu.budget_cores);
    v["jobs_dir"] = json!(reg.dir.display().to_string());
    v["load_average"] = json!(sys::loadavg());
    Ok(Doc::ok(v))
}

/// `live` is the state now (`starting`, `running`, `finishing`, `orphaned`, `lost`, or the recorded final state);
/// `state` is what job.json records.
pub(super) fn job_json(j: &Job, live: Live) -> Value {
    json!({
        "id": j.id,
        "experiment": j.experiment,
        "live": live.label(j),
        "state": j.state.as_str(),
        "holds_resources": live.holds_resources(),
        "cores": j.cores,
        "gpus": j.gpus,
        "created": j.created,
        "started": j.started,
        "ended": j.ended,
        "wall_secs": j.wall_secs,
        "exit_code": j.exit_code,
        "signal": j.signal,
        "commit": j.commit,
        "log": j.log.display().to_string(),
        "note": j.note,
    })
}

fn value(jobs: &[Job], now: DateTime<Utc>, all: bool, budget: u32) -> Value {
    let mut shown = Vec::new();
    let mut hidden = 0usize;
    let mut warnings = Vec::new();
    for j in jobs {
        let live = registry::liveness(j, now);
        if live == Live::Lost && !j.gpus.is_empty() {
            warnings.push(format!(
                "lost job {} held GPU {}; its release was never noted; check nvidia-smi and note it by hand",
                j.id,
                gpu_list(&j.gpus)
            ));
        }
        if live == Live::Orphaned {
            warnings.push(format!(
                "job {}: its main process and supervisor are gone, but processes are left in its process group; \
                 `synaptext stop {}` ends them",
                j.id, j.id
            ));
        }
        if !all && live == Live::Done {
            hidden += 1;
            continue;
        }
        shown.push(job_json(j, live));
    }
    json!({
        "command": "status",
        "ok": true,
        "all": all,
        "jobs": shown,
        "hidden_finished": hidden,
        "cpu": {"budget_cores": budget, "in_use": registry::usage(jobs, now).cores},
        "warnings": warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::super::registry::{dead_pid, sample_job, State};
    use super::*;

    #[test]
    fn finished_jobs_are_hidden_unless_all_and_lost_gpu_jobs_warn() {
        let mut done = sample_job("20261203T000000Z-T1");
        done.state = State::Exited;
        done.exit_code = Some(0);
        let mut lost = sample_job("20261203T000001Z-T1");
        lost.state = State::Running;
        lost.child_pid = Some(dead_pid());
        lost.supervisor_pid = Some(dead_pid());
        lost.gpus = vec![4];
        let jobs = vec![done, lost];
        let v = value(&jobs, Utc::now(), false, 32);
        assert_eq!((v["command"].as_str(), v["ok"].as_bool()), (Some("status"), Some(true)));
        assert_eq!(v["hidden_finished"], 1);
        assert_eq!(v["jobs"].as_array().unwrap().len(), 1);
        assert_eq!(v["jobs"][0]["live"], "lost");
        assert_eq!(v["jobs"][0]["state"], "running");
        assert_eq!(v["jobs"][0]["gpus"], json!([4]));
        assert!(v["warnings"][0].as_str().unwrap().contains("held GPU 4"), "{v}");
        assert_eq!(v["cpu"]["budget_cores"], 32);
        let v = value(&jobs, Utc::now(), true, 32);
        assert_eq!((v["jobs"].as_array().unwrap().len(), v["hidden_finished"].as_u64()), (2, Some(0)));
        assert_eq!(v["jobs"][0]["live"], "exited");
        assert_eq!(v["jobs"][0]["exit_code"], 0);
    }
}
