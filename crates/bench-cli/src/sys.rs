//! Thin wrappers over the few POSIX calls the orchestrator needs.

use anyhow::{bail, Context, Result};
use std::ffi::CString;
use std::fs::File;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Bytes available to unprivileged users on the filesystem holding `p` (or its nearest existing ancestor).
pub fn free_bytes(p: &Path) -> Result<u64> {
    let mut probe = p;
    while !probe.exists() {
        probe = probe.parent().context("no existing ancestor")?;
    }
    let c = CString::new(probe.as_os_str().as_bytes())?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        bail!("statvfs({}) failed: {}", probe.display(), std::io::Error::last_os_error());
    }
    Ok(s.f_bavail as u64 * s.f_frsize as u64)
}

/// A zombie counts as dead: it has exited and holds no cores or memory, only a row in the process table until
/// its parent reaps it. In a container whose PID 1 never reaps (an Azure ML job: PID 1 is the job's shell), the
/// orphans of a killed process group stay zombies for the life of the container.
pub fn pid_alive(pid: u32) -> bool {
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    (r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)) && !is_zombie(pid)
}

/// True if `/proc/<pid>/stat` says the process is a zombie (state `Z`, field 3). False where /proc does not exist.
pub fn is_zombie(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| stat_state(&s) == Some('Z'))
}

fn stat_state(stat: &str) -> Option<char> {
    stat[stat.rfind(')')? + 1..].split_whitespace().next()?.chars().next()
}

/// Process start time in clock ticks since boot (Linux /proc/<pid>/stat field 22). None elsewhere.
/// Stored with each job so a recycled pid is never mistaken for our process.
pub fn start_ticks(pid: u32) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = &s[s.rfind(')')? + 1..];
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// True where `/proc` exists (Linux). Start times and process groups are only checked there.
pub fn has_proc() -> bool {
    Path::new("/proc/self/stat").exists()
}

/// Same process as recorded: alive, and (where /proc exists) with the same start time. Where /proc exists, a
/// record without a start time (or a process whose start time cannot be read) is never the same process.
pub fn same_process(pid: u32, ticks: Option<u64>) -> bool {
    if !pid_alive(pid) {
        return false;
    }
    match (ticks, start_ticks(pid)) {
        (Some(a), Some(b)) => a == b,
        _ => !has_proc(),
    }
}

/// Live pids whose process group is `pgid` (field 5 of /proc/<pid>/stat); zombies are left out (see `pid_alive`).
/// None where /proc does not exist.
pub fn group_members(pgid: u32) -> Option<Vec<u32>> {
    if !has_proc() {
        return None;
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        let Ok(s) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { continue };
        let pgrp = s.rfind(')').and_then(|i| s[i + 1..].split_whitespace().nth(2)?.parse::<u32>().ok());
        if pgrp == Some(pgid) && stat_state(&s) != Some('Z') {
            out.push(pid);
        }
    }
    Some(out)
}

/// True if process `pid` has `key=value` in its environment (/proc/<pid>/environ); false if unreadable.
pub fn has_env(pid: u32, key: &str, value: &str) -> bool {
    let want = format!("{key}={value}");
    std::fs::read(format!("/proc/{pid}/environ"))
        .is_ok_and(|env| env.split(|&b| b == 0).any(|kv| kv == want.as_bytes()))
}

/// Signal a whole process group (our jobs run in their own group, so this reaches joblib workers too).
pub fn kill_group(pgid: u32, sig: i32) -> Result<()> {
    if unsafe { libc::kill(-(pgid as libc::pid_t), sig) } != 0 {
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::ESRCH) {
            bail!("kill(-{pgid}, {sig}): {e}");
        }
    }
    Ok(())
}

/// Exclusive advisory lock held until the returned file is dropped.
pub fn lock(path: &Path) -> Result<File> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let f = File::options().create(true).truncate(false).write(true).open(path)?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
        bail!("flock({}): {}", path.display(), std::io::Error::last_os_error());
    }
    Ok(f)
}

pub fn loadavg() -> Option<String> {
    std::fs::read_to_string("/proc/loadavg").ok().map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    #[test]
    fn own_process_is_alive_and_free_space_is_positive() {
        let me = std::process::id();
        assert!(pid_alive(me));
        assert!(same_process(me, start_ticks(me)));
        assert!(free_bytes(Path::new("/tmp/does/not/exist/yet")).unwrap() > 0);
    }

    #[test]
    fn zombie_state_is_read_from_stat_even_with_spaces_and_parentheses_in_the_name() {
        assert_eq!(stat_state("12 (a b) c) Z 1 12 12 0"), Some('Z'));
        assert_eq!(stat_state("12 (sleep) S 1 12 12 0"), Some('S'));
        assert_eq!(stat_state("garbage"), None);
    }

    #[test]
    fn recycled_pid_is_not_the_same_process() {
        let me = std::process::id();
        if let Some(t) = start_ticks(me) {
            assert!(!same_process(me, Some(t + 1)));
        }
        // Where /proc exists, a record without a start time proves nothing: never the same process.
        assert_eq!(same_process(me, None), !Path::new("/proc/self/stat").exists());
    }

    #[test]
    fn group_members_and_environment_on_linux() {
        let mut c = std::process::Command::new("sleep")
            .arg("5")
            .env("SYNAPTEXT_JOB_ID", "J-env")
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = c.id();
        if has_proc() {
            assert_eq!(group_members(pid), Some(vec![pid]));
            assert!(has_env(pid, "SYNAPTEXT_JOB_ID", "J-env"));
            assert!(!has_env(pid, "SYNAPTEXT_JOB_ID", "J-other"));
        } else {
            assert_eq!(group_members(pid), None);
        }
        c.kill().unwrap();
        c.wait().unwrap();
    }
}
