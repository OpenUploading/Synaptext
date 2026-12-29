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

/// True if `/proc/<pid>/stat` (state `Z`, field 3), or macOS, says the process is a zombie.
pub fn is_zombie(pid: u32) -> bool {
    #[cfg(target_os = "macos")]
    if let Some(i) = macos::bsdinfo(pid, true) {
        return i.pbi_status == libc::SZOMB;
    }
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| stat_state(&s) == Some('Z'))
}

fn stat_state(stat: &str) -> Option<char> {
    stat[stat.rfind(')')? + 1..].split_whitespace().next()?.chars().next()
}

/// Process start time: clock ticks since boot on Linux (/proc/<pid>/stat field 22), microseconds since 1970 on macOS.
/// None where it cannot be read. Stored with each job so a recycled pid is never mistaken for our process.
pub fn start_ticks(pid: u32) -> Option<u64> {
    #[cfg(target_os = "macos")]
    if let Some(i) = macos::bsdinfo(pid, false) {
        return Some(i.pbi_start_tvsec * 1_000_000 + i.pbi_start_tvusec);
    }
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = &s[s.rfind(')')? + 1..];
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// Same process as recorded: alive, and with the same start time. A record without a start time (or a process whose
/// start time cannot be read) is never the same process.
pub fn same_process(pid: u32, ticks: Option<u64>) -> bool {
    pid_alive(pid) && ticks.is_some() && start_ticks(pid) == ticks
}

/// Live pids whose process group is `pgid`, from macOS's own list; zombies are left out (see `pid_alive`). None where they
/// cannot be listed.
#[cfg(target_os = "macos")]
pub fn group_members(pgid: u32) -> Option<Vec<u32>> {
    match macos::group_pids(pgid) {
        Some(pids) => Some(pids.into_iter().filter(|&p| !is_zombie(p)).collect()),
        // An empty list and an error look the same there; a group the kernel does not know has no member.
        None => (!group_exists(pgid)).then(Vec::new),
    }
}

/// Whether the kernel knows process group `pgid` (`kill(-pgid, 0)`; a group of another user counts).
#[cfg(any(test, target_os = "macos"))]
fn group_exists(pgid: u32) -> bool {
    let Ok(id) = i32::try_from(pgid) else { return false };
    // SAFETY: signal 0 checks and sends nothing.
    id > 1
        && (unsafe { libc::kill(-id, 0) } == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH))
}

/// Live pids whose process group is `pgid` (field 5 of /proc/<pid>/stat); zombies are left out (see `pid_alive`). None
/// where they cannot be listed.
#[cfg(not(target_os = "macos"))]
pub fn group_members(pgid: u32) -> Option<Vec<u32>> {
    if !Path::new("/proc/self/stat").exists() {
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

/// True if process `pid` has `key=value` in its environment; false if unreadable (macOS hides the environment of its own
/// tools, such as /bin/sh).
pub fn has_env(pid: u32, key: &str, value: &str) -> bool {
    let want = format!("{key}={value}");
    environ(pid).is_some_and(|env| env.split(|&b| b == 0).any(|kv| kv == want.as_bytes()))
}

/// The environment of process `pid`, each variable ended by a NUL (/proc/<pid>/environ, or macOS's KERN_PROCARGS2).
fn environ(pid: u32) -> Option<Vec<u8>> {
    #[cfg(target_os = "macos")]
    if let Some(args) = macos::procargs(pid) {
        return procargs_env(&args).map(<[u8]>::to_vec);
    }
    std::fs::read(format!("/proc/{pid}/environ")).ok()
}

/// The environment in a KERN_PROCARGS2 buffer: the argument count, the executable's path, NUL padding, the arguments, then
/// the environment, each string ended by a NUL. None when the buffer ends before the environment starts.
#[cfg(any(test, target_os = "macos"))]
fn procargs_env(buf: &[u8]) -> Option<&[u8]> {
    let (argc, rest) = buf.split_first_chunk::<4>()?;
    let argc = usize::try_from(i32::from_ne_bytes(*argc)).ok()?;
    let rest = &rest[rest.iter().position(|&b| b == 0)?..];
    let mut rest = &rest[rest.iter().position(|&b| b != 0)?..];
    for _ in 0..argc {
        rest = &rest[rest.iter().position(|&b| b == 0)? + 1..];
    }
    Some(rest)
}

/// What macOS says about processes, which has no /proc.
#[cfg(target_os = "macos")]
mod macos {
    use std::mem::size_of;
    use std::ptr::null_mut;

    /// The process's record. With `zombies`, one that has exited and is not reaped yet is found too.
    pub fn bsdinfo(pid: u32, zombies: bool) -> Option<libc::proc_bsdinfo> {
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = size_of::<libc::proc_bsdinfo>() as libc::c_int;
        let buf = (&raw mut info).cast();
        let n =
            unsafe { libc::proc_pidinfo(pid as libc::c_int, libc::PROC_PIDTBSDINFO, u64::from(zombies), buf, size) };
        (n == size).then_some(info)
    }

    /// The pids of process group `pgid`, zombies included. None when the call returns none.
    pub fn group_pids(pgid: u32) -> Option<Vec<u32>> {
        const PROC_PGRP_ONLY: u32 = 2; // sys/proc_info.h
        let mut pids: Vec<libc::pid_t> = vec![0; 4096];
        loop {
            let size = (pids.len() * size_of::<libc::pid_t>()) as libc::c_int;
            let n = unsafe { libc::proc_listpids(PROC_PGRP_ONLY, pgid, pids.as_mut_ptr().cast(), size) };
            if n <= 0 {
                return None;
            }
            if n < size {
                pids.truncate(n as usize / size_of::<libc::pid_t>());
                return Some(pids.into_iter().filter(|&p| p > 0).map(|p| p as u32).collect());
            }
            pids = vec![0; pids.len() * 2]; // a full buffer may be cut short
        }
    }

    /// The process's KERN_PROCARGS2 buffer (see `procargs_env`). None when it may not be read.
    pub fn procargs(pid: u32) -> Option<Vec<u8>> {
        let mut max: libc::c_int = 0;
        let mut len = size_of::<libc::c_int>();
        let mut mib = [libc::CTL_KERN, libc::KERN_ARGMAX];
        if unsafe { libc::sysctl(mib.as_mut_ptr(), 2, (&raw mut max).cast(), &mut len, null_mut(), 0) } != 0 {
            return None;
        }
        let mut buf = vec![0u8; usize::try_from(max).ok()?];
        let mut len = buf.len();
        let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid as libc::c_int];
        if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, buf.as_mut_ptr().cast(), &mut len, null_mut(), 0) } != 0 {
            return None;
        }
        buf.truncate(len);
        Some(buf)
    }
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
        let t = start_ticks(me).expect("Linux and macOS both give a start time");
        assert!(!same_process(me, Some(t + 1)));
        // A record without a start time proves nothing: never the same process.
        assert!(!same_process(me, None));
    }

    #[test]
    fn the_environment_is_read_from_a_procargs_buffer_and_not_the_arguments() {
        let buf = |argc: i32, strings: &[u8]| [&argc.to_ne_bytes()[..], strings].concat();
        let b = buf(2, b"/opt/py/bin/python\0\0\0\0python\0SYNAPTEXT_JOB_ID=J\0HOME=/h\0A=\0");
        assert_eq!(procargs_env(&b), Some(&b"HOME=/h\0A=\0"[..]));
        // An environment macOS hides is empty; a buffer cut short, or an impossible count, has none.
        assert_eq!(procargs_env(&buf(1, b"/bin/sh\0\0sh\0")), Some(&b""[..]));
        assert_eq!(procargs_env(&buf(3, b"/bin/sh\0\0sh\0-c\0")), None);
        assert_eq!(procargs_env(&buf(-1, b"/bin/sh\0\0sh\0")), None);
        assert_eq!(procargs_env(b"\x01"), None);
    }

    #[test]
    fn group_members_and_environment_of_a_child() {
        let mut c = std::process::Command::new("sleep")
            .arg("5")
            .env("SYNAPTEXT_JOB_ID", "J-env")
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = c.id();
        assert_eq!(group_members(pid), Some(vec![pid]));
        // macOS hides the environment of /bin/sleep.
        assert!(has_env(pid, "SYNAPTEXT_JOB_ID", "J-env") || cfg!(target_os = "macos"));
        assert!(!has_env(pid, "SYNAPTEXT_JOB_ID", "J-other"));
        assert!(group_exists(pid));
        c.kill().unwrap();
        c.wait().unwrap();
        assert!(!group_exists(pid), "a reaped group is gone");
        assert_eq!(group_members(pid), Some(vec![]), "and has no members, on macOS too");
    }
}
