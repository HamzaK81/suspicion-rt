"""Linux process controls: names, parent-death signal, CPU affinity, nice, RT class.

Everything here is best effort: a control that needs privileges the process
lacks is reported, not fatal, so the runtime still works as a normal user.
"""
import ctypes
import os
import signal

PR_SET_PDEATHSIG = 1
PR_SET_NAME = 15

try:
    _libc = ctypes.CDLL(None, use_errno=True)
except OSError:
    _libc = None


def set_process_name(name):
    """Name shown by ps/top/htop (15 chars max)."""
    if _libc is not None:
        try:
            _libc.prctl(PR_SET_NAME, name.encode()[:15], 0, 0, 0)
        except Exception:
            pass


def die_with_parent():
    """Ask the kernel to SIGKILL us if the supervisor dies, so no orphan keeps the GPU."""
    if _libc is not None:
        try:
            _libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        except Exception:
            pass


def apply_cpu_policy(policy):
    """policy: {'cpus': [ints], 'nice': int, 'rt_priority': int}. Returns what was applied."""
    applied = {}
    if not policy:
        return applied
    cpus = policy.get("cpus")
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
            applied["cpus"] = sorted(os.sched_getaffinity(0))
        except OSError as e:
            applied["cpus_error"] = str(e)
    nice = policy.get("nice")
    if nice is not None:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, int(nice))
            applied["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
        except OSError as e:
            applied["nice_error"] = str(e)
    rt = policy.get("rt_priority")
    if rt:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(rt)))
            applied["sched"] = f"SCHED_FIFO/{rt}"
        except OSError as e:
            applied["sched_error"] = f"{e} (needs CAP_SYS_NICE: run with sudo or setcap)"
    return applied


def proc_stats(pid):
    """Context switches and page faults for a pid, read from /proc."""
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("voluntary_ctxt_switches"):
                    out["vcsw"] = int(line.split()[1])
                elif line.startswith("nonvoluntary_ctxt_switches"):
                    out["ivcsw"] = int(line.split()[1])
                elif line.startswith("VmRSS"):
                    out["rss_mb"] = int(line.split()[1]) / 1024
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
            out["minflt"] = int(fields[7])
            out["majflt"] = int(fields[9])
            out["cpu_s"] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        pass
    return out
