"""
Keeps the laptop cool. Used by every script that runs for more than a minute.

    guard = CoolGuard()
    for step in ...:
        work()
        guard.rest()

Three protections:
    1. Short breaks: after every ~2 s of work it sleeps for half as long.
    2. Temperature limit: above the limit it waits until things cool down.
    3. Few CPU threads (limit_threads), so most cores stay free.

Run:  python src/laptop.py     -> shows the temperatures it can read
"""
import glob
import os
import subprocess
import time

CPU_LIMIT, GPU_LIMIT = 80, 72      # degrees Celsius: pause above this
COOL_BY = 10                       # continue once this much cooler


def limit_threads(n=2):
    """Call before importing numpy or torch."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(n)


def gpu_temp():
    """NVIDIA GPU temperature, or None if it cannot be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        return float(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def cpu_temp():
    """CPU package temperature on Linux, or None if it cannot be read."""
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            with open(zone + "/type") as f:
                kind = f.read().strip()
            if kind in ("x86_pkg_temp", "k10temp", "TCPU"):
                with open(zone + "/temp") as f:
                    return int(f.read()) / 1000
        except (OSError, ValueError):
            continue
    return None


class CoolGuard:
    def __init__(self, rest_ratio=0.5, work_block=2.0):
        self.rest_ratio, self.work_block = rest_ratio, work_block
        self.block_start = self.last_check = time.time()
        self.paused = 0.0                   # seconds spent waiting for cooling

    def rest(self):
        now = time.time()
        worked = now - self.block_start
        if worked < self.work_block:
            return
        if now - self.last_check > 10:       # measure while still warm, then rest
            self._wait_until_cool()
            self.last_check = time.time()
        time.sleep(self.rest_ratio * worked)
        self.block_start = time.time()

    def _wait_until_cool(self):
        cpu, gpu = cpu_temp() or 0, gpu_temp() or 0
        if cpu < CPU_LIMIT and gpu < GPU_LIMIT:
            return
        print(f"  warm (CPU {cpu:.0f}, GPU {gpu:.0f} C), pausing to cool down", flush=True)
        start = time.time()
        while cpu > CPU_LIMIT - COOL_BY or gpu > GPU_LIMIT - COOL_BY:
            if time.time() - start > 600:
                raise SystemExit("Still hot after 10 minutes. Stopped to protect the laptop.")
            time.sleep(5)
            cpu, gpu = cpu_temp() or 0, gpu_temp() or 0
        self.paused += time.time() - start


if __name__ == "__main__":
    for name, value, limit in (("CPU", cpu_temp(), CPU_LIMIT), ("GPU", gpu_temp(), GPU_LIMIT)):
        text = "not readable" if value is None else f"{value:.0f} C"
        print(f"{name}: {text} (pauses above {limit} C)")