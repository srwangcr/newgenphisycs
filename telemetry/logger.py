import json
import os
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import psutil


def get_git_commit(repo_root: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "nogit"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def report_path_for(log_path: str, report_name: str, explicit: Optional[str] = None) -> str:
    """Ubicación del reporte agregado.

    Para los logs canónicos (`logs/*.jsonl`) el reporte va a `reports/<report_name>`.
    Para cualquier otra carpeta (smoke tests, auditorías aisladas) va junto al log,
    de modo que un run de prueba nunca pueda sobrescribir la evidencia canónica.
    """
    if explicit:
        return explicit
    log_abs = os.path.abspath(log_path)
    log_dir = os.path.dirname(log_abs)
    if os.path.basename(log_dir) == "logs":
        return os.path.join(os.path.dirname(log_dir), "reports", report_name)
    return os.path.join(log_dir, report_name)


class JsonlLogger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("timestamp_utc", now_iso())
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


@dataclass
class RunMetrics:
    commit: str
    seed: int
    option: str
    mode: str
    wall_clock_s: float
    rss_peak_mb: float
    vram_peak_mb: Optional[float]
    p95_step_ms: float
    p99_step_ms: float
    one_percent_low_ms: float
    l2_error: Optional[float]
    conservation_residual: Optional[float]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TelemetryTracker:
    """Tracks wall-clock, per-step times, and RSS peak for a run."""

    def __init__(self, sample_interval_s: float = 0.05):
        self.sample_interval_s = sample_interval_s
        self.proc = psutil.Process(os.getpid())
        self.step_times_s = []
        self.rss_samples_mb = []
        self._start = None
        self._end = None
        self._last_sample = 0.0

    def start(self) -> None:
        self._start = time.perf_counter()
        self._last_sample = 0.0
        self.sample()

    def sample(self) -> None:
        now = time.perf_counter()
        if self._start is None:
            return
        if (now - self._last_sample) >= self.sample_interval_s or not self.rss_samples_mb:
            rss_mb = self.proc.memory_info().rss / (1024 * 1024)
            self.rss_samples_mb.append(rss_mb)
            # include children if any
            for child in self.proc.children(recursive=True):
                try:
                    rss_mb += child.memory_info().rss / (1024 * 1024)
                except psutil.Error:
                    pass
            self.rss_samples_mb[-1] = rss_mb
            self._last_sample = now

    def record_step(self, dt_s: float) -> None:
        self.step_times_s.append(dt_s)
        self.sample()

    def stop(self) -> None:
        self._end = time.perf_counter()
        self.sample()

    @property
    def wall_clock_s(self) -> float:
        if self._start is None:
            return 0.0
        end = self._end if self._end is not None else time.perf_counter()
        return end - self._start

    @property
    def rss_peak_mb(self) -> float:
        return max(self.rss_samples_mb) if self.rss_samples_mb else 0.0

    def _percentile(self, values, p: float) -> float:
        if not values:
            return 0.0
        vals = sorted(values)
        k = (len(vals) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(vals) - 1)
        if f == c:
            return vals[f]
        return vals[f] + (k - f) * (vals[c] - vals[f])

    def summary(self) -> Dict[str, float]:
        step_ms = [s * 1000.0 for s in self.step_times_s]
        # 1% low = mean of worst 1% step times (largest times)
        one_pct_low = 0.0
        if step_ms:
            n = max(1, int(len(step_ms) * 0.01))
            worst = sorted(step_ms, reverse=True)[:n]
            one_pct_low = sum(worst) / len(worst)
        return {
            "wall_clock_s": self.wall_clock_s,
            "rss_peak_mb": self.rss_peak_mb,
            "p95_step_ms": self._percentile(step_ms, 95),
            "p99_step_ms": self._percentile(step_ms, 99),
            "one_percent_low_ms": one_pct_low,
            "n_steps": len(step_ms),
        }


def check_memory_or_fail(limit_mb: float = 14000.0) -> float:
    """Fail loudly if RSS is too high for 16GB system."""
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    for child in proc.children(recursive=True):
        try:
            rss_mb += child.memory_info().rss / (1024 * 1024)
        except psutil.Error:
            pass
    if rss_mb > limit_mb:
        raise MemoryError(
            f"RSS {rss_mb:.1f} MB exceeds safety limit {limit_mb:.1f} MB on 16GB system. "
            "Refusing to continue to avoid OOM/swap thrashing."
        )
    return rss_mb
