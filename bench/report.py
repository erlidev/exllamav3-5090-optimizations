"""Result files, tables, and noise-aware comparison."""
from __future__ import annotations

import datetime as dt
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
NOISE_FILE = Path(__file__).resolve().parent / "noise.json"
DEFAULT_NOISE = 0.02     # relative band for metrics without a measured band
MIN_NOISE = 0.005        # never call a change below 0.5% significant


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_result(res: dict, subdir: str = "", tag: str | None = None) -> Path:
    d = RESULTS / subdir if subdir else RESULTS
    d.mkdir(parents = True, exist_ok = True)
    name = res.get("timestamp", timestamp())
    if tag:
        name += "_" + re.sub(r"[^A-Za-z0-9_.-]+", "-", tag)
    p = d / f"{name}.json"
    p.write_text(json.dumps(res, indent = 1, default = str) + "\n")
    return p


def load_result(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def fmt(v: float) -> str:
    if v is None:
        return "-"
    a = abs(v)
    if a >= 1000: return f"{v:,.0f}"
    if a >= 100: return f"{v:.1f}"
    if a >= 1: return f"{v:.2f}"
    return f"{v:.3f}"


def _tab(rows, headers) -> str:
    from tabulate import tabulate
    return tabulate(rows, headers = headers, tablefmt = "simple", disable_numparse = True)


def metrics_table(metrics: dict) -> str:
    rows = []
    for k, m in metrics.items():
        spread = (m["max"] - m["min"]) / m["median"] * 100 if m["median"] else 0
        rows.append([k, fmt(m["median"]), f"{fmt(m['min'])} - {fmt(m['max'])}", f"{spread:.1f}%", m["unit"]])
    return _tab(rows, ["metric", "median", "min - max", "spread", "unit"])


def load_noise() -> dict:
    if NOISE_FILE.exists():
        return json.loads(NOISE_FILE.read_text()).get("metrics", {})
    return {}


def compare(base: dict, new: dict, noise: dict | None = None) -> tuple[str, dict]:
    """Delta table new vs base. A delta is significant only if it exceeds the metric's noise band."""
    noise = load_noise() if noise is None else noise
    bm, nm = base["metrics"], new["metrics"]
    rows, summary = [], {"better": [], "worse": [], "neutral": []}
    for k in nm:
        if k not in bm:
            continue
        b, n = bm[k]["median"], nm[k]["median"]
        if not b:
            continue
        hib = nm[k].get("higher_is_better", True)
        delta = (n - b) / b
        band = max(noise.get(k, DEFAULT_NOISE), MIN_NOISE)
        good = delta > 0 if hib else delta < 0
        if abs(delta) <= band:
            verdict = "~ neutral"
            summary["neutral"].append(k)
        elif good:
            verdict = "+ BETTER"
            summary["better"].append(k)
        else:
            verdict = "- WORSE"
            summary["worse"].append(k)
        rows.append([k, fmt(b), fmt(n), f"{delta * 100:+.2f}%", f"±{band * 100:.1f}%", verdict])
    # Correctness-relevant: generation token hashes
    hash_rows = []
    bd, nd = base.get("details", {}).get("generate", {}), new.get("details", {}).get("generate", {})
    for k, v in nd.items():
        if isinstance(v, dict) and "token_hash" in v and k in bd:
            same = v["token_hash"] == bd[k]["token_hash"]
            hash_rows.append(f"  {k}: {'identical' if same else 'DIFFERENT'} output tokens")
            summary.setdefault("token_hash_changed", [])
            if not same:
                summary["token_hash_changed"].append(k)
    text = _tab(rows, ["metric", "base", "new", "delta", "noise", "verdict"])
    if hash_rows:
        text += "\n\nGreedy MTP output vs base:\n" + "\n".join(hash_rows)
    return text, summary


def noise_from_runs(results: list[dict], factor: float = 1.0) -> dict:
    """Relative noise band per metric: the larger of (range of run medians / mean of run medians) across separate
    runs and the median within-run spread, times `factor`."""
    keys = set(results[0]["metrics"])
    for r in results[1:]:
        keys &= set(r["metrics"])
    out = {}
    for k in sorted(keys):
        meds = [r["metrics"][k]["median"] for r in results]
        mean = statistics.fmean(meds)
        if not mean:
            continue
        between = (max(meds) - min(meds)) / mean
        within = statistics.median(
            (r["metrics"][k]["max"] - r["metrics"][k]["min"]) / r["metrics"][k]["median"] for r in results)
        out[k] = round(max(between, within / 2) * factor, 4)
    return out
