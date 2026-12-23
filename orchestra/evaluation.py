"""Sample-aligned error and collateral change, reported per passage."""
from statistics import median
import numpy as np
from scipy.ndimage import maximum_filter1d
from .data import RATE
from .dsp import EPS

BLOCK = RATE // 10
METHODS = ("M0", "full", "M1", "M2", "M3")


def energy(x):
    return float(np.sum(x*x, dtype=np.float64))


def regions(c, b):
    """Use the same masks for every method. Reject tails and silent backgrounds."""
    def rms(x):
        return np.sqrt(np.mean(x.reshape(-1, BLOCK, 2)**2, axis=(1, 2)))
    level = rms(c)
    active = level >= 10**(-50/20)
    rest = (maximum_filter1d(level, size=11) <= 1e-4) & (rms(b) >= 10**(-65/20))
    rest[:5] = rest[-5:] = False
    return np.repeat(active, BLOCK), np.repeat(rest, BLOCK)


def relative_change(removed, original):
    den = energy(original)
    if den <= EPS:
        return None
    return float(100 * np.sqrt(energy(removed) / den))


def measurements(x, b, y, removed, background_removed, masks):
    active, rest = masks
    baseline, error, improvement = None, None, None
    if active.any():
        ref = b[active]
        baseline = energy(x[active] - ref)
        error = energy(y[active] - ref)
        improvement = float(10 * np.log10((baseline + EPS) / (error + EPS)))
    return dict(active_s=round(active.sum()/RATE, 2), rest_s=round(rest.sum()/RATE, 2),
                baseline_sse=baseline, error_sse=error, improvement_db=improvement,
                rest_change_pct=relative_change(removed[rest], x[rest]),
                background_only_change_pct=relative_change(background_removed, b))


def summarize(rows):
    result = []
    for split in ("validation", "test", "check"):
        for method in METHODS:
            group = [r for r in rows if r["split"] == split and r["method"] == method]
            active = [r for r in group if r["improvement_db"] is not None]
            rests = [r for r in group if r["rest_change_pct"] is not None]
            worst = min(active, key=lambda r: r["improvement_db"], default={})
            def mid(key):
                vals = [r[key] for r in group if r[key] is not None]
                return median(vals) if vals else None
            result.append(dict(
                split=split, method=method, n_active=len(active), n_rest=len(rests),
                median_db=mid("improvement_db"), worst_db=worst.get("improvement_db"),
                worst_id=worst.get("id"), positive=sum(r["improvement_db"] > 0 for r in active),
                median_rest_pct=mid("rest_change_pct"),
                worst_rest_pct=max((r["rest_change_pct"] for r in rests), default=None),
                median_background_only_pct=mid("background_only_change_pct"),
                median_inference_s_per_s=mid("inference_s_per_s"),
                median_render_s_per_s=mid("render_s_per_s")))
    return result
