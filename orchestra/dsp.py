"""Stereo least squares calibration and reference-free rendering."""
import numpy as np
from scipy import signal
from .data import RATE

EDGES = [125, 250, 500, 1000, 2000]
FFT = 4096
HOP = 1024
BAND = np.searchsorted(EDGES, np.fft.rfftfreq(FFT, 1 / RATE), side="right")
EPS = 1e-12


def spectrum(x):
    return signal.stft(x.T, fs=RATE, nperseg=FFT, noverlap=FFT-HOP)[2]


def waveform(z, length):
    return signal.istft(z, fs=RATE, nperseg=FFT, noverlap=FFT-HOP)[1].T[:length].copy()


def statistics(estimate, target):
    d, c = spectrum(estimate), spectrum(target)

    def pool(values):
        return np.bincount(BAND, weights=values.sum(axis=(0, 2), dtype=np.float64))

    return np.stack([pool((d.conj() * c).real), pool(np.abs(d)**2)])


def calibrate(totals):
    cross, energy = totals
    alpha = float(np.clip(cross.sum() / (energy.sum() + EPS), 0, 1))
    gains = np.clip(cross / (energy + EPS), 0, 1)
    gains[energy <= max(EPS, energy.sum() * 1e-8)] = alpha
    return {"M1": alpha, "M2": gains.tolist()}


def render(x, d, method, gains, net=None):
    if method == "M3":
        from .neural import predict
        if net is None:
            raise ValueError("M3 requires a trained gain network.")
        return predict(x, d, net)[:2]
    if method == "M0":
        return x.copy(), np.zeros_like(x)
    if method == "M1":
        removed = d * gains["M1"]
    elif method == "M2":
        curve = np.asarray(gains["M2"], dtype="f")[BAND]
        removed = waveform(spectrum(d) * curve[None, :, None], len(x))
    elif method == "full":
        removed = d
    else:
        raise ValueError(method)
    y = x - removed
    return y, removed


def check_pair(x, y, removed):
    if x.shape != y.shape or x.shape != removed.shape:
        raise ValueError("Mismatched sample clocks.")
    peak = float(np.max(np.abs(x - (y + removed))))
    if not np.isfinite(peak) or peak > 2e-6:
        raise ValueError(f"Reconstruction failed: {peak}")
    return peak


def rest_gate(samples, start_s, stop_s, resume_s):
    """Wait 0.6 s for decay, glide out for 0.4 s, open before the next attack."""
    t = start_s + np.arange(samples) / RATE
    ramp = np.minimum((t - stop_s - 0.6) / 0.4, (resume_s - 0.25 - t) / 0.4)
    return (0.5 + 0.5 * np.cos(np.pi * np.clip(ramp, 0, 1))).astype("f")[:, None]
