"""Lossless, level-matched audition sets and full-resolution renders."""
from pathlib import Path
import random
import numpy as np
import soundfile as sf
from .data import RATE, write_json
from .dsp import check_pair, render

PLAYBACK_GAIN = 0.25


def save_pair(folder, method, x, y, removed):
    folder = folder / method
    folder.mkdir(parents=True, exist_ok=True)
    check_pair(x, y, removed)
    sf.write(folder / "audience_minus.wav", y, RATE, subtype="FLOAT")
    sf.write(folder / "removed.wav", removed, RATE, subtype="FLOAT")


def audition(folder, tracks, pairs, metadata):
    """Write named FLACs and a reproducible blind order for local playback."""
    folder.mkdir(parents=True, exist_ok=True)
    shapes = {t.shape for t in tracks.values()}
    if len(shapes) != 1:
        raise ValueError("Audition tracks have different lengths.")
    for name, track in tracks.items():
        audio = PLAYBACK_GAIN * track
        if not np.isfinite(audio).all() or abs(audio).max() >= 1:
            raise ValueError(f"Unsafe PCM export level for {name}.")
        sf.write(folder / f"{name}.flac", audio, RATE, subtype="PCM_16")
    def read(name):
        return sf.read(folder / f"{name}.flac", dtype="float32")[0]
    x = read("M0")
    errors = {}
    for name in pairs:
        residue = x - read(name) - read(name + "_removed")
        errors[name] = float(abs(residue).max())
        if errors[name] > 2 / 32768:
            raise ValueError("FLAC reconstruction exceeded rounding tolerance.")
    choices = ["M0", *pairs]
    random.Random(folder.name).shuffle(choices)
    write_json(folder / "metadata.json", metadata | dict(
        sample_rate=RATE, samples=len(x), stereo_gain=PLAYBACK_GAIN,
        max_reconstruction_error=errors, blind_order=choices))


def blind_set(samples, destination):
    import shutil
    import json
    for path in samples.glob("*/metadata.json"):
        names = json.loads(path.read_text(encoding="utf-8"))["blind_order"]
        out = Path(destination) / path.parent.name
        out.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(names):
            shutil.copyfile(path.parent / (name + ".flac"), out / f"{index + 1}.flac")


def tracks_for(x, d, gains, net=None):
    tracks = {"M0": x}
    for method in ["M1", "M2", "full"] + (["M3"] if net is not None else []):
        y, removed = render(x, d, method, gains, net)
        check_pair(x, y, removed)
        tracks[method] = y
        tracks[method + "_removed"] = removed
    return tracks
