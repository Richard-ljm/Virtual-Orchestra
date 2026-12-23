"""Check the published study using only the manifest, tables and listening files."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from orchestra.data import check_clips
import soundfile as sf
from orchestra.data import RATE, digest, manifest
from orchestra.dsp import calibrate
from orchestra.evaluation import METHODS, summarize


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root):
    tables = root / "results"
    clips = manifest(Path(__file__).with_name("manifest.csv"))
    gains = json.loads((tables / "gains.json").read_text())
    require(gains["manifest_sha256"] == digest(Path(__file__).with_name("manifest.csv")),
            "Manifest version mismatch")
    derived = calibrate(np.array([gains["cross"], gains["energy"]]))
    for method in derived:
        np.testing.assert_allclose(derived[method], gains[method])
    training = json.loads((tables / "training.json").read_text())
    require(digest(tables / "m3.pt") == gains["m3_sha256"], "M3 weights mismatch")
    require(training["check_sha256"] == digest(Path(__file__).with_name("check.csv")), "Check split changed")
    for split in ("fit", "validation"):
        require(training[split+"_ids"] == [c.id for c in clips if c.split == split], split)
    history = read_rows(tables / "history.csv")
    require(len(history) == training["epochs"], "Truncated history")
    best = min(history, key=lambda r: float(r["validation"]))
    require(int(best["epoch"]) == training["best_epoch"], "Checkpoint selection")
    np.testing.assert_allclose(float(best["validation"]), training["best_validation"])
    clips += check_clips(clips)
    lookup = {c.id: c for c in clips}
    rows = read_rows(tables / "metrics.csv")
    expected = {(c.id, m) for c in clips if c.split != "fit" for m in METHODS}
    require(len(rows) == len(expected) and {(r["id"], r["method"]) for r in rows} == expected,
            "Missing or duplicate comparisons")
    for r in rows:
        c = lookup[r["id"]]
        require((c.work, c.split, c.start_s, c.end_s) ==
                (r["work"], r["split"], int(r["start_s"]), int(r["end_s"])), c.id)
        for key in list(r)[6:]:
            r[key] = float(r[key]) if r[key] else None
        require(r["reconstruction_peak"] < 2e-6, r["id"])
        if r["active_s"]:
            expected_db = 10*np.log10((r["baseline_sse"]+1e-12)/(r["error_sse"]+1e-12))
            np.testing.assert_allclose(expected_db, r["improvement_db"])
        else:
            require(r["improvement_db"] is None, "Silent target given a score")
        require(bool(r["rest_s"]) == (r["rest_change_pct"] is not None), r["id"])
    summary = read_rows(tables / "summary.csv")
    require(len(summary) == 3 * len(METHODS), "Incomplete summary")
    for recorded, computed in zip(summary, summarize(rows), strict=True):
        for key, val in computed.items():
            if val is None or isinstance(val, str):
                require(recorded[key] == (val or ""), key)
            else:
                np.testing.assert_allclose(float(recorded[key]), val)
    dev = {c.id for c in clips if c.split == "validation"}
    plan = json.loads(Path(__file__).with_name("alignment.json").read_text())
    brahms = {"brahms-" + c["id"] for c in plan["clips"]}
    folders = list((root / "samples").glob("*/metadata.json"))
    names = {p.parent.name for p in folders}
    require(brahms <= names and len(names - brahms) == 3 and (names - brahms) <= dev,
            "Invalid listening set")
    for path in folders:
        info = json.loads(path.read_text())
        folder = path.parent
        audio = {}
        for p in folder.glob("*.flac"):
            data, rate = sf.read(p, dtype="float32")
            require(data.shape == (info["samples"], 2) and rate == RATE, str(p))
            audio[p.stem] = data
        require(info["stereo_gain"] == .25, "Listening gain changed")
        require(info["m3_sha256"] == gains["m3_sha256"], "Wrong listening checkpoint")
        require(set(METHODS) <= set(info["blind_order"]), folder.name)
        for method in info["blind_order"]:
            if method != "M0":
                residual = audio["M0"] - audio[method] - audio[method + "_removed"]
                require(abs(residual).max() <= 2/32768, folder.name)
        if folder.name in dev:
            require("ideal" in audio and "ideal_minus_first" in audio, "Missing reference")
        if "rest-" in folder.name:
            require("gated" in audio, "Missing gate control")
    print(f"Verified {len(rows)} measurements and {len(folders)} listening sets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    verify(parser.parse_args().root)
