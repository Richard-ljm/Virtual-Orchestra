"""Fixed split evaluation. Test audio is loaded only after calibration."""
from dataclasses import asdict
import json
import platform
from time import perf_counter
import numpy as np
import scipy
import soundfile as sf
import torch
from .neural import fit, training_pair
from .data import (ROOT, check_clips, CLARINETS, RATE, digest, manifest, read_stereo, remix,
                   stems, write_csv, write_json)
from .dsp import EDGES, FFT, HOP, calibrate, check_pair, render, statistics
from .evaluation import METHODS, measurements, regions, relative_change, summarize
from .export import audition, save_pair, tracks_for
from .separator import CHECKSUM, HEADROOM, MODEL_ID, estimate


def evaluate(clip, paths, model, gains, net, cache, audio):
    b, c = remix(paths, clip)
    x = b + c
    masks = regions(c, b)
    d, inference = estimate(model, x, cache, clip.id)
    # Re-run on B alone. The estimator never sees a reference alongside X.
    bg_d, bg_time = estimate(model, b, cache, clip.id + "-background")
    if audio:
        folder = audio / clip.id
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / "section.wav", d, RATE, subtype="FLOAT")
        write_json(folder / "metadata.json", dict(**asdict(clip), **gains,
                                                target="Clarinet_1 + Clarinet_2", gain=1.0))
    rows = []
    for method in METHODS:
        start = perf_counter()
        y, removed = render(x, d, method, gains, net)
        elapsed = perf_counter() - start
        err = check_pair(x, y, removed)
        if audio:
            save_pair(folder, method, x, y, removed)
        _, background_removed = render(b, bg_d, method, gains, net)
        scores = measurements(x, b, y, removed, background_removed, masks)
        inference_cost = 0.0 if method == "M0" else (
            None if inference is None else inference / clip.duration)
        rows.append(dict(**asdict(clip), method=method, **scores,
                         inference_s_per_s=inference_cost, render_s_per_s=elapsed/clip.duration,
                         background_inference_s=bg_time if method != "M0" else 0.0,
                         reconstruction_peak=err))
    return rows


def choose_examples(rows):
    dev = [r for r in rows if r["split"] == "validation" and r["method"] == "M2"]
    active = sorted([r for r in dev if r["improvement_db"] is not None],
                    key=lambda r: r["improvement_db"])
    rests = sorted([r for r in dev if r["rest_change_pct"] is not None],
                   key=lambda r: -r["rest_change_pct"])
    if len(active) < 2:
        raise ValueError("Need at least two active development clips for the listening set.")
    best = active[-1]["id"]
    worst = min((r for r in rows if r["split"] == "validation" and r["id"] != best
                 and r["method"] in ("M1", "M2") and r["improvement_db"] is not None),
                key=lambda r: r["improvement_db"])
    picks = {best: "best active M2", worst["id"]: "worst active " + worst["method"]}
    for r in rests:
        if r["id"] not in picks:
            picks[r["id"]] = "largest remaining rest change"
            return picks
    raise ValueError("Need an additional development clip with a settled rest.")


def examples(clips, paths, rows, model, gains, net, cache, samples, tables):
    picks = choose_examples(rows)
    probes = []
    for clip in clips:
        if clip.id not in picks:
            continue
        b, c = remix(paths, clip)
        x = b + c
        d, _ = estimate(model, x, cache, clip.id)
        tracks = tracks_for(x, d, gains, net)
        tracks["ideal"] = b
        tracks["ideal_minus_first"] = b + read_stereo(
            paths["Clarinet_2"], clip.start_s * RATE, len(x))
        audition(samples / clip.id, tracks, ["M1", "M2", "M3", "full"],
                 dict(**asdict(clip), reason=picks[clip.id], target="both clarinets",
                      **gains))
        # A solo probe tests susceptibility, distinct from source attribution in a mix.
        if picks[clip.id] == "best active M2":
            continue
        for name, path in paths.items():
            if name in CLARINETS:
                continue
            solo = read_stereo(path, clip.start_s * RATE, len(x), name.startswith("untunedpercussion"))
            if np.mean(solo**2) < 1e-6:
                continue
            pred, _ = estimate(model, solo, cache, clip.id + "-" + name)
            for method in ("M1", "M2", "M3"):
                y, removed = render(solo, pred, method, gains, net)
                probes.append(dict(id=clip.id, instrument=name, method=method,
                                   change_pct=relative_change(removed, solo),
                                   level_delta_db=float(10*np.log10(np.mean(y*y)/np.mean(solo*solo)))))
    if probes:
        write_csv(tables / "solo_probes.csv", probes)


def run(args, model):
    clips = manifest(args.manifest)
    clips += check_clips(clips)
    training, validation = [], []
    dev_paths = stems(args.data, "Tchaikovsky")
    totals = np.zeros((2, len(EDGES)+1))
    log = []
    for clip in clips:
        if clip.split != "fit":
            continue
        b, c = remix(dev_paths, clip)
        d, seconds = estimate(model, b+c, args.cache, clip.id)
        training.append(training_pair(b+c, d, c))
        totals += statistics(d, c)
        log.append(dict(**asdict(clip), inference_s=seconds))
        print("fit", clip.id, flush=True)
    gains = dict(**calibrate(totals), edges_hz=EDGES, n_fft=FFT, hop=HOP, model=MODEL_ID,
                 weights=CHECKSUM, sample_rate=RATE, headroom=HEADROOM,
                 manifest_sha256=digest(args.manifest), training_split="fit",
                 cross=totals[0].tolist(), energy=totals[1].tolist())
    tables = args.results
    for clip in clips:
        if clip.split == "validation":
            b, c = remix(dev_paths, clip)
            d, _ = estimate(model, b+c, args.cache, clip.id)
            validation.append(training_pair(b+c, d, c))
    net = fit(training, validation, tables, {
        "fit_ids": [c.id for c in clips if c.split == "fit"],
        "validation_ids": [c.id for c in clips if c.split == "validation"],
        "manifest_sha256": gains["manifest_sha256"], "separator_sha256": CHECKSUM,
        "check_sha256": digest(ROOT / "check.csv"),
    })
    gains["m3_sha256"] = digest(tables / "m3.pt")
    write_json(tables / "gains.json", gains)
    write_csv(tables / "fit.csv", log)
    print("Frozen gains:", gains["M1"], gains["M2"], flush=True)
    frozen = json.loads((tables / "gains.json").read_text(encoding="utf-8"))
    rows = []
    for split in ("validation", "test", "check"):
        paths = dev_paths if split == "validation" else stems(args.data, "Mozart")
        for clip in clips:
            if clip.split == split:
                rows.extend(evaluate(clip, paths, model, frozen, net, args.cache, args.audio))
                print(split, clip.id, rows[-1]["improvement_db"], flush=True)
        write_csv(tables / "metrics.csv", rows)
        if split == "validation":
            examples(clips, paths, rows, model, frozen, net, args.cache, args.samples, tables)
    write_csv(tables / "summary.csv", summarize(rows))
    write_json(tables / "runtime.json", dict(python=platform.python_version(), os=platform.system(),
               device="cpu", threads=torch.get_num_threads(), numpy=np.__version__,
               scipy=scipy.__version__, soundfile=sf.__version__, torch=str(torch.__version__)))
    inputs = []
    for work in ("Tchaikovsky", "Mozart"):
        for path in stems(args.data, work).values():
            info = sf.info(path)
            inputs.append(dict(work=work, stem=path.name, rate=info.samplerate,
                               channels=info.channels, samples=info.frames, sha256=digest(path)))
    write_csv(tables / "inputs.csv", inputs)
