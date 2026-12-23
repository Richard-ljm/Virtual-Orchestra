"""Use only a stereo recording, saved calibration and score anchors."""
import json
import numpy as np
from .data import RATE, ROOT, digest, read_stereo, write_csv
from .neural import load_net
from .dsp import EDGES, check_pair, rest_gate
from .evaluation import relative_change
from .export import audition, tracks_for
from .separator import MODEL_ID, CHECKSUM, estimate


def demonstrate(args, model):
    plan = json.loads((ROOT / "alignment.json").read_text(encoding="utf-8"))
    if digest(args.recording) != plan["sha256"]:
        raise ValueError("This alignment is only valid for the named Musopen FLAC.")
    gains = json.loads((args.results / "gains.json").read_text(encoding="utf-8"))
    if (gains["weights"], gains["model"], gains["edges_hz"]) != (CHECKSUM, MODEL_ID, EDGES):
        raise ValueError("Incompatible calibration.")
    if digest(args.results / "m3.pt") != gains["m3_sha256"]:
        raise ValueError("M3 checkpoint mismatch.")
    net = load_net(args.results / "m3.pt")
    anchors = {(a["measure"], a["beat"]): a["seconds"] for a in plan["anchors"]}
    stop, resume = anchors[463, 2], anchors[499, 3]
    rows = []
    for clip in plan["clips"]:
        key = "brahms-" + clip["id"]
        start = clip["start_s"]
        x = read_stereo(args.recording, start * RATE, (clip["end_s"]-start)*RATE)
        d, _ = estimate(model, x, args.cache, key)
        tracks = tracks_for(x, d, gains, net)
        pairs = ["M1", "M2", "M3", "full"]
        if clip["id"].startswith("rest-"):
            gate = rest_gate(len(x), start, stop, resume)
            removed = gate * tracks["M2_removed"]
            tracks["gated"] = x - removed
            tracks["gated_removed"] = removed
            check_pair(x, tracks["gated"], removed)
            pairs.append("gated")
            rest = gate[:, 0] == 0
            if not np.array_equal(tracks["gated"][rest], x[rest]):
                raise ValueError("The gate failed to pass the original through.")
            for method in ("M2", "gated"):
                delta = tracks[method+"_removed"][rest]
                rows.append(dict(id=key, method=method, settled_rest_s=round(rest.sum()/RATE, 3),
                                 change_pct=relative_change(delta, x[rest])))
        audition(args.samples / key, tracks, pairs, dict(
            **clip, target="both clarinets", reference_available=False, recording=plan["recording"],
            alignment_sha256=digest(ROOT / "alignment.json"), model=MODEL_ID,
            weights=CHECKSUM, m3_sha256=gains["m3_sha256"], M1=gains["M1"], M2=gains["M2"], edges_hz=EDGES))
        print(key, flush=True)
    write_csv(args.results / "brahms_rest.csv", rows)
