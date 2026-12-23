"""Read The Spheres stereo stems on one absolute sample clock."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import soundfile as sf

RATE = 48000
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/the_spheres/stereo_mix/TheSpheresDataset-StereoMix/TheSpheres_data"
CLARINETS = ("Clarinet_1", "Clarinet_2")
COMMON = "Bass Bassoon_1 Bassoon_2 Clarinet_1 Clarinet_2 Horn_1 Horn_2 Oboe_1 Oboe_2"
PARTS = {
    "Mozart": COMMON + " Cello Flute Viola Violin_1 Violin_2",
    "Tchaikovsky": COMMON + " Cello_1 Cello_2 Flute_1 Flute_2 Harp Horn_3 Horn_4"
    " Piccolo Timpani Trombone_1 Trombone_2 Trombone_3 Trumpet_1 Trumpet_2 Tuba"
    " Viola_1 Viola_2 Violin_1_1 Violin_1_2 Violin_2_1 Violin_2_2 coranglais"
    " untunedpercussion_1 untunedpercussion_2",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Clip:
    id: str
    work: str
    split: str
    start_s: int
    end_s: int

    @property
    def duration(self):
        return self.end_s - self.start_s


def manifest(path):
    with path.open(encoding="utf-8-sig") as f:
        clips = [Clip(r["id"], r["work"], r["split"], int(r["start_s"]), int(r["end_s"]))
                 for r in csv.DictReader(f)]
    if {c.split for c in clips} != {"fit", "validation", "test"}:
        raise ValueError("Expected fit, validation and test partitions.")
    if len({c.id for c in clips}) != len(clips):
        raise ValueError("Duplicate clip ID.")
    for c in clips:
        if not c.id.isalnum() or c.start_s < 0 or c.duration < 1:
            raise ValueError(f"Invalid clip: {c}")
        if c.work != ("Mozart" if c.split == "test" else "Tchaikovsky"):
            raise ValueError("Reserve Mozart for testing only.")
    for work in PARTS:
        group = sorted((c for c in clips if c.work == work), key=lambda c: c.start_s)
        for left, right in zip(group, group[1:]):
            gap = 10 if left.split != right.split else 0
            if right.start_s - left.end_s < gap or right.split < left.split:
                raise ValueError(f"Invalid partition boundary: {left.id}, {right.id}")
    return clips


def stems(root, work):
    folder = root / work / "StereoMix"
    paths = {p.stem: p for p in sorted(folder.glob("*.flac"))}
    missing = set(PARTS[work].split()) ^ paths.keys()
    if missing:
        raise ValueError(f"Missing or unexpected stems in {folder}: {sorted(missing)}")
    return paths


def read_stereo(path, start, length, pad_tail=False):
    with sf.SoundFile(path) as f:
        if f.samplerate != RATE or f.channels != 2:
            raise ValueError(f"Expected 48 kHz stereo: {path}")
        if start + length > len(f) and not pad_tail:
            raise ValueError(f"Truncated input: {path}")
        data = np.zeros((length, 2), np.float32)
        # Some percussion stems end before the recording ends.
        if start < len(f):
            f.seek(start)
            n = min(length, len(f) - start)
            data[:n] = f.read(n, dtype="float32")
    if not np.isfinite(data).all():
        raise ValueError(f"Invalid samples: {path}")
    return data


def remix(paths, clip):
    start, n = clip.start_s * RATE, clip.duration * RATE
    background = np.zeros((n, 2), np.float64)
    section = np.zeros_like(background)
    for name, path in paths.items():
        part = read_stereo(path, start, n, name.startswith("untunedpercussion"))
        if name in CLARINETS:
            section += part
        else:
            background += part
    return background.astype("f"), section.astype("f")


def check_clips(clips):
    """Require the predeclared disjoint Mozart windows."""
    with (ROOT / "check.csv").open(encoding="utf-8-sig") as f:
        extra = [Clip(r["id"], r["work"], r["split"], int(r["start_s"]), int(r["end_s"]))
                 for r in csv.DictReader(f)]
    expected = [Clip(f"c{s:04d}", "Mozart", "check", s, s + 12) for s in range(15, 1800, 90)]
    if extra != expected:
        raise ValueError("The check set has changed.")
    for c in extra:
        for old in clips:
            if c.id == old.id or (old.work == c.work and
                    max(c.start_s-old.end_s, old.start_s-c.end_s) < 3):
                raise ValueError(f"Insufficient separation from {old.id}")
    return extra
