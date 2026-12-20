"""Fetch and verify the three public inputs without redistributing full archives."""
import argparse
import hashlib
from pathlib import Path
import json
import shutil
import zlib
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SPHERES = "https://zenodo.org/records/17347681/files/TheSpheresDataset-StereoMix.zip?download=1"
MODELS = ("https://github.com/repertorium/SynthSOD-Baseline/releases/download/"
          "pretrained-models/SynthSOD-Baseline-pretrained-models.zip")
MEMBER = "exp/train_xumx_synthsod_woodwinds/best_model.pth"
MODEL_SHA256 = "c0df32c6a9ee50f066ef3f1c0edda3d040d4f328ff876759bd0ec4fd8f2ae828"


def checksum(path, algorithm):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def fetch(url, path, expected, algorithm="sha256"):
    if path.exists():
        if checksum(path, algorithm) != expected:
            raise ValueError(f"Unexpected file at {path}. Check it before retrying.")
        return
    print("Downloading", url, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    request = Request(url, headers={"User-Agent": "Virtual-Orchestra/1.0 (course research)"})
    with urlopen(request, timeout=180) as stream, tmp.open("wb") as f:
        shutil.copyfileobj(stream, f, 1024 * 1024)
    if checksum(tmp, algorithm) != expected:
        raise ValueError(f"Checksum mismatch for {tmp}")
    tmp.replace(path)


def model():
    output = ROOT / "models/woodwinds.pth"
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(".tmp")
        # Deflated payload in the pinned release. Fetch only the woodwind member.
        start, length = 668768287, 101143821
        request = Request(MODELS, headers={"Range": f"bytes={start}-{start + length - 1}"})
        with urlopen(request, timeout=180) as stream:
            if stream.status == 206:
                decoder = zlib.decompressobj(-15)
                with tmp.open("wb") as dst:
                    while block := stream.read(1024 * 1024):
                        dst.write(decoder.decompress(block))
                    dst.write(decoder.flush())
            else:
                # Some mirrors ignore byte ranges.
                import tempfile
                with tempfile.TemporaryFile() as archive, tmp.open("wb") as dst:
                    shutil.copyfileobj(stream, archive)
                    with ZipFile(archive) as z, z.open(MEMBER) as src:
                        shutil.copyfileobj(src, dst)
        if checksum(tmp, "sha256") != MODEL_SHA256:
            raise ValueError("Unexpected woodwinds checkpoint.")
        tmp.replace(output)
    if checksum(output, "sha256") != MODEL_SHA256:
        raise ValueError(f"Check {output} before running the experiment.")


def spheres():
    parent = ROOT / "datasets/the_spheres/stereo_mix"
    folder = parent / "TheSpheresDataset-StereoMix/TheSpheres_data"
    if not folder.exists():
        archive = ROOT / "build/downloads/stereo.zip"
        fetch(SPHERES, archive, "43a5f317d33645ea1446bbefbc931482", "md5")
        with ZipFile(archive) as z:
            z.extractall(parent)
    from orchestra.data import PARTS, stems
    for work in PARTS:
        stems(folder, work)


def brahms():
    plan = json.loads((ROOT / "alignment.json").read_text(encoding="utf-8"))
    fetch(plan["source"], ROOT / "datasets/brahms.flac", plan["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", default=["model", "spheres", "brahms"],
                        help="Any combination of model, spheres and brahms")
    for name in parser.parse_args().inputs:
        if name not in ("model", "spheres", "brahms"):
            parser.error(f"Unknown input: {name}")
        {"model": model, "spheres": spheres, "brahms": brahms}[name]()
        print("Ready:", name)
