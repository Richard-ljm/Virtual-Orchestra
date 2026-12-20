"""Command-line entry points for the study and the listening exercise."""
import argparse
from pathlib import Path
import torch
from .data import ROOT, DATA
from .experiment import run
from .export import blind_set
from .separator import Woodwinds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    study = sub.add_parser("study", help="Fit on Tchaikovsky and evaluate on Mozart")
    study.add_argument("--manifest", type=Path, default=ROOT / "manifest.csv")
    study.add_argument("--data", type=Path, default=DATA)
    study.add_argument("--audio", type=Path, help="Also save every validation and test render as float WAV")
    brahms = sub.add_parser("brahms", help="Render the Musopen case study using saved gains")
    brahms.add_argument("--recording", type=Path, default=ROOT / "datasets/brahms.flac")
    blind = sub.add_parser("blind", help="Copy randomized auditions without their keys")
    blind.add_argument("--out", type=Path, default=ROOT / "build/blind")
    for cmd in (study, brahms, blind):
        cmd.add_argument("--samples", type=Path, default=ROOT / "build/samples")
    for cmd in (study, brahms):
        cmd.add_argument("--weights", type=Path, default=ROOT / "models/woodwinds.pth")
        cmd.add_argument("--cache", type=Path, default=ROOT / "build/cache")
        cmd.add_argument("--results", type=Path, default=ROOT / "build/results")
        cmd.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    if args.command == "blind":
        blind_set(args.samples, args.out)
        return
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    model = Woodwinds(args.weights)
    if args.command == "study":
        run(args, model)
    elif args.command == "brahms":
        from .brahms import demonstrate
        demonstrate(args, model)


if __name__ == "__main__":
    main()
