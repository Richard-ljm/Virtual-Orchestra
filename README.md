# Clarinet Section Attenuation in Orchestral Recordings

Can six frequency-dependent gains preserve more of the orchestra than one gain applied to the same clarinet estimate?

**On Mozart's Symphony No. 40, the uniform gain was slightly better on typical active passages.** Its median error improvement was 1.39 dB, compared with 1.35 dB for the six-band version. Each improved on the original in 50 of 55 active passages. The smaller median rest change for six bands came with a larger worst case.

[One-page report](Report.pdf) · [Listen to the comparisons](#listening-guide) · [Results by passage](results/metrics.csv) · [Reproduce the study](#reproduce-the-study)

![Paired results on Mozart. A uniform gain beats six bands on 33 of 55 active passages.](results/mozart.png)

## What the numbers mean

The Spheres supplies synchronized stereo stems. The two clarinets sum to **C**. All other instruments sum to the ideal accompaniment **B**. The model receives the reconstructed mix **X = B + C** and estimates the clarinet section **D**. Both treatments use the same cached estimate.

| Method | Processing | Active improvement | Worst active | Rest change | B-only change | Render ms/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M0 | Original X | 0.00 dB | 0.00 dB | 0.00% | 0.00% | 0.05 |
| M1 | X − 0.8972 D | +1.39 dB | −1.99 dB | 5.09% | 7.17% | 0.10 |
| M2 | X − six-band estimate | +1.35 dB | −1.32 dB | 4.16% | 6.92% | 8.22 |

The table shows Mozart medians except for the worst active column. The 60 test clips contain 55 with active blocks, 18 with settled rests and 60 background-only probes. A clip may contain both activity and rest. M1 and M2 each require the same additional **31.0 ms of CPU inference per second** on the measured machine. Costs exclude disk I/O, scoring and the separate background probe.

* **Active improvement** is `10 log10 ((sum |X − B|² + ε) / (sum |Y − B|² + ε))`. Positive values mean less error in the accompaniment Y. They do not measure clarinet attenuation directly.
* **Rest change** is `100 × RMS(Y − X) / RMS(X)` inside settled rests. **B-only change** runs the separator again with B alone and measures the same ratio against B over the whole clip. Lower is better. Missing regions have empty cells.
* **Paired results matter.** M1 beat M2 on 33 active clips. M2 reduced changes on only 8 of 18 rest clips and 20 of 60 background-only clips. Its largest test rest change was 12.02% versus 10.89% for M1. At 19:30 in Mozart, both treatments increased error. Keep M1 as the baseline and improve the estimator before recommending a practice track.

See [summary](results/summary.csv), [frozen gains](results/gains.json), [solo probes](results/solo_probes.csv) and [runtime](results/runtime.json). One recording project and one cross-work split limit how far these results generalize. No player preference or live performance outcome was measured.

## Listening guide

Download the repository or open a file and choose **Download raw file**. All FLACs share a gain of 0.25, 48 kHz stereo and matching boundaries within each set. Disable automatic loudness normalization. Start with M0 and the ideal, then compare M1 and M2. Listen to the removed track for instruments that should have stayed.

| Development passage | Why it is included | Matched audio |
| --- | --- | --- |
| Tchaikovsky 22:00–22:12 | Best M2 result on validation, +1.84 dB | [Original](samples/t1320/M0.flac) · [Ideal](samples/t1320/ideal.flac) · [M1](samples/t1320/M1.flac) · [M2](samples/t1320/M2.flac) · [Removed](samples/t1320/M2_removed.flac) |
| Tchaikovsky 16:00–16:12 | M1 increases error by 0.027 dB, M2 improves by 0.194 dB | [Original](samples/t0960/M0.flac) · [Ideal](samples/t0960/ideal.flac) · [M1](samples/t0960/M1.flac) · [M2](samples/t0960/M2.flac) · [Removed](samples/t0960/M1_removed.flac) |
| Tchaikovsky 13:30–13:42 | Worst validation rest change, 17.52% for M2 | [Original](samples/t0810/M0.flac) · [Ideal](samples/t0810/ideal.flac) · [M1](samples/t0810/M1.flac) · [M2](samples/t0810/M2.flac) · [Removed](samples/t0810/M2_removed.flac) |

Every folder also has `full.flac` (subtract D at unit gain) and the corresponding difference tracks. In the three Tchaikovsky folders, `ideal_minus_first.flac` keeps the second clarinet for a separate play-along comparison. All quantitative results target both clarinets together. Separate solo-input tests showed losses of 4.17 dB for piccolo at 16:00 and 2.93 dB for first oboe at 13:30 with M2. These probes measure susceptibility. They cannot isolate each instrument's loss in the full mix.

### Brahms Symphony No. 2, first movement

These examples use the Musopen Symphony recording and frozen gains. There are no isolated references. The local 531-bar score writes both A clarinets on P3. The score has a long rest from bar 463 beat 2 to bar 499 beat 3. [Approximate anchors](alignment.json) come from full-ensemble chroma alignment and spectral spot checks, with the exposition repeat omitted and estimated tuning near A4 = 443 Hz. The listening windows include surrounding bars. The anchors have not been verified by a player.

| Bars | Files | What to listen for |
| --- | --- | --- |
| 167–173 | [Sparse texture](samples/brahms-sparse) | Can both clarinet lines still be heard in bars 171–172? |
| 413–416 | [Shared pitch](samples/brahms-doubling) | Does the viola's shared A4 break up? |
| 463–505 | [Release](samples/brahms-rest-exit) · [Return](samples/brahms-rest-return) | Compare M2 and gated M2 for pumping, lost tails and a clipped re-entry. |

The switch leaves 600 ms for decay, fades processing out over 400 ms and brings it back over 400 ms, reaching full processing 250 ms before re-entry. Inside the protected intervals the original passes through exactly. [Measured changes](results/brahms_rest.csv) describe the switch, without measuring separation quality.

## Reproduce the study

Use Python 3.13 with [uv](https://docs.astral.sh/uv/). From the repository root, verify the published results without downloading the source recordings. The lock selects CPU PyTorch on Linux and Windows.

```bash
uv sync --locked
uv run --locked python verify_results.py
uv run --locked python -m unittest discover -s tests -v
```

To reproduce the full study, including the optional full-resolution WAVs, run the following commands. The checkpoint-dependent test runs after preparation.

```bash
uv run --locked python prepare.py
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m orchestra study --audio build/audio
uv run --locked python -m orchestra brahms
uv run --locked python verify_results.py build
uv run --locked python -m orchestra blind
```

See the [follow-up protocol](PROTOCOL.md) for the planned neural comparison and the new passage list.

* To audit just the published results, run `python verify_results.py` with NumPy, SciPy and SoundFile. For randomized copies of the published examples, run `python -m orchestra blind --samples samples` after installing all requirements. Compare files in `build/blind` before opening each folder's `metadata.json` answer key.
* `prepare.py` checks for local files first. A new setup downloads the [StereoMix archive](https://zenodo.org/records/17347681), the [SynthSOD woodwinds checkpoint](https://github.com/repertorium/SynthSOD-Baseline/releases/tag/pretrained-models) and the [Musopen FLAC](https://commons.wikimedia.org/wiki/File:Brahms_-_Symphony_No._2_in_D_major,_Op._73_-_I._Allegro_non_troppo_(Musopen_Symphony).flac). Allow roughly 3 GB of downloads and 11 GB of free disk space with full renders. Use `python prepare.py model spheres` for the quantitative experiment alone.
* Manual setup also works. Extract the StereoMix ZIP under `datasets/the_spheres/stereo_mix/`. The two work directories should be under `TheSpheresDataset-StereoMix/TheSpheres_data/`. Use `--data PATH` to point at another `TheSpheres_data` directory. Save `exp/train_xumx_synthsod_woodwinds/best_model.pth` as `models/woodwinds.pth` and the named recording as `datasets/brahms.flac`.
* New runs write to `build/`. Omit `--audio build/audio` to skip full-resolution renders. With that flag each validation and test folder contains `section.wav`, a metadata record, and per-method `audience_minus.wav` and `removed.wav`. Float WAVs retain the unscaled stem sum and may exceed full scale. Use the level-matched FLACs for playback.
* The cache includes an input digest, checkpoint identity and inference settings. On cache hits inference time is blank. Supply a fresh `--cache` directory for timings. To regenerate the optional figure, run `uv run --locked python plot_results.py`.

## Protocol

1. [The manifest](manifest.csv) fixes 12-second excerpts every 30 seconds. Tchaikovsky's *Romeo and Juliet* supplies 26 fit clips (0–762 s) and 18 validation clips (810–1332 s). Mozart supplies 60 test clips (0–1782 s). Each range includes gaps. No context crosses a clip boundary. Only validation supplies reference listening examples.
2. Check [the 47 source files](results/inputs.csv) for the expected instrument roster, sample rate and channels. Sum stems at their original gain. The two early-ending percussion files are zero-padded at the tail. Never normalize individual stems.
3. The [inference adapter](orchestra/separator.py) loads the published woodwind parameters with a pinned SHA-256. It scales the input by 0.25, resamples to 44.1 kHz and computes the X-UMX clarinet mask from the channel-mean magnitude. The same mask multiplies both complex channels. Six-second windows overlap by one second with complementary fades. Centered transforms, zero-phase resampling, exact length cropping and inverse scaling restore the 48 kHz sample clock. There is no Wiener refinement. An impulse test checks for lag and channel leakage across a join.
4. [Calibration](orchestra/dsp.py) uses Hann STFTs with 4096 samples and a 1024-sample hop. Pool the real cross product of D and C and the energy of D over both channels and all fit frames. Divide the two totals with ε = 10⁻¹² and clip to [0, 1]. M1 pools all bins. M2 splits at 125, 250, 500, 1000 and 2000 Hz and falls back to M1 for negligible energy. The six fitted coefficients are **1.000, 1.000, 0.420, 0.943, 1.000, 1.000**. Only the saved gains are needed for rendering.
5. [Evaluation](orchestra/evaluation.py) uses 100 ms stereo RMS blocks. Activity requires C ≥ −50 dBFS. Rest requires C ≤ −80 dBFS throughout a ±500 ms neighborhood, a complete guard interval and B ≥ −65 dBFS. Ignore intermediate blocks. Score actual reconstructed audio. The maximum float reconstruction error was 1.20 × 10⁻⁷ or less. FLAC pairs are checked again after quantization.

## Sources and reuse

See [audio credits and licensing](CREDITS.md) before reusing excerpts. The model and data remain separate downloads. This project covers offline section attenuation. It makes no claim to separate two individuals from a commercial recording.
