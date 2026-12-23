# Clarinet Section Attenuation in Orchestral Recordings

Can a small PyTorch network learn when and how strongly to subtract a frozen clarinet estimate?

**M3 changed less of the orchestra during rests than M1 in all 23 eligible Mozart excerpts.** Median active improvement remained close to M1 on both sets. On the worst additional passage, M3 increased squared error to 8.3 times that of the original (−9.20 dB improvement). These results support selective processing with a bypass option.

[Six-page report (PDF)](Report.pdf) · [Read online](Report.md) · [Listen to the comparisons](#listening-guide) · [Results by passage](results/metrics.csv) · [Reproduce the study](#reproduce-the-study)

## Run the Streamlit demo

Clone the repository and run these commands from its root with [uv](https://docs.astral.sh/uv/) installed.

```bash
uv sync --locked
uv run --locked streamlit run app.py
```

When reusing a Python environment that contains unrelated packages, add `--inexact` to `uv sync` to retain them.

Open [localhost:8501](http://localhost:8501). Select one of seven passages, compare treatments, then choose **M3 → Run M3 on this passage** to compute the gain map and download a fresh WAV. **Compare** shows both Mozart evaluations and validation. **Training** shows the learning curves and the report.

No source recordings or external separator weights are needed for this demo. It runs the included MLP on the released 16-bit mix and estimated section, undoing the playback gain first. The full study below runs X-UMX and scores the original floating-point estimates.

![Active error improvement on both Mozart sets](results/mozart.png)

## What the numbers mean

The Spheres supplies synchronized stereo stems. The two clarinets sum to **C**. All other instruments sum to the ideal accompaniment **B**. The model receives the reconstructed mix **X = B + C** and estimates the clarinet section **D**. All treatments use the same cached estimate.

| Mozart set | Treatment | Active dB ↑ | Worst dB ↑ | Rest % ↓ | B only % ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | M0 · untouched | 0 | 0 | 0 | 0 |
| Original | Full · subtract D | 1.370 | −2.57 | 5.67 | 7.99 |
| Original | M1 · uniform | 1.387 | −1.99 | 5.09 | 7.17 |
| Original | M2 · six bands | 1.349 | −1.32 | 4.16 | 6.92 |
| Original | M3 · neural | 1.384 | −1.49 | 4.27 | 6.57 |
| Additional | M0 · untouched | 0 | 0 | 0 | 0 |
| Additional | Full · subtract D | 1.438 | −11.28 | 7.54 | 9.37 |
| Additional | M1 · uniform | 1.469 | −10.37 | 6.77 | 8.41 |
| Additional | M2 · six bands | 1.502 | −6.15 | 7.07 | 7.52 |
| Additional | M3 · neural | 1.454 | −9.20 | 6.18 | 7.37 |

Values are medians except for worst active error improvement. The original 60 Mozart clips had 55 active and 18 rest cases. The [20 additional clips](check.csv) had 20 active and five rest cases. Each clip can contain both. The original benchmark had already been inspected before the extension. The additional passages come from the same recording and were fixed before training.

* **Active improvement** is `10 log10 ((sum |X − B|² + ε) / (sum |Y − B|² + ε))`. Positive values mean less error in the accompaniment Y. They do not measure clarinet attenuation directly.
* **Rest change** is `100 × RMS(Y − X) / RMS(X)` inside settled rests. **B-only change** runs the separator again with B alone and measures the same ratio against B over the whole clip. Lower is better. Missing regions have empty cells.
* **Paired outcomes** show M3 beat M1 on 17/55 original and 11/20 additional active passages. The median paired differences were −0.025 and +0.003 dB. M3 lowered background-only change in 48/60 and 17/20 clips respectively. A lower change alone can be achieved by subtracting less.

See [summary](results/summary.csv), [frozen gains](results/gains.json), [solo probes](results/solo_probes.csv) and [runtime](results/runtime.json). One recording project and one cross-work split limit how far these results generalize. No player preference or live performance outcome was measured.

## Trainable gain network

The [M3 implementation](orchestra/neural.py) takes 30 log-power, ratio and temporal features per frame. It fits a 30 → 32 → 16 → 6 MLP with two ReLU layers and six sigmoid gains. A normalized quadratic spectral objective trains the 1,622 parameters with an adjacent-frame penalty. Only the Tchaikovsky fit clips contribute gradients and feature normalization. Validation selected epoch 24 of 44. The two Mozart sets were evaluated after saving the [checkpoint](results/m3.pt).

![Training and validation loss at each epoch](results/training.png)

[Training configuration](results/training.json) · [Learning curves](results/history.csv) · [Design before training](PROTOCOL.md)

## Listening guide

Download the repository or open a file and choose **Download raw file**. All FLACs share a gain of 0.25, 48 kHz stereo and matching boundaries within each set. Disable automatic loudness normalization. Start with M0 and the ideal, then compare M1, M2 and M3. Listen to the removed track for instruments that should have stayed.

| Development passage | Why it is included | Matched audio |
| --- | --- | --- |
| Tchaikovsky 22:00–22:12 | Best M2 result on validation, +1.84 dB | [Original](samples/t1320/M0.flac) · [Ideal](samples/t1320/ideal.flac) · [M1](samples/t1320/M1.flac) · [M2](samples/t1320/M2.flac) · [M3](samples/t1320/M3.flac) · [Removed](samples/t1320/M2_removed.flac) |
| Tchaikovsky 16:00–16:12 | M1 increases error by 0.027 dB, M3 improves by 0.066 dB | [Original](samples/t0960/M0.flac) · [Ideal](samples/t0960/ideal.flac) · [M1](samples/t0960/M1.flac) · [M2](samples/t0960/M2.flac) · [M3](samples/t0960/M3.flac) · [Removed](samples/t0960/M1_removed.flac) |
| Tchaikovsky 13:30–13:42 | Worst validation rest change, 17.52% for M2 | [Original](samples/t0810/M0.flac) · [Ideal](samples/t0810/ideal.flac) · [M1](samples/t0810/M1.flac) · [M2](samples/t0810/M2.flac) · [M3](samples/t0810/M3.flac) · [Removed](samples/t0810/M2_removed.flac) |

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

See the [follow-up protocol](PROTOCOL.md) for the predeclared neural comparison and the new passage list.

* To audit just the published results, run `python verify_results.py` with NumPy, SciPy and SoundFile. For randomized copies of the published examples, run `python -m orchestra blind --samples samples` after installing all requirements. Compare files in `build/blind` before opening each folder's `metadata.json` answer key.
* `prepare.py` checks for local files first. A new setup downloads the [StereoMix archive](https://zenodo.org/records/17347681), the [SynthSOD woodwinds checkpoint](https://github.com/repertorium/SynthSOD-Baseline/releases/tag/pretrained-models) and the [Musopen FLAC](https://commons.wikimedia.org/wiki/File:Brahms_-_Symphony_No._2_in_D_major,_Op._73_-_I._Allegro_non_troppo_(Musopen_Symphony).flac). Allow roughly 3 GB of downloads and 11 GB of free disk space with full renders. Use `python prepare.py model spheres` for the quantitative experiment alone.
* Manual setup also works. Extract the StereoMix ZIP under `datasets/the_spheres/stereo_mix/`. The two work directories should be under `TheSpheresDataset-StereoMix/TheSpheres_data/`. Use `--data PATH` to point at another `TheSpheres_data` directory. Save `exp/train_xumx_synthsod_woodwinds/best_model.pth` as `models/woodwinds.pth` and the named recording as `datasets/brahms.flac`.
* New runs write to `build/`. Omit `--audio build/audio` to skip full-resolution renders. With that flag each validation and test folder contains `section.wav`, a metadata record, and per-method `audience_minus.wav` and `removed.wav`. Float WAVs retain the unscaled stem sum and may exceed full scale. Use the level-matched FLACs for playback.
* The study command fits M1 and M2 and retrains M3 before scoring. The cache includes an input digest, checkpoint identity and inference settings. On cache hits inference time is blank. Supply a fresh `--cache` directory for timings. To regenerate the optional figure, run `uv run --locked python plot_results.py`.

## Protocol

1. [The manifest](manifest.csv) fixes 12-second excerpts every 30 seconds. Tchaikovsky's *Romeo and Juliet* supplies 26 fit clips (0–762 s) and 18 validation clips (810–1332 s). Mozart supplies 60 test clips (0–1782 s). Each range includes gaps. No context crosses a clip boundary. Only validation supplies reference listening examples.
2. Check [the 47 source files](results/inputs.csv) for the expected instrument roster, sample rate and channels. Sum stems at their original gain. The two early-ending percussion files are zero-padded at the tail. Never normalize individual stems.
3. The [inference adapter](orchestra/separator.py) loads the published woodwind parameters with a pinned SHA-256. It scales the input by 0.25, resamples to 44.1 kHz and computes the X-UMX clarinet mask from the channel-mean magnitude. The same mask multiplies both complex channels. Six-second windows overlap by one second with complementary fades. Centered transforms, zero-phase resampling, exact length cropping and inverse scaling restore the 48 kHz sample clock. There is no Wiener refinement. An impulse test checks for lag and channel leakage across a join.
4. [Calibration](orchestra/dsp.py) uses Hann STFTs with 4096 samples and a 1024-sample hop. Pool the real cross product of D and C and the energy of D over both channels and all fit frames. Divide the two totals with ε = 10⁻¹² and clip to [0, 1]. M1 pools all bins. M2 splits at 125, 250, 500, 1000 and 2000 Hz and falls back to M1 for negligible energy. The six fitted coefficients are **1.000, 1.000, 0.420, 0.943, 1.000, 1.000**. Static methods use saved gains. M3 uses its saved weights and feature statistics.
5. [Evaluation](orchestra/evaluation.py) uses 100 ms stereo RMS blocks. Activity requires C ≥ −50 dBFS. Rest requires C ≤ −80 dBFS throughout a ±500 ms neighborhood, a complete guard interval and B ≥ −65 dBFS. Ignore intermediate blocks. Score actual reconstructed audio. The maximum float reconstruction error was 1.20 × 10⁻⁷ or less. FLAC pairs are checked again after quantization.

## Sources and reuse

See [audio credits and licensing](CREDITS.md) before reusing excerpts. The model and data remain separate downloads. Codex assisted with implementation, testing, analysis and writing. The [initial baseline](https://github.com/Richard-ljm/Virtual-Orchestra/tree/9f7731d) was recorded in one commit. The [extension protocol](PROTOCOL.md) documents the follow-up design. This project covers offline section attenuation. It makes no claim to separate two individuals from a commercial recording.
