# Clarinet section attenuation in orchestral recordings

Can a small neural network learn when and how much of an estimated clarinet section to subtract?

### Abstract

A clarinetist practicing with an orchestral recording needs the other players to remain audible. The challenge is that a separated clarinet track can contain neighboring instruments. Subtracting every sound in that track may remove cues the player needs.

This study freezes a SynthSOD woodwind separator and compares five renderings of each excerpt, including a trained neural gain controller. Stereo stems supply an ideal backing track. The experiment measures error during clarinet activity, changes during rests and damage when the input contains only the other players.

The neural controller reduced changes in every measured Mozart rest relative to a fitted uniform gain. Its median active error improvement was similar. In one new passage it increased error more than eightfold relative to the original mix. Preserving rests and reliably removing active clarinets remain distinct goals.

### Research hypothesis

When the estimate contains mostly other instruments, its power relative to the mixture and its changes over time may give the controller a reason to subtract less. The test is whether this protects rests while keeping the active passages closer to the ideal backing track than a single fitted gain.

### Data and planned comparisons

The Spheres dataset [1] supplies 48 kHz stereo stems from the Colibrì Ensemble. The 33 parts in Tchaikovsky’s Romeo and Juliet and 14 parts in Mozart’s Symphony No. 40 each include two separate clarinets. Each 12-second excerpt keeps the recorded channel balance and a shared sample clock.

| Partition | Work | Clips | Audio | Purpose |
| --- | --- | --- | --- | --- |
| Fit | Tchaikovsky | 26 | 312 s | Estimate parameters |
| Validation | Tchaikovsky | 18 | 216 s | Select the epoch |
| Benchmark | Mozart | 60 | 720 s | Revisit prior results |
| Additional check | Mozart | 20 | 240 s | Score new excerpts |

The original grid samples every 30 seconds. The last fitting clip ends at 762 s and validation begins at 810 s. Each clip is processed independently. The earlier analysis had already exposed the original Mozart scores. A follow-up protocol fixed the M3 design and the extra starts at 15 + 90i seconds, i = 0 to 19, before neural training.

Every extra excerpt has at least three seconds of separation from the original grid. The same recording, ensemble and repeated musical material limit claims of independence.

## One section estimate, five treatments

### What counts as the right answer?

Let C be the sum of both clarinet parts and B the sum of all other parts. The reconstructed mixture X is exactly additive up to floating-point precision. The requested output Y should match B. Removing a doubled melody from the strings would therefore increase the error even if the clarinet part plays the same notes.

`X = B + C                       Y = X − R                       Y − B = C − R`

R is the signal removed by a treatment. Evaluating R against C and Y against B would count the same error twice. The difference audio is retained for inspection. Original stem gains are preserved, and two short percussion files receive silent tails where needed.

### Frozen separator

The published SynthSOD woodwind X-UMX [2, 3] uses four instrument encoders and three-layer bidirectional LSTMs. The first bridge averages encoded features. The second combines recurrent outputs and skip features. The inference adapter runs only the clarinet decoder after the shared bridges.

The adapter multiplies X by 0.25, resamples to 44.1 kHz and feeds the mean stereo magnitude into the network. A shared mask scales both complex channels, retaining their phase. Six-second windows overlap by one second with complementary fades. Centered transforms and inverse resampling restore the original sample count and gain. The cached estimate D is common to all subtraction methods.

### Ablations

| Method | Removed signal | What the comparison tests |
| --- | --- | --- |
| M0 | Silence | Unprocessed reference error |
| Full | D | Direct unit subtraction |
| M1 | One fitted scalar times D | Value of global calibration |
| M2 | Six fixed band gains | Frequency dependence |
| M3 | Six gains per frame | Time-varying neural control |

At 48 kHz, calibration uses a 4,096-sample Hann window and a 1,024-sample hop. The band boundaries are 125, 250, 500, 1,000 and 2,000 Hz. M1 pools all bins. M2 pools each band over fitting clips, time and both channels.

$$
a = \operatorname{clip}\!\left(\frac{\operatorname{Re}\!\left(\sum_i\; \overline{D}_{i}\,C_i\right)}{\sum_i\; |D_i|^2 + 10^{-12}},\,0,\,1\right)
$$

M1 fitted 0.8972. M2 fitted 1.000, 1.000, 0.420, 0.943, 1.000 and 1.000 from low to high. These are fractions of the estimate to subtract. They do not describe clarinet purity.

## A neural controller for six frequency bands

M3 predicts how strongly to subtract the frozen estimate in each frame. The model sees only features computed from X and D. It cannot invent a missing harmonic or assign a shared note to one player.

### Features and architecture

For each band, sum squared complex magnitudes over frequency bins and both channels. Take the natural logarithm of each power plus 10⁻¹². Stack mixture log power, estimate log power, their log ratio (estimate minus mixture), and first differences of both log powers. Reset differences at each clip boundary. Fit the feature means and standard deviations on the 26 fitting clips alone.

`30 inputs    →    32 ReLU    →    16 ReLU    →    6 sigmoid gains`

The three linear layers contain 1,622 trainable parameters including biases. Gains are bounded between zero and one. Every bin in a band shares a gain across both channels. The short-time Fourier transform advances about every 21.3 ms.

### Loss and checkpoint selection

The objective averages the spectral error energy |C − aD|² divided by mixture spectral energy within each clip. A penalty of 0.01 times the mean squared change between neighboring gains discourages abrupt jumps. The trainer stores |C|², Re(conj(D) C) and |D|² per frame and band. Expanding the square gives exactly the same objective and avoids storing complex spectra during backpropagation.

Full-batch Adam used a learning rate of 0.003, a fixed seed of 73 and a limit of 150 epochs. After 20 epochs without improvement, training stopped at epoch 44. The lowest validation objective, 0.057431 at epoch 24, determined the saved weights. Both Mozart evaluations followed checkpoint selection.

![Figure 1. Post-update objectives use different vertical scales. Fitting loss continued to fall after validation stopped improving. Only the selected checkpoint enters the results.](results/training.png)

Figure 1. Post-update objectives use different vertical scales. Fitting loss continued to fall after validation stopped improving. Only the selected checkpoint enters the results.

The objective is a normalized spectral loss. Its values cannot be compared directly with the waveform error improvements in dB on the next page.

## Active error and rest protection

A positive score means less error against the ideal backing track than M0 during clarinet activity. This measure cannot establish how loud the remaining clarinet is.

$$
\mathrm{Active\ improvement\ (dB)} = 10\,\log_{10}\!\left[\frac{\sum_i\; |X_i - B_i|^2 + \varepsilon}{\sum_i\; |Y_i - B_i|^2 + \varepsilon}\right]
$$

Activity requires a 100 ms block of C at or above −50 dBFS RMS. A rest requires C at or below −80 dBFS across a ±500 ms guard and B at or above −65 dBFS. Intermediate blocks are omitted. Rest change is 100 × RMS(Y − X) / RMS(X). The B-only probe runs the separator again on B and measures change relative to B over the whole clip.

### Mozart Symphony No. 40

| Set | Method | Active dB | Worst dB | Rest % | B only % | Improved |
| --- | --- | --- | --- | --- | --- | --- |
| Original | M0 | 0.000 | 0.00 | 0.00 | 0.00 | 0 / 55 |
| Original | Full | 1.370 | −2.57 | 5.67 | 7.99 | 50 / 55 |
| Original | M1 | 1.387 | −1.99 | 5.09 | 7.17 | 50 / 55 |
| Original | M2 | 1.349 | −1.32 | 4.16 | 6.92 | 50 / 55 |
| Original | M3 | 1.384 | −1.49 | 4.27 | 6.57 | 50 / 55 |
| Additional | M0 | 0.000 | 0.00 | 0.00 | 0.00 | 0 / 20 |
| Additional | Full | 1.438 | −11.28 | 7.54 | 9.37 | 18 / 20 |
| Additional | M1 | 1.469 | −10.37 | 6.77 | 8.41 | 19 / 20 |
| Additional | M2 | 1.502 | −6.15 | 7.07 | 7.52 | 18 / 20 |
| Additional | M3 | 1.454 | −9.20 | 6.18 | 7.37 | 18 / 20 |

Table 1. Medians across eligible passages except for the worst active value and count of improvements over M0. The original and additional sets have 18 and 5 rest cases, and 60 and 20 B-only cases. Scores use ε = 10⁻¹².

![Figure 2. Each rank compares the same clip. All three calibrated methods fail on the lowest-ranked new clip.](results/mozart.png)

Figure 2. Each rank compares the same clip. All three calibrated methods fail on the lowest-ranked new clip.

## What the medians leave out

### Active passages and rests favor different choices

M3 improved on M1 in 17 of 55 active benchmark clips and 11 of 20 additional clips. The paired median M3 minus M1 difference was −0.025 dB on the original grid and +0.003 dB on the extra grid. The evidence for a general active advantage is weak.

During rests, M3 changed less of the input than M1 in all 18 original and all five additional passages. The median paired reductions were 0.64 and 0.63 percentage points. On background alone, M3 reduced change in 48 of 60 original and 17 of 20 additional cases. Less subtraction can account for part of this pattern. Setting all gains to zero would preserve every rest but remove no clarinet.

### Two contrasting cases

At 10:00 in Mozart, M3 gained 7.21 dB and full subtraction gained 7.54 dB. The raw estimate was useful here. At 19:45 in the additional set, only 2.4 seconds qualified as active. Error energy rose from 24.87 for the unprocessed input to 206.83 under M3, about 8.3 times as large. The −9.20 dB result is worse than M2 at −6.15 dB. On the same passage the M3 background-only change reached 17.90%. The small baseline error magnifies the ratio, and the background probe independently signals risk.

### A listening guide to the validation set

| Tchaikovsky | M1 dB | M2 dB | M3 dB | What to compare |
| --- | --- | --- | --- | --- |
| 22:00 | 1.801 | 1.838 | 1.772 | Original and ideal backing |
| 16:00 | −0.027 | 0.194 | 0.066 | M1 and M3 differences |
| 13:30 | 1.412 | 1.184 | 1.258 | Rest damage in removed audio |

These are active improvements. The three listening excerpts were chosen during the earlier static study. They illustrate one favorable case and two risks, without estimating average performance.

### Which sounds might be lost?

In separate tests on isolated non-clarinet stems, M3 lowered the level of first oboe by 2.81 dB in the 13:30 Tchaikovsky excerpt and piccolo by 3.24 dB in the 16:00 excerpt. These are sensitivity tests. A nonlinear separator can behave differently in an ensemble, so these numbers cannot assign a specific loss to each player in the mix.

### A score-guided listening check

The Musopen Brahms Second Symphony [4] supplies a different stereo recording without stems. Chroma alignment and spectral checks suggest no exposition repeat and an A4 near 443 Hz. The local score groups both A clarinets on P3. Inspect bars 167–173 for separate lines and 413–416 for a viola doubling A4. The long rest links bar 463 beat 2 and bar 499 beat 3.

The M2 gate allows 600 ms for decay, fades out over 400 ms and finishes fading in 250 ms before re-entry. In the two protected interiors, RMS change fell from 0.55% and 1.70% to zero by design. The exact bypass is verified. Attack quality and player preference still require listening.

## What should carry into a practice tool?

Keep the uniform gain as a transparent baseline. Use M3 as a candidate when avoiding changes to other instruments matters most, and bypass processing during verified long rests. All subtraction methods can fail in the same passage. A practice tool should offer the original audio at those points.

### Limits and next experiment

A scalar per band cannot distinguish two instruments occupying the same time-frequency region. The network can only scale the available estimate. It has no part identity, explicit pitch information or score input. This study tests whole-section attenuation. Replacing the first clarinet while retaining the second is a separate problem.

These results describe one seed, one recording project and two musical works with ground truth. The new Mozart excerpts reduce passage reuse but share players and acoustics. No statistical independence or listener preference is assumed. A useful next test would compare a score-conditioned estimator on another ensemble, then ask players to rate entries, tone and balance in randomized play-alongs.

### Computing cost and checks

On Windows with Python 3.13.3, PyTorch 2.9.1 CPU and four threads, the common separator took a median 31.1 ms per second of audio on the original Mozart grid. Rendering added 0.22 ms for M1, 8.23 ms for M2 or 15.58 ms for M3. The timings exclude disk access, scoring and the second background run. Bidirectional context precludes a claim of live streaming.

Across 490 scored method and clip combinations, the maximum floating-point reconstruction error was below 1.20 × 10⁻⁷. The test suite also compares the compact training loss to complex residuals, checks the split and verifies the saved network. The Streamlit demo runs the MLP on bundled listening files. Its 16-bit inputs introduce small rounding differences from the benchmark.

### Reproduction and assistance

Run uv sync --locked and uv run --locked streamlit run app.py from a checkout. The README covers both full retraining and offline result checks. Codex assisted with implementation, analysis, tests and writing. No human listening judgments were collected.

### References and project files

[[1] Garcia-Martinez et al.  /  The Spheres Dataset, StereoMix, CC BY-SA 4.0](https://doi.org/10.5281/zenodo.17347681)

[[2] Garcia-Martinez et al.  /  SynthSOD baseline and pretrained woodwinds](https://github.com/repertorium/SynthSOD-Baseline)

[[3] Sawata et al.  /  Bridging networks for music separation, ICASSP 2021](https://arxiv.org/abs/2010.04228)

[[4] Musopen Symphony  /  Brahms, Symphony No. 2, movement I](https://commons.wikimedia.org/wiki/File:Brahms_-_Symphony_No._2_in_D_major%2C_Op._73_-_I._Allegro_non_troppo_%28Musopen_Symphony%29.flac)

[Project repository  /  Code, data manifests, results and audio credits](https://github.com/Richard-ljm/Virtual-Orchestra)
