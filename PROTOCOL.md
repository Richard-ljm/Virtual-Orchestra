# Extension protocol frozen before M3 training

The first experiment at commit 9f7731d already exposed Mozart summary and passage scores. That work motivated this follow-up. The original 60 Mozart clips remain a **reused benchmark**. No Mozart data will enter training, normalization, early stopping or hyperparameter selection.

## Question and decision rule

Can a frame-dependent nonlinear calibration of the same estimate improve on M1 while limiting changes to the remaining orchestra? Report paired M3 minus M1 active error improvements (positive favors M3), the median and worst case for each method, and RMS changes on settled rests and on B-only inputs. Include M0, unit subtraction, M1 and M2. A higher active median alone cannot justify a practice recommendation. Report losses as well as wins.

## Fixed design

- Retain the original 26 fitting and 18 validation excerpts from Tchaikovsky. Use only fit frames to standardize input features. Keep the original validation listening selections t0810, t0960 and t1320.
- Add 20 previously unscored Mozart excerpts starting at 15 + 90i seconds for i = 0 through 19. Each lasts 12 seconds and lies in a gap between earlier excerpts, with a three-second margin on either side. Process clips independently. Report this check separately. The performance, venue and possible repeated themes are shared.
- Freeze X-UMX. For each stereo STFT frame use six bands of log mixture power, log estimated power, log ratios and first differences of both log powers. Predict six bounded gains with a 30–32–16–6 MLP, ReLU hidden layers and a sigmoid output.
- Minimize stereo spectral error divided by each clip's mixture energy, averaged across clips, plus 0.01 times the mean squared adjacent-frame gain change. Use Adam at 0.003, seed 73, full batches, 150 epochs at most and patience 20. Retain the lowest validation objective. Freeze the checkpoint before either Mozart evaluation.
- Evaluate the reconstructed waveform with the existing block masks and sample clock. Preserve the earlier rest gate as an independent M2 listening comparison on Brahms. No listening preference is inferred from objective scores.
