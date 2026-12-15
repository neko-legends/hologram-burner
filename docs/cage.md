# Why the Compass cubes can look like cages

**An angle-independent cue survives the software encoder in all four quarters.** This is consistent with the [reported bars](blu-ray.md#the-cage-on-all-four-cubes), not an identification of their optical cause. The [mirror trial](mirror.md) strongly reduces this cue in a matched Q1 comparison but **does not clear the encoded directional screen** for a range of response assumptions. No physical change or new recording.

## A test with no viewer

Historical Compass 02, design `7134669`, master `fa91cb40…ff62018`, plate manifest `98090a01…267d50`. Use each local `aCb` box, east-oriented, all 11,942 tile centers. Each tile has four apertures of 144 × 537 samples. The original first three apertures correspond to three viewpoints; the fourth is always shuffled noise. An active aperture is a periodic grating, otherwise noise. Every aperture contains exactly 38,664 HIGH samples.

In the archived masks, count changes between neighboring labels within each track (omit padding and wrap). The active mean is 2.559%, maximum 4.645%; shuffled mean 49.999%, minimum 49.211%. Calling <25% active reproduces **all 47,768 aperture memberships**, 7,638 active. Add the first three decisions at each site and the cage appears. These are mask labels, not physical transitions. Changing the HIGH/LOW source pair does not change this shared upstream defect.

## Does this cue survive the recording code?

These are separate offline measurements, not outputs of `quartet.mirror`. Use the [pinned reference](../tools/reference/README.md) on the archived raw **user data**, not on an array of desired strokes. Standard `BluRayRecordingUnitEncoder.Encode`, base PSN `0x100000 + 32*rub`, no Guard3, reference DC decisions. A batch front end to the same `Probe.dll` matched the original adapter on frames 0, 290, 495 of RUB 155831. Check interior `levels[n] XOR levels[n−1] == transitions[n]` on every retained strip. No firmware or recording-layer equivalence assumed.

- For tile `j` of `N` at band `b`, sample tracks `t = 11,35,…,563`. Use `s = Plate.arc(Grid.turn(b) + t + (j+0.5)/N)` in T; take 2,560 cells starting at `floor(s mod 962136) − 1280`. Omit strips not wholly inside `[2760, 2760+496×1932)`. Retain 4–6 strips per aperture: **284,630 strips in 7,069 RUBs** total.
- Primary statistic: mean-subtract one NRZI level strip, take the real FFT, divide by 2,560, sum twice the squared magnitudes of positive bins 1–256 inclusive (through 0.1 cycles/T). Average strips per aperture, then the four apertures equally. No phase, angle or direction input. Compare tiles containing **any** of the three wireframe strokes with tiles containing none. Determine polarity on even bands only; evaluate on odd bands. The AUC is the fraction of stroke–blank pairs ranked correctly, counting ties as half. Roughly 0.5 is uninformative; this is not a percentage of visible bars. Neighboring sites and recording units are correlated.

| quarter | tiles | odd-band strokes / blanks | stroke minus blank, raw power | held AUC | mean level alone, held AUC |
|---|---:|---:|---:|---:|---:|
| Q1 | 2985 | 714 / 778 | +0.0070931 | .9497 | .5059 |
| Q2 | 2989 | 721 / 776 | +0.0093668 | .9829 | .5041 |
| Q3 | 2983 | 717 / 775 | +0.0058360 | .9312 | .4947 |
| Q4 | 2985 | 723 / 772 | −0.0028564 | .9718 | .4843 |
| mirror Q1 | 2985 | 714 / 778 | −0.0001386 | .4694 | .4931 |

Q4 is near-null for the [earlier transition-tone test](compass-channel.md), **not** for static texture. Its power difference reverses sign. The handheld clip is not a matched test of which encoding works best.

## Paired Q1 change

At the same 71,115 retained strip locations in Q1, substitute only the east cube in memory, using `quartet.mirror.tile` with actual memberships, then recompute the [compensated user data](parity.md) and run the same software encoder. Keep the Q1 code pair and all addresses fixed. Recreating the *original* data at all 2,706 RUBs used by this comparison and the denser chord below matched the archived user units byte for byte. No new master was assembled.

The **absolute class gap** in the primary statistic falls by 98.05%. It also falls by 97.95% in level AC through 0.02/T (bins 1–52, i.e. through 0.0203125/T) and by 95.23% in transition fraction. This is a change of static texture contrast in software, **not** a 98% improvement in holography. The method preserves within-row statistics under reversal, but changes the carrier geometry too. Other cues could remain. Diagonal patterns are still visible in a contrast stretch.

## Does a view actually win in the model?

Take all 57 Q1 cube sites in band 82, sampling **all** track rows, same guard rule (32,605 paired strips). There are 25 empty tiles and 4, 10, 6 unique to views `a`, `C`, `b`; do not use the 12 shared tiles for the exclusive comparison. At each eye compare mean power of its unique strokes to the largest of: empty there, either other singleton there, and those same unique strokes at either other eye. Require ≥3× on **every** view both coherently and with assumed 1 µm RMS tangential slip. This is a diagnostic contrast requirement, not a calibrated visibility threshold.

Use 4,096 paired 5D scrambled Sobol samples (seed 28442), uniform 400–700 nm and uniform disks (source 3 mm, pupil 4 mm), original source for original layout, +8 mm Y for the mirror design, original eye positions. Compute curved Fourier amplitudes on the retained strips, removing aperture means and dividing by retained cell count per aperture. Use cell centers for mask and levels, entering boundary for edges (half-T tangential phase correction), per-track center offset from spiral arc and mean-radius sag within a tile. Average powers over the four apertures and rays; [mix independent and coherent row powers per ray](mirror.md) for the slip screen. Compare levels `L`, unsigned transitions `E`, and `L + αE` as **field amplitudes**, including their cross term. This model uses one scalar per channel cell, not actual mark shapes or measured material coefficients.

| model | original coherent a/C/b | mirror coherent a/C/b | original 1 µm a/C/b | mirror 1 µm a/C/b |
|---|---|---|---|---|
| mask | 37.8 / 51.8 / 53.5 | 116.8 / 129.7 / 149.2 | 25.9 / 52.6 / 34.5 | 10.47 / 8.30 / 5.50 |
| E only | 14.6 / 19.9 / 19.0 | 17.3 / 18.7 / 21.6 | 12.1 / 19.9 / 16.0 | 7.43 / 5.94 / 3.96 |
| L only | .88 / .22 / .85 | .89 / .97 / .98 | .88 / .22 / .85 | .89 / .98 / .98 |
| L + 0.5E | 2.55 / 2.79 / 2.97 | 3.49 / 3.62 / 3.90 | 2.39 / 2.80 / 2.80 | 2.73 / 2.38 / 1.83 |
| L + E | 5.84 / 7.71 / 7.28 | 8.09 / 8.51 / 9.24 | 5.36 / 7.74 / 6.76 | 4.87 / 4.00 / 2.80 |

The mirror result is **more sensitive** to track slip. At 3 µm its edge-only ratios are 2.19 / 1.07 / .55; for independent rows .75 / .99 / .54. Neither assumption is a measurement of this disc.

Supplementary check: for the six mirror `b`-only sites at 1 µm, the target power minus three times the power seen at center, scaled by one million, is bounded above by `−0.45821 + 0.02638 |α| + 0.35204 |α|²` (use the magnitude of the complex cross coefficient). It stays negative even allowing arbitrary phase for a **constant** `|α| ≤ 1`. The first 2,048 rays give the same sign. The unit disk is an illustrative coefficient range, **not** a material bound. Reweighting the same rays with a Gaussian centered at 556 nm, σ=45 nm, removes this exclusion: the three 1 µm ratios at α=+0.5 become 5.52 / 4.47 / 3.19. Neither spectrum is calibrated. These finite samples cannot establish a physical limit, let alone predict a successful recording.

**Next discriminator:** measure a known grating against a matched control with controlled source spectrum and angle. A static outline, a clean blank or a mask-only pass does not establish directional transfer. Keep the requirement for independent horizontal and vertical selection and relative motion against a fixed reference before artwork.
