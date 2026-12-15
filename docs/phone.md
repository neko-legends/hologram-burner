# Compass 02: a one-phone check on the existing disc

**Worth a controlled scan, not a prediction of visible success.** The packed masks separate both pairs at ±8 and ±9 mm with coherent tracks and with the assumed 1 µm error. With independent tracks **neither switches**, even though the radial coupon and stroke-to-blank contrast survive. A null photograph doesn't distinguish these cases.

## What to try with Compass 02

1. Put the **existing** disc flat, recorded side up. Rotate the quarter you're checking to the right, so its fixed L and ↑ read upright. Use the [locator](compass.md#reading-key-and-dimensions); the simulated quarter has one pip. Right and up mean directions **on the disc** as viewed from above, not motion of the image in the preview. Don't turn the disc during a scan.
2. Use a single rear camera that focuses here and continuous torch/video light in a dim room. Identify the actual active lens (watch for automatic macro/lens changes), measure its center-to-light separation and note the orientation. Keep the back parallel, lens and light about **18.7 cm above the surface**. Line up the **midpoint between them** over the hole, not the phone center, lens or symbol. With a 15 mm baseline, centering the lens instead misses by almost a full stop. A ruler and sliding support beat freehand rocking.
3. Lock focus and exposure, avoid clipped glare and keep the registration marks in frame. The equal-height mirror spot tracks the midpoint, near the hub; flare can still swamp the signal. Record slow straight passes out and back through center, first horizontally, then vertically. Translate the **whole phone**, don't pivot it to aim at the letters. Register frames to the rings and fixed marks, not the screen. Include **center and ±8 mm on each axis at minimum**. Aim for ≤0.5 mm centering error and sample at most 1 mm apart through ±7–10 mm on both sides (slow video with a scale works). Compare matched ±8 and ±9 stops; ±10 alone misses the arrow screen. Repeat the same stops in reverse; don't pick unrelated bright frames.
4. At **left vs right** compare the L foot vs R bowl and leg in the upper switch at (36,19) mm. At **up vs down** compare arrow ends at (41,−5). Demand repeatable reversal of the exclusive strokes on their own axis, not the common stem, motion of the whole frame, rainbow or general dimming. Fixed L and ↑ between the switches should stay put; compare nearby blank patches too. Fixed HIGH and LOW are constants, both zero in this DC-removed model, not predicted black on the disc. [Both shapes together](blu-ray.md#compass-02-physical-result) can be static texture, despite equal mask duty.
5. For a simpler carrier check find G just above the rightward radius (+3.5°), S next counterclockwise (+10.5°), near 29.5 and 52.5 mm radius. Compare center to vertical displacement. Pure along-track T coupons require zero radial q, incompatible with the strongly inward sum near this geometry; **don't expect T flashes here**. Log a null or glare-obscured result as such. Even a switch isn't depth or a reason to make a new disc.

## Screen fixed before replay

Use every historical east switch probe (four per membership) and both G/S pairs. Compare means, not selected maxima. At **each** intended position require exclusive mean ≥100 ×10⁻⁶ and ≥10× each of panel blank there, opposite exclusive there, and same exclusive at any other sampled cardinal position or center in that five-view set. For 1 µm RMS track slip require ≥50 ×10⁻⁶ and ≥3× instead. Independent rows are a negative control, scored against the latter bar. All four must pass for two-axis transfer in that model. Also show half-sample coherent scores. These are engineering screens adapted from [the blank study](stealth.md), not visibility thresholds. A G check is separate: centered G ≥10× S in each ring and ≥10× that G at both vertical stops (horizontal motion can spectrally retune a radial order). Neither G nor a shared stroke nor a one-axis pass substitutes for the switches.

Exact on-axis match at 41 mm radius rounded to 187 mm and first-order travel rounded to 8 mm, 15 mm horizontal baseline, 3 mm light and 3 mm pupil is primary. Compare original geometry, linear solution, coincident points, finite disks with zero baseline, vertical 15 and horizontal 30 mm, 2/2 and 5/5 mm disks, heights ±10 mm, centering errors ±0.5, ±1 and ±2 mm on each axis separately and integer travel 6–12 mm. Keep failures; no search for new mask parameters.

## Why 18.7 cm, not the phone's distance to a letter?

Use mm and the [Compass data-side frame](compass.md). At tile P=(x,y,0), let r=|P|, R=P/r, T=(−y,x,0)/r. For source S and entrance pupil E set `d=unit(S−P)+unit(E−P)`, `q=(T·d,R·d)` and `f=q/λ` (cycles/µm for λ in µm). Exchanging endpoints leaves q invariant. For a phone midpoint M and baseline B use `S=(M−B/2,Z)`, `E=(M+B/2,Z)`. Moving only the camera is **not** the experiment.

To first order in transverse distance/height, the in-plane sum is `2(M−Pxy)/Z`, independent of B. Match coefficients to the design `−Pxy/H+(A−Pxy)/D`, H=109.6843, D=530, A the eye offset. Thus `Z=2/(1/H+1/D)=181.7543`, `M=ZA/(2D)` or ±7.951 mm for ±5°. But r/H isn't small. For coincident centered endpoints the exact radial magnitude is `2r/√(r²+Z²)`. Equate to `Q=r/√(r²+H²)+r/√(r²+D²)` to get `Z=r√((2/Q)²−1)`: 184.78, 187.49 and 190.91 mm at r=29.5, 41 and 52.5. The middle value targets the switches; **no one exact height**. With the nominal baseline and travel, center-ray q at the L box center looking from L is (0.03834,−0.49411) vs design (0.04033,−0.50019); at the arrow box from U (0.08280,−0.43967) vs (0.08619,−0.44026). These errors can matter in narrow orders. The simulation uses exact directions for every ray, not this expansion.

## Sparse results

Nominal phone, coherent, flat spectrum. Mean power ×10⁶, **not brightness**. Each switch row averages four sites; coupons one per ring per type. Shared strokes respond at both stops; center is not a clean letter view.

| membership | C | L | R | U | D |
|---|---:|---:|---:|---:|---:|
| LR blank | 3.28 | 3.30 | 3.08 | 3.22 | 3.25 |
| L only | 1.41 | 747.82 | 0.41 | 0.38 | 0.20 |
| R only | 1.90 | 0.49 | 1028.40 | 0.28 | 1.18 |
| LR shared | 1.37 | 358.14 | 525.01 | 0.61 | 3.55 |
| UD blank | 3.21 | 3.12 | 3.13 | 3.23 | 3.32 |
| U only | 0.39 | 0.58 | 0.34 | 793.14 | 0.23 |
| D only | 0.41 | 0.46 | 0.62 | 0.28 | 738.67 |
| UD shared | 0.34 | 0.50 | 0.38 | 393.06 | 367.00 |
| inner G | 1281.06 | 1187.79 | 335.70 | 0.46 | 0.52 |
| inner S | 3.68 | 3.22 | 3.22 | 3.10 | 3.29 |
| outer G | 838.14 | 574.21 | 301.06 | 0.32 | 0.37 |
| outer S | 3.17 | 3.27 | 3.18 | 3.24 | 3.32 |

Phone target divided by **blank there / competing stroke there / same stroke at opposite stop**, ratios of means before rounding. Powers ×10⁶. The original design coherent targets in L R U D order were 562.30, 755.94, 616.60, 712.90. Different angular averaging can raise a sampled value; no gain or throughput inference.

| target | coherent ratios | σ=1 power | σ=1 ratios | independent power | independent ratios |
|---|---|---:|---|---:|---|
| L | 227 / 1522 / 1832 | 656.68 | 200 / 45.25 / 51.60 | 87.75 | 27.18 / 1.16 / 0.98 |
| R | 334 / 2519 / 2094 | 849.80 | 273 / 66.77 / 58.56 | 80.89 | 25.09 / 0.90 / 1.07 |
| U | 246 / 2839 / 3378 | 331.30 | 102 / 13.25 / 13.52 | 40.58 | 12.47 / 0.99 / 1.02 |
| D | 223 / 3146 / 2644 | 311.79 | 95 / 12.73 / 12.47 | 39.24 | 12.06 / 0.99 / 0.96 |

Inner/outer coherent G:S at center = 348/265, on U = 0.149/0.098 and D = 0.158/0.112. Both pass the coupon screen even for independent tracks (center 88/92), so a successful G check alone is **not** evidence for track registration. Horizontal G can stay strong, unlike the vertical null.

### Sensitivity, not a fitted tolerance

One change at a time. All four pass coherent and σ=1 for these setups; entries give the **weakest** target mean ×10⁶ in each mode. Independent fails all four in every tested setup.

| setup | coherent | σ=1 |
|---|---:|---:|
| nominal | 738.7 | 311.8 |
| linear Z and travel | 629.7 | 269.1 |
| coincident points | 233.7 | 119.2 |
| concentric 3 mm disks | 706.0 | 299.0 |
| baseline vertical 15 mm | 721.1 | 304.9 |
| baseline horizontal 30 mm | 686.6 | 306.4 |
| diameters 2 / 5 mm (both changed together) | 849.7 / 477.9 | 354.4 / 210.9 |
| height 177 / 197 mm | 709.4 / 697.7 | 297.9 / 294.3 |

Passing exclusives by symmetric travel or common center error, same other parameters as nominal. Dash means failed. Each travel defines a new five-position test, not an extra wrong view in the nominal screen.

| mm | coherent | σ=1 |
|---|---|---|
| travel 6, 7, 8, 9, 10, 11, 12 | L, LR, LRUD, LRUD, LR, L, – | L, LR, LRUD, LRUD, LR, L, L |
| x −2, −1, −0.5, +0.5, +1, +2 | LUD, LRUD, LRUD, LRUD, LRUD, LRUD | all four at each |
| y −2, −1, −0.5, +0.5, +1, +2 | –, LRD, LRUD, LRUD, LRU, – | –, LRD, LRUD, LRUD, LRU, – |

At ±10 mm travel the weakest coherent target falls to 25.2 ×10⁻⁶. A common 2 mm vertical miscentering in either direction leaves the weakest at 5.2 ×10⁻⁶. These discrete tests motivate the scanning precision above, not a guarantee between stops or for combined errors. First 2048 rays give the same coherent pass sets but nominal targets 683.62, 1037.22, 794.64, 829.57 ×10⁻⁶ (up to 12.31% difference from 4096, D); the four D sites at 4096 span 695.51–784.25. No convergence bound, confidence interval or coverage of other quarters, phones or source pairs.

## Reproduce offline

```sh
D=/mnt/scratch/kai-print-1214
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest -q test_phone.py test_compass.py
"$py" -m quartet.phone "$D"
```

From repo root, one writer. Pinned SHA-256 for `compass02/measured/summary.json` and `compass/replay/replay.json`, the latter pins `probes.npy`. Check all 104 coordinates, layouts and packed arrays against the grid and `compass02/plate/band-*.npy` slices, not a full plate hash or readback. Score 32 switch and 4 coupon tiles, **original shuffled backgrounds**, not detuned. Check original C/L/R/U/D coherent and independent values against archived results. `phone/scores.json` is replaced on success; `powers` indexed by row then setup then `eyes` then `modes`; `summary` by setup and mode gives raw membership means, ratios and separate switch and coupon flags. CLI letters are passing exclusives (dash = failed); exit zero means computation succeeded, not that any screen passed.

Use [historical replay](compass.md#actual-packed-mask-survey): 4096 joint scrambled Sobol rays (seed 813), uniform-area emitter and pupil disks parallel to disc, uniform 400–700 nm; reuse same samples across setups. Unpack 537 columns, reverse to CCW, remove each aperture's mean, direct curved Fourier sum with arc and sag, divide amplitude by sample count; average four aperture intensities. Independent sums squared row amplitudes instead. For σ=1 µm along-track registration error use §14 `η=exp(−(2πσ f_t)²)` and average `η coherent+(1−η) independent` **per ray before integration**. Neither endpoint nor σ is measured. Pure radial orders can survive this mixing because f_t is near zero. Disk sizes and baselines are plausible scenarios, not measurements of this phone. No tilt, cover optics, LED spectrum, sensor processing, mark transfer, grooves, scatter, DC/glare or efficiency; no full image or claim of depth.
