# Compass 02 — a directional diagnostic, not artwork

The [first quartet](blu-ray.md#quartet-01-physical-result) had readable fixed features but no reported depth. This test asks a smaller question: does a carrier survive, and does moving the pupil change **which stroke** is visible? Neither switching nor a visible density image demonstrates depth. The masks are simulated binary envelopes, **not** sectors, measured marks, a burn recipe or an efficiency prediction. The measured fit supplies numbers only. No drive or encoder required.

## Generate from the repository root

```sh
# Use the repository Python environment; set FIT to the measured summary.json.
python -m quartet.compass "$FIT" pair --bands 81 2
python -m quartet.compass "$FIT" replay --survey
python -m pytest -q test_compass.py
# Separate, large production option, not needed for the survey:
python -m quartet.compass "$FIT" whole --full
```

One producer per stationary, ordinary directory. Use fresh paths for different designs. `design.json` pins the fit digest, Grid, code hashes, library versions, full tile counts, eye coordinates and layout parameters. `key.png` is an **annotated locator** drawn at hogel centers over the full plan even for partial runs. Its colors identify strokes, not light. For the separate angular prediction see `replay/prediction.png` and the JSON described below. Repeat the same plate command to resume. `progress.json` checks completed NPY SHA-256 values; unreceipted work is replaced. Only `plate.json` publishes a plate. Process restart, not power-loss durability. Survey outputs are regenerated, not resumable bands.

[Plate v1](bulk.md#plate-v1), as read by `bulk.Plate`: 12,200,000 sectors metadata, `u=321953.09774963674`, `v=4.291508925283614`, T=74.5 nm. Absolute start turn 6300, 163 bands, 209,962 tiles, **8,223,791,616 payload bytes** plus headers and manifests. Each `band-NNNN.npy` is C uint8 `[tiles,576,68]`, four 144-track apertures, 537 nominal 5T samples packed MSB first, seven zero padding bits. Both tile and sample advance clockwise from +x on the data side. A subset restarts file numbering at zero, not the physical turn, seed or layout. Same [Grid](plate.md) mid-band spacing, nearest tile center, exact mid-radius arc and sag; no within-turn rise or track-dependent tangential stretch in the DFT. No coherent stitching across apertures, hogels or the seam. Outside art LOW. Only a partial plate was exercised, not the entire downstream simulation.

## Reading key and dimensions

On the data side +x right, +y up, +z toward pupil. Number quarters 1–4 CCW at 0, 90, 180, 270°, each spanning [−45°,45°) relative to its center. **Rotate the selected quarter to the right** (90° clockwise per step), without moving the source. All coordinates below are in that local frame, in mm. The design repeats continuously under quarter turns except for index pips; the finite lattice, independent phases and noise realizations need not coincide. No source-code pair assignment here. Keep the same exposure, center and registration. Avoid specular glare; do not occlude the pupil with the source. Compare to the fixed strokes and phase-scrambled controls before interpreting a switch.

* HIGH registration rings at r=26.45 and 55.65 ±0.21; spokes at ±43° ±0.32°. At +41° ±1.2°, count HIGH pips 2.5 mm long starting at r=33+4i for i=0 through quarter number minus one. At −41° ±1.2°, four successive 4 mm runs starting at 33 have repeating HIGH/LOW widths 0.25, 0.5, 0.75, 1 mm, restarting HIGH at each run. The smallest widths are coarsely sampled.
* Identical inner [27,32) and outer [50,55) coupon rows. Each patch is within 2.9° of its center below. LOW has a HIGH frame outside ±2.25° or ±2.1 mm from its center. Other gaps LOW.

| Angle ° | Coupon | Reading |
|---:|---|---|
| −38.5 | HIGH | full density reference; compare with LOW, not a calibrated white |
| −31.5 | LOW | zero density reference |
| −24.5, −17.5, +31.5 | T24, T16, T12 | pure along-track square gratings, periods in samples |
| −10.5, −3.5, +38.5 | R6, R4, R8 | pure cross-track square gratings, periods in tracks |
| +3.5 | G | 556 nm return to center, locally tuned radial carrier with sag correction |
| +10.5 | S | half HIGH, spatially shuffled phase control |
| +17.5, +24.5 | O+, O− | oblique orders for up, down respectively |

* Switches are 11 × 10 boxes at (36,19) for L/R and (41,−5) for ↑/↓. Fixed HIGH-on-LOW L and ↑ are 7.1 × 10 boxes at (37.5,7) and (45,7). All glyphs use the same 5 × 7 grid of 1.2 mm squares. The static controls should stay put if density is visible; HIGH need not physically be brighter. See `quartet/compass.py` for exact bitmaps. Each exclusive stroke uses all four apertures; shared strokes split 2+2. A common stem alone is not a pass. Look for the L foot vs R bowl/leg and the **ends** of the arrows. Moving on the other axis should not select the competing stroke. The upper offset gives horizontal motion a tangential component; the vertical switch is near the horizontal meridian to maximize its tangential component.
* Separate 11 × 10 cube at (36,−19): 6 mm side, yaw +28° about y then +20° about x, center z=−14, xy=(36,−19)×544/530. Project all twelve edges from each pupil by `(530 Xxy − Z Exy)/(530 − Z)`, 0.44 mm strokes. Slots 1–3 select a, C, b; slot 4 is noise. Only three views, no continuous parallax claim. Look for differential shifts against the fixed references, not a whole-frame translation.

## Where light should go

Source center (0,0,109.6843), diameter 3; pupil diameter 4 at z=530. Start at C=(0,0); L/R are x=∓530 tan 5° (about ∓46.37), U/D are y=±530 tan 5°, other coordinate zero. Stereo a/b are x=∓32.5. Design wavelength 556 nm. Following [§§10,14,17](https://cartelet0423.github.io/BD_Full_Parallax/), use the sum of unit directions from each tile toward source and pupil, projected onto CCW tangent and outward radius, divided by 0.556 µm. At r=40.9874 the central order has q_r≈−0.42715, f_r≈−0.7683/µm, period ≈1.302 µm. A real grating also has the opposite order. The aperture uses `u=r sin(s/r)`, `v=track offset+r(cos(s/r)−1)` in µm. Reverse columns only at packing. Each tuned aperture selects the half of samples closest in phase to a cosine peak. Unused slots and switch backgrounds randomly permute exactly 38,664 HIGH and 38,664 LOW cells per aperture. Thus **no symbol in tile or aperture duty**, not necessarily no texture or encoded scatter contrast. T/R controls instead keep exact lattice periods, ignoring sag in synthesis; a partial final T period can offset duty slightly.

On axis expect G and central cube strokes, **not** clean directional letters, arrowheads or T orders. R gratings can return different wavelengths to C: near 29.5 mm R6 and near 52.5 mm R4 are useful white-light examples. For pure T with f_r=0, reflection must retain the outward incident radial component; a centered eye cannot meet that condition. See `order_xy` in `replay.json` for the **individual sampled tile's** off-axis pupil coordinates at 556 nm: `e_xy=0.556(f_t t + f_r r̂)−s_xy`, `E_xy=P+530 e_xy/sqrt(1−|e_xy|²)` for positive T or negative R order. These can be hundreds of mm away; do not expect the whole patch to flash at one location. Shared or neighboring views can leak under dispersion. A T order missing at C is not a failure.

## Actual packed-mask survey

`--survey` selects east-quarter tiles before replay (seed 703): four per distinct box/stroke membership including blanks, one per coupon per ring. `probes.npy` uses exactly the production tile function; `replay.json` records its hash, band/tile, xy, duty and raw values; `means.json` and `prediction.png` group by membership (`-` = background). This is sparse numerical evidence, **not a reconstructed picture**. Direct curved Fourier sums after unpacking and mean removal, normalized by aperture sample count before squaring, average four intensities. The `independent` anti-control sums squared track amplitudes instead. Uniform-area disks, scrambled 5D Sobol seed 813, 4096 joint rays including uniform 400–700 nm (`flat`); `weighted` uses a Gaussian 556±45 nm σ, `half` the first 2048 flat samples, `green` 1024 disk pairs at 556 nm. No gain fit. Constants (HIGH, LOW, static glyphs) both give zero after DC removal; only the density key distinguishes these. No model here of actual source spectrum, recording code, mark edges, grooves, polarization, track displacement, scatter floor or physical transfer.

Measured on the fit above. Exclusive-stroke means, four tiles each. Ratios divide target by the larger of the same stroke's strongest other intended panel view and background at target. Independent is flat spectrum with cross-track interference removed.

| Stroke | Flat target ×10⁶ | Flat ratio | Weighted ratio | Green ratio | Independent ratio |
|---|---:|---:|---:|---:|---:|
| L | 562.30 | 169.90 | 432.16 | 1748.27 | 0.94 |
| R | 755.94 | 246.21 | 614.20 | 2071.74 | 1.02 |
| ↑ | 616.60 | 190.39 | 484.96 | 2201.70 | 1.07 |
| ↓ | 712.90 | 214.06 | 546.98 | 2055.65 | 0.94 |
| cube a | 171.53 | 52.55 | 129.23 | 538.95 | 1.04 |
| cube C | 209.61 | 53.79 | 128.64 | 539.88 | 17.69 |
| cube b | 184.67 | 53.46 | 139.29 | 568.82 | 0.95 |

**Failure modes:** Independent tracks erase useful switch contrast; even the cube center surviving does not establish stereo. Do not infer that real tracks are coherent. Flat L-only at a is 360.10 ×10⁻⁶, not dark; cube a-only at L is 98.93 ×10⁻⁶. Wrong-view strokes can also be darker than scrambled backgrounds. Among these seven target means the half-sample estimate differs by up to 18.95% relative to 4096 (L); absolute levels have not converged. Require repeatable symbol changes, not color or brightness, and compare against the scrambled, fixed and individual-axis controls. The switches are **not** a 3D test.
