# Quartet experimental optical plate

This is a **software-only binary envelope** for a spiral simulation. It is not a recording, a sector image, a calibrated preset or a prediction of physical brightness. `source.png` shows the authored RGB source, **not replay**. Diffraction and fitting use linear luminance only. For artwork provenance and generating the maps see [quartet](../quartet/README.md); for the optical model see the [README](../README.md) and [research method §§9–20](https://cartelet0423.github.io/BD_Full_Parallax/).

## Running

Use the repo environment and a simulation `summary.json` containing numeric `fit.u` (initial radius / channel bit), `fit.v` (pitch / channel bit), and `fit.bit_nm_assumed`. Supply the original precision, not a rounded preset. This reads geometry, **not** any measurement approval. From repo root:

```sh
python -m quartet.layout examples/quartet proof
python -m quartet.plate proof/maps summary.json proof/check --check
python -m quartet.plate proof/maps summary.json proof/pair --bands 83 2 --jobs 6
python -m pytest -q test_plate.py
```

`--check` samples full-size hogels, no band files. `--bands FIRST COUNT` yields a contiguous partial plate indexed from zero on disk, offset to the actual first turn. Replace `--bands FIRST COUNT` with `--full` and use a separate directory for an entire annulus (~8.23 GB payload for the fit below). `--sectors` is downstream metadata (default 12200000), not a capacity check. `--hand -1` clockwise on the data side, `+1` analytic CCW. `--seed 123` by default. One producer per output directory. Re-run the identical design after interruption, optionally changing `--jobs` (default 1); input, model, code hashes and completed band digests are checked. A crash before a band's progress receipt leaves that band to be regenerated. Use a fresh folder for changed inputs or corrupt receipts. Temporary sibling writes and renames are for process restart, not power-loss durability.

`design.json` records parameters and intended mark geometry in mm, +x right, +y up, +z toward viewer. `progress.json` lists completed rows. **Only `plate.json` publishes a plate** (v1, geometry, seed, sectors, `rows` with band index, tile count, SHA-256 of each whole `.npy`). No extrapolation outside the plate: LOW. With `T=bit_nm*1e-6` mm, absolute turns `q=(r/T-u)/v`, azimuth `handedness*2πq`. The full range rounds the 26–56 mm design area out to whole turns then whole 576-turn bands. Band b starts at `first_turn+576*b`; its mid-radius R sets `N=max(1,round(2πR/(537*5*T)))`. In `band-0000.npy` etc., C-order uint8 shape `(N,576,68)`, tile `floor(frac(q)*N)`, track `floor(q)-band_start`, sample `floor(frac(frac(q)*N)*537)` packed MSB first with seven zero tail bits. Sample order follows q, reversing the optics CCW columns for clockwise output. Each turn is partitioned into half-open tiles even across the +x seam. A downstream mapper must use actual spiral arc, not repeated nominal 5T steps.

## Exposure and paired field protocol

`--exposure E` (finite 0 < E ≤ 1, default 1) scales linear training targets before fitting, including marks, not the source, geometry or response bank. `design.json` config and `plate.json` record E; change it only in a new directory. `--check` records E and reports replay (including double rays and seam) divided by E in original target units, not a brightness prediction. No clipping or evaluation gain fit. Flat is the unscaled training mean.

```sh
python -m quartet.plate proof/maps summary.json proof/half --bands 83 1 --exposure .5 --jobs 6
python -m quartet.plate proof/maps summary.json proof/half-check --check --exposure .5
python -m quartet.plate proof/maps summary.json proof/paired --paired --jobs 6
```

Fixed before measurement: `--paired` uses base design E=1 and challenger E=0.5, same production bank, training splats, model, absolute tile seed (base 123), packing and oriented unpacking. `plan.json` records both arms before scoring. One uniform jitter per 4 mm square in ±8 mm of each layout center, NumPy default_rng(34512), x outer, y inner, DeepSeek/Claude/Gemini/GPT; nearest band then nearest tile. Common 64 distinct held checkerboard indices without replacement (81033), independent `Scene.targets` reprojection, 128 replay rays. `paired.json` retains every held value, tile RMSE and arms not beating flat (ties included); portrait RMSE pools all 16 × 64 squared residuals equally. No selection by brightness, coverage or error. Separate stress rows: four previously bright locations and the fixed GPT patch with both neighbors. These are not blind samples.

Depth diagnostic: north (−6 mm) vs east (0 mm), tiles near ±1.1 mm on each axis about the on-axis projected star center. Report expected geometric span over held eyes, and change in positive-edge minus negative-edge luminance from negative to positive eye coordinates (zero-coordinate eyes excluded only from this contrast). Expect positive change for motion, zero for flat. Compare reprojection to actual binary replay, not a fitted depth or rendered playback. Sparse probes, rasterization, other-axis motion and optical noise can confound the sign.

### Paired results (aligned maps and dense 20261213 simulation below)

| Portrait, 16 tiles × 64 held eyes | Flat | E=1 | E=0.5 | Tiles not beating flat (1 / 0.5) |
|---|---:|---:|---:|---:|
| DeepSeek | .22394 | .13462 | .12736 | 1 / 1 |
| Claude | .18971 | .19629 | .13879 | 4 / 3 |
| Gemini | .17569 | .14136 | .12382 | 3 / 2 |
| GPT | .22479 | .24130 | .17180 | 8 / 4 |

Half exposure reduced pooled error on each portrait but **lost to flat on 10 of 64 tiles**. Both arms also lost on all four separate bright probes and all three fixed GPT probes (88:170–172); at 88:171 flat/full/half were .05704/.06815/.06999. For the same held eyes north's expected span was 1.668 mm on both axes; x/y contrast changes were .321/.314 target, .140/.183 full and .226/.190 half. East had zero expected span and target change, yet .032/.020 full and .030/.064 half. This is not a depth measurement. The table does not change the default or establish performance outside these locations and views.

## Design and approximations

* The original 1920² maps at 16 px/mm retain their shading and −8…−1 mm relief. Three existing central four-point stars sit at −6 mm; east is flat. Fixed references at ±5.35 mm tangentially, north double cue to the left, circular rims, eight spokes ±16° from cardinals, ticks every 4 mm and bars 0.125/0.1875/0.25/0.375 mm wide are at z=0. Coordinates in the manifest are intended geometry before pixel rounding. Mark luminance 0.9 except retained rim colors. Bars use exact pixel widths; other stroke footprints follow OpenCV rasterization. The finest bars can fall between hogel centers. Nearest projected splats at each viewer, ties by last source index, holes black; single-surface maps cannot reveal hidden surfaces. The strip renderer sorts by depth once, discards sources beyond a perspective displacement bound, and z-buffers just queried pixels.
* Strips of eight bands share up to 64 response dictionaries at the strip's center radius. Nearest of 256 periodic angular anchors, folded by quarter-turn symmetry of the square checkerboard (including a corresponding rotation of the finite Halton disk sample pattern). This **approximates** distinct per-tile responses; boundary changes and integration noise are possible. No interpolation of imagery or weights: actual tile center `(j+.5)/N` for targets, directions and all 735 carrier frequencies. The complete 313 training views, 31 wavelengths, 16 ray pairs, 100 constrained iterations and four separately phased 144 × 537 subapertures use `hologram.optics`. Normalization is the anchor's maximum training-column mean. Empty targets skip a zero solve. Synthesis uses only positive fitted weights, not a top-k cutoff. Seeds include absolute band start and tile, not scheduling or output index. The CLI sets native BLAS thread counts to one before importing NumPy. At most one strip of targets, one band being built and one strip of banks are needed; no whole-disc tensor.
* The optical arc includes sag with exact mid-band angular step and fitted pitch, not the small differential stretch across tracks or within-turn radial rise. `pytest -s test_plate.py` measures the arc discrepancy against `channel.Spiral` on synthetic 320 nm pitch bands 0, 80, last (tracks 0, 287, 575): maximum ~0.7062 µm per **tile**, not per sample. Independent phases across hogels: no coherent phase matching at boundaries. Tests check orientation by a signed grating Fourier peak, periodic coverage and source-bit/DC phase. A continuous address partition does not imply uniform light.

## Measurements, not acceptance thresholds

Using aligned quartet maps and the dense 20261213 simulation summary (`u=321953.0838151066`, `v=4.291509090677204`, assumed 74.5 nm; **not approved for physical use**): 163 bands, 209,962 tiles planned, not generated in full. On this host `--bands 83 2 --jobs 6` took 41.50 s wall, 205.19 s CPU including startup. Band 83: 1,006 active of 1,300, 56 cold banks, 31.23 s. Band 84: 1,014 active of 1,305, warm 8.81 s. Same band 83 bytes with one worker (~103 s wall cold). Extrapolating that activity and cache behavior: `(209962/1305 × 8.81 + 21 × (31.23−8.81))` ≈31 min at six workers, ≈12 min on 16 cores **if** throughput scales linearly. No 16-core measurement; memory bandwidth, thread overhead, strip occupancy and contention can change that considerably (a separate cold restart of band 84 alone took 61 s at six workers).

`check.json` compares each nearest plate tile to `quartet.evaluate.PATCHES` and both tangential neighbors, plus both sides of the east seam. Fixed masks unpacked before independent curved Fourier replay, 312 held checkerboard views, no gain fit. Center tile held RMSE below; last column RMS change after doubling rays, same scale. Not the older 3×3 patch means.

| Anchor (band:tile) | Flat train mean | Binary | Binary 32 rays | Change |
|---|---:|---:|---:|---:|
| DeepSeek 97:853 | .2818 | .1857 | .1676 | .0550 |
| Claude 59:1036 | .1927 | .1144 | .1178 | .0298 |
| Gemini 127:591 | .2631 | .1788 | .1754 | .0571 |
| GPT 88:171 | .0678 | .1234 | .1019 | .0715 |

**GPT remains worse than flat**, including both neighbors at 16 rays. Sampling has not converged. Flat east star band 83, tiles 0 and 1299: target 0.9, mean replay 0.6201 and 0.6182, inter-tile held RMS 0.0459. The seam is not photometrically identical and the constant baseline is exact there. These local checks do not validate a visible portrait, mark readability, depth perception, channel response or physical print.
