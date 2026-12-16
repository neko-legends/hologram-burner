# Hologram Burner — Neko light-field lab

**Native-pit Blu-ray (`BD-R`) hologram & iridescent grating lab**, pairing an active-DC-locked `17PP` Viterbi trellis synthesizer with an interactive Three.js 3D relief preview (**Lightdesk**) and unspared BD-R preflight/burn/verification tools.

## Compass VI · Silver Dragon (Hardware-Verified)

[![Compass VI — Silver Dragon: native-pit 17PP trellis binocular 3D (12 o'clock) and 5-color RGB iridescence (6 o'clock) on a 120 mm BD-R](examples/compass06/proof.webp)](docs/compass06.md)

[Specification & optical bench](docs/compass06.md) · [Lessons learned (read before burning)](docs/lessons-learned.md) · [Builder](quartet/compass06.py) · [17PP Viterbi trellis](hologram/trellis_channel.py) · [Unspared BD-R burn tool](tools/burn/README.md)

Instead of fighting Blu-ray's DC-balance hardware with faint multi-micron carriers, **Compass VI** works directly inside the burner's native single-pit window (`6.0T–16.0T`, `0.45–1.19 µm`) using an active-DC-locked ISO/IEC 30190 `17PP` Viterbi trellis (`~94%` of the theoretical `2/π` square-wave diffraction amplitude) over a jet-black `6.00T` deep-UV dark field:

- **12 o'clock — Stationary Binocular 3D Silver Dragon + 4 Optical Controls:** True opposing pinhole renders of the 255,886-triangle mesh (`~2.6 mm` physical disparity) with 3D ray-matched carriers (`9.5T–11.7T` Left Eye, `12.4T–15.4T` Right Eye), flanked by Left-only / Right-only diagnostic stars and Near / Far depth gems.
- **6 o'clock — Simultaneous 5-Color RGB Crest + `6T–14.8T` Calibration Ladder:** Under the same stationary side light (without spinning the disc), the bottom medallion and title diffract Sapphire Blue (`462 nm`), Cyan (`496 nm`), Emerald (`534 nm`), Gold (`576 nm`), and Crimson (`624 nm`) alongside 6 unwarped physical pit-length swatches.
- **Tabletop viewing setup:** Single white phone flashlight **19 cm left** of the center hole, **20 cm high**, aimed at the disc; eyes **35 cm** straight above the hub with Silver Dragon upright at **12 o'clock**.
- **Physical burn & verification (2026-12-15):** Burned onto an unformatted, unspared `VERBAT-IMe` 25 GB BD-R on `HL-DT-ST BD-RE BH12NS30` (`rev 1.00`) at `4× CLV` (`12,200,000` sectors / `381,250` RUBs, `LBA 0 PSN = 0x100000`, `ISA0 = OSA = ISA1 = 0`, `DFL` empty, `58/58` sampled sectors + `16/16` whole RUBs via SCSI `READ(12) FUA` matched bit-for-bit; visually confirmed bright and crisp on the recorded disc).

| Real burned BD-R · 12 o'clock Silver Dragon | Real burned BD-R · 6 o'clock 5-Color Crest |
|---|---|
| ![Real unedited phone photograph of Compass VI Silver Dragon glowing on burned 25 GB Verbatim BD-R](examples/compass06/real-disc-dragon.webp) | ![Real unedited phone photograph of Compass VI 6 o'clock 5-color rainbow crest and SILVER DRAGON title on burned 25 GB Verbatim BD-R](examples/compass06/real-disc-crest.webp) |

> *Don't repeat our dead ends:* Before burning blanks, read [Lessons Learned](docs/lessons-learned.md) — it documents why earlier multi-micron carrier experiments (**AI-chan Quartet** and **Compass 02–05**) failed under Blu-ray `17PP` DC control (`> 16T` cancellation, matte `47%–65%` duty clamping, CAV `--bd-zones` calibration traps, spare-area shifts, and co-located phone-flash pitfalls) and what made **Compass VI** work on the first burn. Their builders and measurements remain in the repo for reference.

## Lightdesk · interactive Three.js preview

Drop a color image, a depth map and a normal map into [Lightdesk](studio/README.md). Drag to orbit the relief. Then hold the camera still and move the gold light to see how the normals affect the shading. Compare with the flat original or save the view as a PNG.

[![Lightdesk preview of Silver Dragon, with three input maps, orbit controls and a point light](studio/lightdesk.webp)](studio/README.md)

With Node 24 and npm, run `cd studio && npm ci && npm run dev` from the repository root. Open the local URL it prints. Try either included portrait or drop `color.png`, `depth.png` and `normal.png` together from `proof/maps/` after the Python quick start. Files stay in your browser. **This previews surface relief, not optical playback.** No drive is required or accessed.

## Compass 04 · Silver Dragon (GPT)

[![Digital design comparison: Silver Dragon framed by crescent moons and wings, with two enlarged portrait targets](examples/silver04/proof.webp)](docs/silver04.md)

[Reproduce the offline plate](docs/silver04.md) · [Static frame mask](examples/silver04/frame.png)

The first solo design places a 28 mm portrait above the hub. Each view has 49 choices of active area per site instead of a binary dot. The diagram shows **design values**, not measured shades or a photograph. This experiment uses three horizontal views, not full parallax.

## Dual-purpose first print

What if the first artwork you put on a disc could also tell you how to improve the next one?

In the **AI-chan Quartet** concept, the portraits are the keepsake and the celestial border is the test chart. Look for a bend in a spoke, the finest bar you can still distinguish, and a star that moves against two fixed dots as you shift your viewpoint.

![Proposed quartet disc with alignment spokes, graduated contrast bars and stars between fixed reference dots](examples/quartet/first-print.webp)

[How to read the marks](docs/blu-ray.md#dual-purpose-first-print) · [Reproduce the artwork](quartet/README.md)

**Illustration, not a photograph.** The diagnostics helped separate visible alignment from the failed depth effect. [Plate generation](docs/plate.md) includes the marks; [master assembly](docs/master.md) produces experimental user-sector data. Neither proves optical performance. The design draws on the [BD Full Parallax method](https://cartelet0423.github.io/BD_Full_Parallax/).

## Start here

| Goal | Guide | Equipment |
|---|---|---|
| Build the software, preview your own artwork, run the optical tests and optional recording probe | [Build and verify](docs/build.md) | Computer only |
| Calibrate a DVD, generate a grid, then make a visible data-side picture | [DVD workflow](docs/dvd.md) | External disc-probe checkout, DVD writer and matching blanks |
| Understand BD-R calibration, measure an existing calibration disc and check what still blocks full parallax | [Blu-ray workflow](docs/blu-ray.md) | BD writer for physical work; no drive needed for simulation |
| Design native-pit (`6T–16T`) side-lit binocular 3D stereo & RGB iridescent BD-R masters with active 17PP DC lock | [Compass VI specification](docs/compass06.md) | Computer for synthesis & verification; BD writer only after approval |
| Avoid burning blanks on known optical, 17PP DC-control, CAV calibration, and `growisofs` traps | [Lessons learned](docs/lessons-learned.md) | Reading only (recommended first!) |

**Do not run the hardware sections as a batch script.** A DVD picture, a BD-R calibration target and a full-parallax optical recording are different outputs. The separate hardware tools, including `tools/burn`, can write physical media.

## Quick start

The quick start does **not** burn discs. The [quartet example](quartet/README.md) uses color, depth and normal maps to lay out four portraits and preview geometric parallax. The optical solver independently tests small regions in monochrome. See the [recording probe](tools/reference/README.md) for the separate Blu-ray encoding experiment.

[View the current color layout without the proposed test marks](examples/quartet/layout.webp)

Artwork adapted from [Manny / ningfangtianwai-pixel, AI Girls 3D](https://github.com/ningfangtianwai-pixel/ai-girls-3d) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); new poses, expressions, maps and composition. Not an optical replay.

From the checkout root, with Python 3.13:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m quartet.layout examples/quartet proof
python -m quartet.relief proof/maps proof
```

## Reproduce the optical experiments

Run in the activated environment after the quick start. `--preview` reduces angular, spectral, carrier and aperture sampling; it is a fast plumbing check, **not** equivalent to the default design. Omit `--maps` for the built-in stepped checker.

```sh
export OPENBLAS_NUM_THREADS=1
python -m hologram --preview --out proof/synthetic
python -m hologram --side 3 --out proof/synthetic-full
python -m hologram --maps proof/maps --center 40 0 --side 3 --out proof/maps-full
python -m hologram.check proof/synthetic-full
python -m hologram.check proof/maps-full
```

Initial optics milestone measurements (the test suite has since expanded; newer input registration can change the map results):

```text
.............                                                            [100%]
13 passed in 2.12s
{"train": 25, "held": 24, "hogels": 9, "mask_on": 44956, "target_held_mean": 0.47962963, "solved_held_mean": 0.42256833, "solved_held_rmse": 0.47903046, "binary_held_mean": 0.37254452, "binary_held_rmse": 0.48781364}
{"train": 313, "held": 312, "hogels": 9, "mask_on": 1350296, "target_held_mean": 0.49633903, "solved_held_mean": 0.5743686, "solved_held_rmse": 0.25932845, "binary_held_mean": 0.51592346, "binary_held_rmse": 0.26132728}
{"train": 313, "held": 312, "hogels": 9, "mask_on": 911019, "target_held_mean": 0.45152727, "solved_held_mean": 0.52001253, "solved_held_rmse": 0.17599516, "binary_held_mean": 0.46303398, "binary_held_rmse": 0.17126099}
patch held RMSE, constant per-hogel train mean: 0.46241828
repeat held RMS change: 0.0
pad+1 held RMS change: 0.00017488
half wavelength step held RMS change: 0.01092946
double ray pairs held RMS change: 0.088415
patch held RMSE, constant per-hogel train mean: 0.363441
repeat held RMS change: 0.0
pad+1 held RMS change: 0.00015434
half wavelength step held RMS change: 0.01164431
double ray pairs held RMS change: 0.07762942
```

Errors use all held-out views and all patch hogels, in unclipped target luminance units. No held-out fitting or post-hoc gain. The full simulations beat a constant training-mean baseline here, not a guarantee elsewhere. `check` replays only the center mask for the RMS changes, holding its scale fixed; source/pupil integration is especially **not converged**. Increase `--rays`, `--waves`, `--pad` and repeat before drawing quantitative conclusions. Training and evaluation share illumination samples, but not pupil centers. At `--maps proof/maps --preview --center 25 -20 --side 5` the held binary RMSE was 0.66763181 (mean 0.07182721 vs target 0.62070153): sparse sampling can badly miss off-axis energy.

`run.json` records options/model/metrics. `experiment.npz` contains `points` (global xy mm), `eyes` (xyz mm), `train` (boolean), `coverage`, `target`, `solved`, `replay` (view × hogel), per-hogel `scale`, `weights` and `masks` (hogel × band × track × tangential sample). `mask.png` is a lossless binary mosaic, not marks. `target.png`, `solved.png`, `replay.png` tile the patch for each angle from negative to positive x across columns and negative to positive y down rows; display only, clipped linear [0,1], nearest enlarged. Patch columns follow the center tangent CCW; rows go radially inward. Mask rows inside a hogel follow increasing track radius. `--center X Y` is in mm, `--side` counts adjacent hogels, `--field X Y` gives angular half-widths in degrees. See `python -m hologram --help`.

## What is computed

* `scene.Scene.load`: square, registered `color.png` sRGB or sRGBA, `depth.png` grayscale unsigned 8/16-bit (maximum code nearest), `normal.png` RGB camera normals (right/up/out encoded [-1,1]). Maps span 120 mm, centered, top = +y. Inverse sRGB transfer, Rec.709 Y, alpha on black (RGB black absent), optional fixed diffuse light blended via `--shade` (0 disables). Alpha > 0 writes depth. Depth is independent: world positions are orthographic input pixel centers with z from `-far` to `-near` mm (defaults −30…−4). Not metrically inferred. `Scene.targets` projects onto z=0 by `(D X − Z E)/(D − Z)` for D=530 mm, nearest forward splats with maximum-z buffer, last sample wins ties. Disocclusions and missing pixels are black with coverage false, no invented sides/back. This can alias and leave cracks. Disc-plane annulus 26–56 mm, CLI checks whole patch via bounding radii. Global common viewer grid ±8°, checkerboard train/evaluate split.
* `optics`: source at (0,0,109.6843) mm, diameter 3 mm; pupil 4 mm. Sum **outward** unit directions projected on tangent/radial axes, divided by wavelength in µm. Paired Halton uniform-area disk samples, flat white spectrum with Gaussian photopic proxy (556 nm, σ45 nm), trapezoidal integration 400–700 nm. No RGB prediction. Default 537 × 5T along, 4 independently phased bands of 144 tracks, pitch 0.319717 µm and T = 0.0745 µm. Preview 128 × 5T, 2 × 48 tracks. Each hogel uses its own local basis and center radius. Patch is a local rectangular approximation, not a seamless spiral tiling.
* 21 × 5 × 7 carriers from training direction bounds (preview 11 × 5 × 3), separable sampled-aperture Dirichlet power including both orders, first-order intensity factor 1/π². Scale per hogel = largest carrier mean over train. FISTA, 100 steps, capped simplex, loss ½(||r||² + 4||r−mean(r)||²); zero modeled background. A numerical design reference, not absolute efficiency. Synthesize at arc coordinates including sag with √weight amplitudes and independent seeded phases. Threshold in standard deviations √(−log total weight); empty is black.
* Replay **only** takes mask, geometry and ray frequencies. Mean-subtract each band, use centered zero-padded FFTs, cubic periodic interpolation at actual q/λ, eighth-order radial sag phase expansion and first-order tangential arc correction (neglect mixed terms); average squared amplitudes across bands and illumination. Expansion assumes small apertures relative to radius. Test compares to direct nonuniform DFT at a full-aperture peak. Ideal coherence within each band; no measured mark form factor, scattering, phase jitter, groove, polarization, stack, irradiance falloff, synchronization or ECC effects. Binary replay is not channel replay. No whole-disc performance claim.

## Optional forward recording-unit verification

See [reference probe](tools/reference/README.md) for the isolated GPL build and `python -m hologram.recording` experiment. On the check-deepseek center strip, frames 317–318, 1707/1731 source bits matched after re-encoding vs 871/1731 for the same-address control. Physical edge density (false/true) was 0.335/0.319 vs control 0.291/0.312: **no demonstrated optical contrast gain**. The following gaps describe the standalone core, not the optional reference.

## Recording experiments and exact gaps

Run `python -m pytest -q test_coding.py`. `channel.Spiral` uses §18 with h=1, r0=23.98550 mm, constant pitch; analytic length, numerical inverse, 962136T blocks, PSN and approximate source-bit arcs including DC slots. `envelope` selects bits covered by a single 5T mask strip. No fitted radial drift, physical address validation or seamless layout.

`coding.compensate` exercises a complete 216×304 scrambled matrix with a supplied XOR stream. GF(256) polynomial 0x11d, α=2, configurable consecutive roots (fixture starts at exponent 0), systematic polynomial division. One pivot row per sector enforces all 32×304 desired parity bytes. Spare-row changes plus pivot corrections leave parity invariant; incremental GF(2) elimination zeroes all 32 sector EDC residues together. With root 1, global XOR parity must agree with the stream since the EDC polynomial has x+1 as a factor. Incompatible targets are rejected; test explicitly relaxes one bit. Recheck by independent Horner syndromes and EDC, not just roundtrip. Test corrupts bytes and checks rejection. Compensation regions fixed, not selected to minimize mask loss.

The snapshot gives dimensions and partial rules, **not enough to establish BD conformance**:

* MSB-first zero-init EDC 0x80000011 with big-endian remainder is a fixture convention checked by independent long division. Missing normative bit order/init/finalization and external gold vectors. LFSR seed mapping and taps must be supplied; test uses arbitrary seed/taps, right-shift LSB-first. Row-major sector layout and RS root convention are unvalidated.
* `frames` requires caller-supplied interleave permutation and BIS bytes; only the 496×155 layout and slots 38/77/116 are known. Test permutation/BIS are random fixtures. No BIS address generation, BIS RS, normative interleave or independent address validation.
* `insert_dc` follows §19 positions. `audit` computes NRZI, DSV, interior 2T–8T and supplied minimum-run repetition limit. `select_dc` requires external legal encoder/decoder and candidate controls; no actual 17PP table, state/termination rules, RMTR bound, authentic DC selection, SYNC/guard/link patterns or adjoining-run verification. No validated HIGH/LOW spectral pair, channel conversion or user-sector export. These need normative format clauses and independent test vectors, not invented mappings. The in-memory algebra tests and the optical simulation are separate.
