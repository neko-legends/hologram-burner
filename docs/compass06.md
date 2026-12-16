# Compass VI — Native-Pit Side-Lit Binocular 3D & RGB Iridescent BD-R

## Motivation: Why Compass V Was Faint and How Compass VI Solves It

Compass V (`VERBAT-IMe` BD-R, centered lamp `110 mm` above the hub, `740 mm` viewing distance) required `130T–265T` (`9.6–19.6 µm`) surface gratings. Because ISO/IEC 30190 `17PP` enforces `2T–8T` (`149–596 nm`) marks and DC balance every `45` data bits (`69` channel bits = `5.14 µm`), any carrier longer than `16T` has its primary NRZI pit-level (`L`) modulation cancelled by DC control (`|c_1| ≈ 0.0003`), leaving only secondary mark-density reflectance contrast (`(0.131)^2 ≈ 0.017`) diluted by radial chirp (`~0.002%` per-eye diffracted efficiency), while clamping portrait tone to `47%–65% HIGH` created a dull matte gray silhouette.

**Compass VI** works directly *with* the Blu-ray burner's physical hardware limits using an **active-DC-locked 17PP Viterbi trellis** (adapted from MIT-licensed RayInk / Apache-2.0 HoloDisc) in the native single-pit regime (`6.0T–16.0T` = `0.4470–1.1920 µm`):

- **Primary NRZI pit-space diffraction:** Every carrier period is a single mark + single space inside `[2T, 8T]`, achieving **`≥ 88%` of the theoretical `2/π` binary square-wave Fourier amplitude** (`|c_1|^2 ≈ 0.32`, over `1,000×` higher local grating efficiency than chirped `5T`-envelope modulation).
- **16-variant drive DC-control lock:** Active mirror-point guard `g_m = 3` (`|RDS| ≤ 12`, margin `2`) forces all `8` `End`/`Pre` drive firmware variants to make the exact planned DC decision (`0` bit flips) and `< 0.5%` variance on `Peak`/`SumSq` variants.
- **Jet-black `6.00T` (`0.4470 µm`, `3T+3T`) dark field:** Under our `~43.5°` left side light, `0.4470 µm` diffracts `240–310 nm` deep UV (trapped by polycarbonate total internal reflection), producing a high-contrast dark background (`> 100:1` simulated dark-field contrast) with zero gray `HIGH`-duty clamping.

---

## Calibrated Hardware Spiral & Tabletop Optical Bench

- **Target Writer & Media:** `HL-DT-ST BD-RE BH12NS30` (`fw 1.00`) + unformatted, unspared `VERBAT-IMe` 25 GB BD-R (`12,200,000` sectors = `381,250` RUBs = `24,985,600,000` bytes).
- **Pinned Spiral Fit (`summary.json` SHA-256 `7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4`):**
  - `u = 321953.09774963674` (`r0 = 23.985506 mm`), `v = 4.291508925283614` (`pitch = 0.319717 µm`), `bit_nm = 74.5`, `handedness = -1` (clockwise on silver data side `+z`).
- **Single Stationary Tabletop Setup (fits 1:1 on one Landscape US-Letter alignment mat):**
  - Disc flat, silver data-side up (`z = 0`), center `(0, 0, 0) mm`, **Silver Dragon upright at 12 o'clock** `(0, +40.5, 0) mm`.
  - **White LED / Phone Flashlight:** `L = (-190.0, 0.0, +200.0) mm` (`19.0 cm` directly left of the center hole along the 9-o'clock axis, `20.0 cm` high).
  - **Viewer Eyes (`IPD = 64.0 mm`):** Centered `35.0 cm` above the center hole (`E_L = (-32.0, 0.0, +350.0) mm`, `E_R = (+32.0, 0.0, +350.0) mm`).
  - Because `|δ_t| = |(u_lamp + u_eye) · t_hat|` is symmetric between `m = -1` (12 o'clock, `t_hat = (+1, 0)`) and `m = +1` (6 o'clock, `t_hat = (-1, 0)`), **both 12 o'clock and 6 o'clock light up simultaneously** without rotating the disc, while radial `δ_r ≠ 0` rejects zero-order polycarbonate surface glare.

---

## Disc Layout (`r ∈ [25.5, 55.8] mm`)

1. **12 o'clock North Window (`|x| ≤ 16.0 mm, y ∈ [25.0, 55.6] mm`) — Binocular 3D Silver Dragon + 4 Diagnostic Diamonds:**
   - **3D Silver Dragon (`C04_Full_Working_Mesh`, 255,886 triangles):** True opposing 3D pinhole renders from `E_L` and `E_R` onto `z = 0` (`Z ∈ [-11.5, +6.2] mm` straddling `z = 0`, `~2.6 mm` physical binocular disparity). Exact 3D ray-matched carriers `Λ_L(x,y) = 0.550 / |δ_{t,L}(x,y)| ∈ [9.49T, 11.69T]` and `Λ_R(x,y) = 0.550 / |δ_{t,R}(x,y)| ∈ [12.37T, 15.43T]` peak at `550 nm` emerald-gold in both eyes simultaneously while cross-eye wavelengths (`416–426 nm` and `710–727 nm`) fall outside photopic white-LED visibility.
   - **Lower-left (`(-12.6, +44.6) mm`) & Lower-right (`(+12.6, +44.6) mm`) Stars:** Exclusive `100%` Left-Eye and `100%` Right-Eye stars inside `550 nm` midpoint diamond bezels.
   - **Upper-left (`(-11.1, +50.1) mm`) & Upper-right (`(+11.1, +50.1) mm`) Floating Gems:** Opposite horizontal disparities (`±0.55 mm` -> `±3.0 mm` depth front vs back) inside fixed midpoint bezels.
2. **6 o'clock South Window (`|x| ≤ 22.0 mm, y ∈ [-54.5, -27.0] mm`) — Simultaneous Full-Color RGB Iridescent Medallion & Calibration Swatches:**
   - **5-Color Ray-Matched Iridescent Compass Rose & Crest + Curved Title (`SILVER DRAGON · COMPASS VI`):** 3D ray-matched wavelengths `462 nm` (Sapphire Blue), `496 nm` (Aqua Cyan), `534 nm` (Emerald Green), `576 nm` (Solar Gold), and `624 nm` (Dragon Crimson) — `100%` legal inside `[9.0T, 15.8T]`.
   - **6-Rung Unwarped Native-Pit Calibration Ladder:** Pure fixed physical periods `6.0T` (Dark), `9.0T` (Blue), `10.2T` (L-Stereo), `11.5T` (Green), `13.0T` (R-Stereo), and `14.8T` (Crimson) plus `0.25–0.75 mm` resolution ticks.
3. **East & West Celestial Folded Dragon Wings & Rim Indexing:**
   - Engraved folded wings, crescents, stars, and cardinal degree ticks in native-pit `565 nm` / `12.5T` iridescent relief against the `6.00T` jet-black field.

---

## Hardware Recording & Verification (2026-12-15)

- **Drive & Media:** `HL-DT-ST BD-RE BH12NS30` (`rev 1.00`), unformatted unspared `VERBAT-IMe` single-layer BD-R (`25 GB`), recorded with `growisofs -use-the-force-luke=spare:none -dvd-compat -speed=4 -Z /dev/sr0=user.bin` (`4.0×` CLV, `25m 11s`).
- **Master:** `24,985,600,000` bytes (`12,200,000` sectors / `381,250` RUBs), SHA-256 `977cae2bc3ba743ff4d9b8465f76f4a4f5d9c06732e4c3cba5dbf05f9197c664`.
- **Offline Certification:** `244/244` pytest checks + ASan/UBSan/TSan clean; `0` flips across all 16 drive DC-control variants on 97 sampled RUBs; `13/13` feature RUBs matched independent `.NET` `Probe.dll` ECC + `17PP` bit-for-bit; physical NRZI white-LED replay measured `29.6:1` Left / `34.1:1` Right star isolation and `99.59%` stereo depth direction (`r = 0.975`, `0.020 mm` MAE across `62,643` reciprocal matches).
- **Post-Burn Disc Verification:** SCSI `DDS` confirmed `LBA 0 PSN = 0x100000`, `ISA0 = OSA = ISA1 = 0`, `defect_list_psn = 0`, `DFL` empty (`0` remapped clusters), `Track #1 = 12,200,000` sectors (`last_recorded_lba = 12,199,999`). Bit-exact readback passed `58/58` sampled sectors plus `16/16` whole RUBs (`512` sectors via `SCSI READ(12) FUA`).
- **Physical Visual Inspection:** Confirmed bright, sharp visual playback directly on the recorded BD-R disc under a single stationary phone flashlight — including vivid emerald/magenta/cyan Silver Dragon diffraction, Left/Right eye diagnostic star switching, and the simultaneous 6 o'clock 5-color rainbow crest and title.

| Real burned BD-R · 12 o'clock Silver Dragon | Real burned BD-R · 6 o'clock 5-Color Crest |
|---|---|
| ![Real phone photograph of Compass VI Silver Dragon on burned BD-R](../examples/compass06/real-disc-dragon.webp) | ![Real phone photograph of Compass VI 6 o'clock crest on burned BD-R](../examples/compass06/real-disc-crest.webp) |

See also [Lessons Learned](lessons-learned.md) for the full breakdown of optical, `17PP` DC-control, CAV calibration, and unspared BD-R burning pitfalls gathered across Quartet 01 and Compass 02–VI.
