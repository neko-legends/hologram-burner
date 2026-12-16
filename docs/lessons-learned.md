# Lessons Learned — What Fails and What Works on Consumer BD-R

We spent several days iterating across **six physical/offline design generations** (`Quartet 01` → `Compass 02` → `Compass 03` → `Compass 04` → `Compass V` → `Compass VI`) on an `HL-DT-ST BD-RE BH12NS30` (`rev 1.00`) burning single-layer `VERBAT-IMe` 25 GB BD-R blanks. This document distills every hard-won hardware, optical, calibration, and verification lesson so future builders don't burn blanks or days hitting the same walls.

---

## 1. Why Multi-Micron 17PP Envelope Carriers Fail (Quartet 01 & Compass 02–05)

**The trap:** Trying to place a centered lamp directly above the hub (`~110 mm`) and view from `530–740 mm` forces grating periods of `130T–265T` (`9.6–19.6 µm`) modulated as envelopes over `5T` cells.

**Why the hardware kills it:**
- ISO/IEC 30190 `17PP` constrains physical marks and spaces to `2T–8T` (`149–596 nm`) and inserts a **DC-control bit every 45 user bits** (`69` channel bits = `5.14 µm`).
- Any carrier longer than `16T` (`1.19 µm`) has its primary NRZI pit-level (`L`) Fourier harmonic cancelled by DC balance (`|c_1| ≈ 0.0003`).
- All that survives is secondary mark-density reflectance contrast (`HIGH/LOW` linear luminance ratio `≈ 0.755`, amplitude contrast `Δr ≈ 0.131`, so `(0.131)^2 ≈ 0.017`).
- Add radial chirp (`~10×` energy dilution across a `~28°` vertical fan) and two-eye aperture splitting, and per-eye diffracted efficiency collapses to **`~0.002%`** — visible on Compass V only as a faint, razor-thin `0.3°–0.6°` split-angle glint inside the diagnostic diamonds, while the portrait looked completely dull and flat.

**What works instead (Compass VI):**
- **Design *with* the burner's native single-pit window (`6.0T–16.0T`, `0.45–1.19 µm`)** under an off-axis side light (`19 cm` left, `20 cm` high; eyes `35 cm` straight above the hub).
- In this regime, every legal pit + space pair (`3T+3T` through `8T+8T`) **is** the diffraction grating itself. Primary NRZI pit-space modulation achieves **`~94%` of the theoretical `2/π` binary square-wave amplitude** (`|c_1|^2 ≈ 0.32`, over **`1,000×`** higher local grating efficiency than chirped `5T`-envelope carriers).
- Under the same stationary side light, `m = -1` (12 o'clock) and `m = +1` (6 o'clock) light up **simultaneously** without spinning the disc, while off-axis radial geometry rejects zero-order polycarbonate surface glare.

---

## 2. Never Clamp Portrait Tone to a Narrow Matte Duty Band

**The trap:** In Compass V, clamping portrait tone to `47%–65% HIGH` duty (`136..187 / 288` rows) compressed all shading into an `18%` gray band, suppressed the disc's natural specular background, and produced a dull matte silhouette on the physical disc.

**What works instead:**
- Fill the background with a **jet-black `6.00T` (`0.4470 µm`, `3T+3T`) deep-UV dark field**. Under `~43.5°` side illumination, `0.4470 µm` diffracts into `240–310 nm` deep UV, which is trapped by polycarbonate total internal reflection — leaving a crisp black canvas (`> 100:1` simulated dark-field contrast) so the native-pit `9.0T–15.8T` artwork pops vividly.

---

## 3. "Valid 17PP" Is Not Enough — Lock the Drive's DC-Control Hardware

**The trap:** Even if your user sectors encode valid `17PP`, real BD-R writers choose DC-control bits in hardware using firmware-specific lookahead heuristics (`End`, `Pre`, `Peak`, `SumSq` — 16 variants across drive families). If a drive flips even one DC bit differently from your offline simulation, the downstream NRZI pit polarity inverts and smears your grating phase.

**What works instead:**
- Use an **active-DC-locked `17PP` Viterbi trellis** (`hologram/trellis_channel.py`, `hologram/_trellis/trellis_17pp.c`) with mirror-point guard `g_m = 3` (`|RDS| ≤ 12`, margin `2`).
- This forces all `8` `End`/`Pre` drive firmware variants to choose the exact planned DC bit (`0` flips) and keeps `Peak`/`SumSq` variance under `0.5%`.
- Always audit sampled RUBs across all `16` DC-control variants *and* cross-check bit-for-bit against an independent reference (`Probe.dll`) before burning a blank.

---

## 4. Spiral Calibration Pitfalls (`disc-probe` CAV vs CLV)

**The traps we hit:**
1. **`--bd-zones` is ignored in CAV mode:** On a CAV drive like the LG `BH12NS30`, running `discprobe geo --media bd --bd-zones 25` silently stops after **`9` angular targets**, leaving an `11+ mm` unsampled gap. Pinned `disc-probe` (`475ff9b`) uses `--bd-zones` only for CLV; CAV angular sampling is controlled by `--ranges`, `--max-targets`, and `--reps` (e.g., `--ranges 0-12199968 --max-targets 48 --reps 48`).
2. **`target_reached` does not mean usable coverage:** Always inspect `fit.coverage.measured_intervals_mm`, `fit.state_check`, `reserved_lba`, and `disc_identity` guards before exporting. Never splice gaps, edit sample records, or pass `--force`.
3. **Do not burn extra calibration discs:** Re-measure the **same** recorded calibration disc (read-only) when improving angular coverage. Only recalibrate if you change writer, firmware, media ID/batch, recording mode, or bridge.

See [docs/blu-ray.md](blu-ray.md#remeasure-an-existing-calibration-disc--read-only) for the exact read-only CAV measurement commands.

---

## 5. Unspared BD-R SRM Burning Traps (`growisofs` & Spare Areas)

**The traps:**
- Formatting a BD-R with default defect management allocates Inner/Outer Spare Areas (`ISA0`/`OSA`) and remaps clusters via the Defect List (`DFL`), shifting `LBA 0`'s physical sector number (`PSN`) and breaking track registration across the entire disc.
- Many guides assume `growisofs` requires an ISO 9660 (`CD001`) filesystem wrapper, tempting people to wrap `user.bin` inside an ISO (which shifts every sector offset!).

**What works (`tools/burn/bd_burn.py`):**
- Always use a **blank, unformatted single-layer BD-R SRM** (`0x41`, `NWA = 0`) and pass `-use-the-force-luke=spare:none -dvd-compat -Z /dev/sr0=user.bin` to `growisofs 7.1`. (In `growisofs 7.1`, `CD001` checks run only on `-M` multi-session appends, never on `-Z` at `seek == 0`, so raw `user.bin` streams directly via `builtin_dd obs=32k`.)
- Leave `19,392` spare lead-out sectors (`12,200,000` recorded sectors on a `12,219,392`-sector blank).
- Run `python3 tools/burn/bd_burn.py preflight` before writing and `verify-disc` afterward to confirm:
  - SCSI `DDS` (`Format 0x08`): `LBA 0 PSN = 0x100000`, `ISA0 = OSA = ISA1 = 0`, `defect_list_psn = 0`
  - SCSI `DFL` (`Format 0x09`): empty (`0` remapped clusters)
  - Bit-exact readback on sampled sectors **and** whole RUBs (`32` contiguous sectors via `SCSI READ(12) FUA`)

---

## 6. Optical Verification Traps (Don't Fool Yourself!)

1. **A handheld phone camera with its built-in flash lies about asymmetric benches:** Because the phone LED sits `~1 cm` from the lens, a close-up (`10–15 cm`) sweep probes `f_r ≈ -1.0..-1.35 cyc/µm` and completely misses an asymmetric bench (such as Compass V's `11 cm` lamp / `74 cm` eye or Compass VI's `19 cm` side lamp / `35 cm` eye). Always separate the light source from the camera/eyes and place both at the designed coordinates.
2. **Equal `50%` HIGH density does not hide a symbol:** In Compass 02, blank tiles and stroke tiles both had exactly `50%` HIGH cells, yet the combined `L + R` shapes were statically visible because the shuffled background transitioned `~50%` of the time vs `5.5%–11.6%` inside strokes. Always audit transition rates and never claim parallax from a single static photo.
3. **Bake objective diagnostic controls onto every disc:**
   - **Exclusive Left-Eye & Right-Eye stars** inside neutral bezels (confirms real eye switching: when one star lights up and the other goes dark, stereo separation is physically real).
   - **Opposite-disparity Near / Far depth gems** inside fixed bezels.
   - **Unwarped physical pit-length calibration swatches** (`6.0T`, `9.0T`, `10.2T`, `11.5T`, `13.0T`, `14.8T`) to verify spectral response independently of artwork warping.
4. **Prove optical contrast in physical NRZI simulation before burning:** Readback bit-equality proves the drive wrote your bytes, *not* that the disc will diffract visibly. Always verify both bit-exact `17PP` encoding and physical NRZI white-LED spectral replay offline first.

---

## Quick Pre-Burn Checklist

- [ ] Working inside native `6.0T–16.0T` single-pit regime with `6.00T` deep-UV dark field (no `> 16T` envelope carriers, no `47%–65%` matte duty clamp).
- [ ] Trellis DC lock passes `0` flips across `End`/`Pre` variants and `< 0.5%` on `Peak`/`SumSq` (`pytest -q test_trellis_channel.py test_compass06.py`).
- [ ] Spiral fit (`u`, `v`, `bit_nm`, `handedness`) comes from a single continuous measured interval on the **same** drive/media batch.
- [ ] Physical NRZI white-LED replay confirms `> 20:1` diagnostic star isolation and monotonic stereo disparity.
- [ ] `bd_burn.py preflight` passes on a blank, unformatted `BD-R SRM` with `spare:none`, followed by post-burn `DDS`/`DFL` + `SCSI READ(12) FUA` verification.
