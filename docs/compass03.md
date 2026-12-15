# Compass 03 — cage-free 4-quadrant 3D & wide-angle test disc (offline)

Compass 03 fixes all three software-verified failure modes uncovered after [Quartet 01](blu-ray.md#quartet-01-physical-result) and [Compass 02](cage.md):

1. **Global 17PP transition-density extremum pair (post-DC aligned):**
   - `HIGH = 1110011101` (`6×2T + 3T`, `E ≈ 0.455`, `L_low ≈ 0.0083`)
   - `LOW  = 0000101011` (`8T + 7T`, `E ≈ 0.149`, `L_low ≈ 0.1898`)
   - Indexed by post-DC bit index `P = b + d(b)` (`bits[P % 10]`) so 2-bit 17PP word alignment stays locked across all 28 DC-control bits per frame.
   - Across held PSNs `0x567880` and `0x987640` at both `420T` and `110T` with full RS(248,216) + EDC parity compensation, signed edge tone doubles vs Q1 (`+0.148…+0.152` systematic, `+0.188…+0.192` parity; `95×–398×` above max control), boosting diffracted edge power by **~3.6×**.

2. **Cage-free `f_r`-detuned OFF apertures with centered illumination:**
   - Every inactive/dark holographic subaperture keeps the panel's **exact tangential frequency `f_t`** (matching along-track 17PP run-length statistics) and detunes radial frequency to **`f_r_off ∈ {0, 1/(2p)}`** (`0` or `1.564 cycles/µm`).
   - Neither `+f_r_off` nor `-f_r_off` enters the 400–700 nm viewing cone.
   - Keeps the light source **centered on axis `(0, 0, 109.6843 mm)`**, preserving high `σ = 1 µm` and `σ = 3 µm` track-slip coherence (unlike the `+8 mm` offset mirror trial in [mirror.md](mirror.md)).
   - Combined with 4-aperture exclusive allocation on band 82's 57 east cube sites through `Probe.dll`, the `0..0.1/T` static cage gap falls **98.5%** (`AUC = 0.54`), while encoded `L + 0.5E` view-separation ratios reach **`30.5 / 41.5 / 46.0`** (coherent), **`21.6 / 42.0 / 28.6`** (`σ = 1 µm`), and **`4.0 / 45.3 / 5.9`** (`σ = 3 µm`) — clearing `≥ 3×` on all three views even at `α = 0.25` and `σ = 3 µm`.

3. **Four progressively richer optical quadrants on one disc** (all sharing centered source `H = 109.6843 mm`, observer `D = 530 mm`, exact 50% duty on every holographic subaperture, and the same 10-bit post-DC encoding):
   - **Q1 (1 pip, East):** Direct cage-free benchmark vs Compass 02 — sharp `L/R` (`±5°`), `↑/↓` (`±5°`), 4-ap 3-view wireframe cube `a/C/b` (`z = -14 mm`), static `L/↑` density controls, and inner/outer grating coupon rings.
   - **Q2 (2 pips, North):** Handheld-friendly wide-window `L/R` & `↑/↓` switches (4-subaperture continuous perpendicular fan at `{-15, -5, +5, +15} mm` → 40 mm wide gap-free viewing window with `9×–166×` contrast at `σ = 1 µm`) + 4-view stereo wireframe cube (`Ex ∈ {-48, -16, +16, +48} mm`, `z = -16 mm`) + static controls + coupon rings.
   - **Q3 (3 pips, West):** Deep multi-plane 3D floating sculpture inside an anchored `z = 0 mm` reference ellipse (`16.4 × 27.0 mm`): floating 4-point star (`z = -10 mm`) + floating tilted wireframe cube (`z = -20 mm`), 4 stereo views (`Ex ∈ {-48, -16, +16, +48} mm`), 4-ap exclusive boost.
   - **Q4 (4 pips, South):** Fixed cage-free 3D AI-chan chibi (SE Dragon-chan, `z = -16..-2 mm`, 4 stereo views `Ex ∈ {-48, -16, +16, +48} mm`) inside an anchored `z = 0 mm` oval frame, using exact 50%-duty 4×4 Bayer spatial dithering (`f_r_off ∈ {0, 1/(2p)}` on dark subapertures — zero flat duty-cycle silhouette).

## Reproduce offline

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=/mnt/scratch/kai-print-1214
P=/mnt/scratch/kai-bd-ai-1213
py=$P/.venv/bin/python
host=/home/jun/.dotnet/dotnet
probe=$P/output/recording/probe/Probe.dll

"$py" -m pytest -q test_compass03.py test_postdc_channel.py
"$py" -m quartet.compass03 "$D/first/measured/summary.json" "$D/compass03/plate" --full --jobs 8
"$py" -m hologram.postdc_channel build "$D/compass03/plate" "$D/compass03/master" \
  --first 0 --count 381250 --chunk 128 --workers 4
"$py" -m hologram.postdc_channel verify "$D/compass03/plate" "$D/compass03/master" \
  --first 0 --count 381250 --chunk 128 --random 48 --seed 123 "$host" "$probe" \
  > "$D/compass03/master.verify.jsonl"
```

Software checks verify geometry, exact 50% duty, static texture suppression, EDC/RS/BIS/DC/NRZI integrity, and scalar transition-model diffraction. Physical visibility on `VERBAT-IMe` BD-R still requires burning and viewing the disc under a centered point light (~11 cm above hub, eye ~53 cm away or phone ~19 cm away).
