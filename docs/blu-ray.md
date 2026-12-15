# Blu-ray: calibration, simulation and physical tests

**The first quartet BD-R failed to show visible depth.** The [physical result](#quartet-01-physical-result) is a negative result, not a working print recipe. Do not burn a preview, a data DVD image, an `.npz`, a mask mosaic, an earlier calibration ISO or a normal filesystem containing those files in its place.

## What each stage proves

| Stage | What is checked | Still unknown |
|---|---|---|
| [Color layout and depth proof](build.md) | Four portraits, occlusion and two-axis geometric parallax | Actual brightness, colors, blur and contrast |
| Binary optical simulation | Local grating masks tested with a Fourier calculation on held-out angles | Physical marks, full-area continuity and measured efficiency |
| [Recording-unit probe](../tools/reference/README.md) | Whether specific source bits survive an external reference encoder | Whether their physical spectra are distinguishable through a drive, media and light source |
| Spiral calibration | Where sectors are likely to land | Accuracy outside sampled intervals and across a different batch |
| Physical test | Visible control marks but blurry artwork; no depth reported over the angles tried | Optical transfer, directional contrast and the dominant failure mechanism |

The [published full-parallax method](https://cartelet0423.github.io/BD_Full_Parallax/) uses small directional patches called hogels. The design example uses 537 tangential samples at 5T and four bands of 144 tracks per hogel. `T` is a channel bit length, not a sector size. A binary envelope is **not** a mark stream. The writer accepts 2,048-byte user sectors, grouped in 32-sector recording units. EDC, scrambling, parity, interleaving, BIS, DC control, 17PP and synchronization constrain what can be written. Full-color reproduction is a different problem from angular luminance.

## Prepare a new batch (external tools, Linux)

Use the [Python setup](build.md) and [disc-probe checkout and environment](dvd.md#tools-and-working-folder-linux). Use a **separate BD working folder**. Allow room for a 25 GB image plus test output and any working copies. Keep the original calibration disc: another artwork design does not automatically require another calibration burn. Recheck after changing writer, media batch, recording mode, firmware, speed or bridge.

```bash
mkdir -p "$HOME/optical-lab/bd/iso"
cd "$HOME/optical-lab/bd"
lsblk -S -o NAME,TYPE,VENDOR,MODEL,REV,TRAN
DRIVE=/dev/sr0   # replace with the verified optical device
python -m discprobe info --drive "$DRIVE"
dvd+rw-mediainfo "$DRIVE"
python -m discprobe calibdisc --help
python -m discprobe geo --help
```

Record the vendor, firmware, media ID and spindle, profile, available write speeds, start LBA and writable capacity. This lab's target is a **blank, single-layer BD-R SRM**, empty session, start and next writable address 0. Do not generalize it to BD-RE, formatted/spared media, BD-R RRM or multilayer discs. If the drive is busy, mounted, has an unknown layout, or reports a smaller capacity than expected, stop. Never erase an unexpected disc.

### File generation only

For a *new* measurement disc, use the external tool's `calibdisc`. Example dimensions for our 12,219,392-sector blanks leave 19,392 sectors unused. Confirm the actual blank and required lead-out first. `--split` draws two half-fields for reading twist; without it the pattern is rings and a radial line. Do not expect a picture on either. These are not the same as a DVD grid. Nominal starting geometry is not a measured preset. Record any custom `--r0-mm` and `--pitch-um` values with the image.

```bash
python -m discprobe calibdisc --split --sectors 12200000 \
  --output iso/bd-split.iso --preview iso/bd-split.png
python - iso/bd-split.iso <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
m = json.loads(p.with_suffix('.image.json').read_text())
if (m.get('kind') != 'blu-ray-calibration' or not m.get('split') or
    m.get('media') != 'bd' or m.get('first_lba') != 0 or
    m.get('total_sectors') != 12_200_000 or p.stat().st_size != 12_200_000 * 2048):
    raise SystemExit('STOP: calibration file/manifest mismatch')
print('Split calibration image size OK; not a content or drive verification')
PY
sha256sum iso/bd-split.iso
```

Review the image and manifest and retain a trusted digest. Our example is 24,985,600,000 bytes. `calibdisc` does not provide the DVD picture path's sampling record here. Do not rename a DVD verification record or treat file size alone as approval.

### Physical write — calibration only, irreversible

Only after the operator approves this exact calibration target and fresh blank, repeat the drive checks immediately. Use a supported speed. Do not proceed if the bridge resets, the media has changed, or the writer cannot preserve the unspared layout. Start a persistent log, keep power connected and do not touch the tray until the writer stops. The following is a **manual example for an unformatted BD-R SRM** with `growisofs` 7.1. Its `spare:none` setting prevents automatic spare-area formatting on a blank BD-R; it does not undo existing formatting or prove physical positioning. Do not remove it, add any overburn override, or apply this command to another medium.

```bash
set -o pipefail
: "${DRIVE:?Select and verify the burner first}"
dvd+rw-mediainfo "$DRIVE"
# STOP here and review. Run only the following line after approval.
growisofs -dvd-compat -speed=6 -use-the-force-luke=spare:none -Z "$DRIVE=$PWD/iso/bd-split.iso" 2>&1 | tee bd-calibration-write.log
```

This writes the pre-mastered **image directly**, not a filesystem containing it. The pinned disc-probe `burn` and `image` subcommands advertise DVD and CD only; `calibdisc` and `geo --media bd` are separate features. Check your installed CLI rather than assuming a later manual applies. See the [growisofs 7.1 source archive](https://deb.debian.org/debian/pool/main/d/dvd+rw-tools/dvd+rw-tools_7.1.orig.tar.gz), `growisofs.c` option handling and `growisofs_mmc.cpp` BD formatting path.

After the drive becomes ready, run `dvd+rw-mediainfo "$DRIVE"` again. Confirm both session and disc complete, track starts at zero and recorded size matches the ISO. Read back and compare against the intended bytes where readable. An unexpected reset, short length or unreadable sample is an unresolved result, not permission to retry the burn. A completed session and matching data still do not prove visible diffraction.

### Hardware-verified unspared SRM layout (`tools/burn/bd_burn.py`)

Verified read-only on our HL-DT-ST BD-RE BH12NS30 (`rev 1.00`) + `growisofs 7.1` after burning Calibration #1 (`VERBAT-IMe`, `12,200,000` sectors with `-use-the-force-luke=spare:none -dvd-compat -speed=6`):

- SCSI `READ DISC STRUCTURE` Format `0x08` (DDS) confirmed **`LBA 0 PSN = 0x100000`**, `Last User LBA = 12,219,391`, `ISA0 = 0`, `OSA = 0`, `ISA1 = 0`, and `defect_list_psn = 0`.
- Format `0x09` (DFL) and `0x0A` (Spare) were empty (`0` remapped clusters), and sampled read-back across LBA `0..12,199,999` matched bit-for-bit.
- Binary inspection of `/usr/bin/growisofs 7.1` confirmed `CD001` ISO 9660 checks apply only to `-M` / multi-session appends (`seek != 0`), so raw non-ISO9660 `hologram.master` images (`user.bin`) stream directly via `-Z /dev/sr0=<file>` (`builtin_dd obs=32k`).
- Use [`tools/burn/bd_burn.py`](../tools/burn/README.md) for fail-closed `preflight`, `burn --yes-write`, and post-burn `verify-disc` checks.

## Remeasure an existing calibration disc — read only

**Put the recorded calibration disc in the same drive, not a blank.** Use the same activated environment and `DRIVE` variable as above. First inspect the profile and recorded length. Do not run timing on a blank. For a 12,200,000-sector recorded test the last LBA is 12,199,999. The following example requests a wider range up to one 32-sector unit short of the end. Adjust to your actual readable area. The 48 targets and 48 repetitions are a suggested denser pass, not a guarantee of coverage. Save as a new run, not over the old measurements.

```bash
dvd+rw-mediainfo "$DRIVE"
python -m discprobe geo --drive "$DRIVE" --media bd --speed 2x \
  --bd-zones 25 --ranges 0-12199968 --max-targets 48 --reps 48 --out results
python -m discprobe results geo
```

The drive may take time to settle. For a no-device parser and workflow check, substitute `--sim cav` for `--drive "$DRIVE"` and use `--out simulated`. Never use that fit on hardware.

- **CAV:** rotation period is nearly constant. The pinned CLI switches to the angular method automatically using 32-sector reads. `--bd-zones 25` does **not** mean 25 angular measurements; `--max-targets` controls the angular ladder. Check the reported measured intervals, not only the end points.
- **CLV:** period varies with radius. Track pitch, inner radius and timing offset are not independently established by a single timing curve. Use the split-edge or ring/line observation and the [external calibration manual](https://github.com/Ashley-QwQ/disc-probe/blob/475ff9b7f4fe80e1bcad518705925a10cfa17517/docs/MANUAL.en.md) to resolve scale. Never apply a formatted-disc spare-area correction blindly. A clock angle from the radial-line design is **not** a split-arm measurement.
- **Mixed/unstable rotation or rejected coverage:** stop and investigate. A summary with `target_reached` can still be unusable for an export. Read `failure.json`, `fit.coverage.measured_intervals_mm`, `fit.state_check`, noise and speed warnings. Keep the raw data. Do not merge gaps, alter sample records or force an export. Use another read pass to improve coverage, not another blank.

## Dual-purpose first print

The first artwork disc put test features between the portraits. The [illustrated concept](../examples/quartet/first-print.webp) is a mockup, not an image to write to a drive. [Plate generation](plate.md) adds the controls to the base layout.

| Design element | What to look for | What it could tell you |
|---|---|---|
| Rings and eight straight spokes | With the two orientation dots just left of 12 o’clock, compare where each spoke crosses the inner and outer rings. | A consistent bend suggests angular drift. Check camera perspective and centering before attributing it to the spiral. |
| Graduated bars near the hub and rim | Under the same light, record the narrowest bar that stays distinct at each position. | Vanishing thin bars suggest a contrast or resolution limit. A missing band across several marks also warrants read-back checks. |
| Stars between fixed dots | With the disc and source fixed, move the camera left/right, then up/down. Track the star **relative to the dots**, not the whole frame. | A star encoded at a different depth should show relative motion. A brightness change alone is not parallax. |

For a meaningful experiment, the dots, spokes and bars must stay in the disc plane. Save their intended positions and the stars’ intended depths before encoding. Keep framing, exposure and illumination comparable between shots. A useful control is one star at the same depth as its dots. If that star also appears to move, investigate camera alignment before trusting the others.

A combined print could save a blank **after** geometry and optical contrast are understood. It cannot replace the measurement disc, isolate every source of error, or establish full-disc performance. Use a dedicated grid or a single-carrier test when the failure is still ambiguous.

## Separate check: a conventional BD picture or grid

A single-view test is useful for registration and contrast, but is **not** a full-parallax result. With accepted geometry, use `python -m discprobe disexport --help` and the pinned [BD preset instructions](https://github.com/Ashley-QwQ/disc-probe/blob/475ff9b7f4fe80e1bcad518705925a10cfa17517/docs/MANUAL.en.md). Supply the actual blank capacity for the spiral, the separately justified usable-sector limit for recording, and the exact measured run. Do not pull back a spare area on an already unspared source. Do not reuse another drive's twist, install a rejected preset, or export through a coverage error.

[Disc Image Studio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio/blob/8c29ae93d5a6785f5a754b7e3d4491d6cc2e4e1b/docs/README.en.md) supports conventional single-layer BD designs. Choose Blu-ray, check the imported scale and first data radius, place a high-contrast test grid with an orientation marker in the validated area, and inspect the export preview. Preserve the expected grid and compare inner, middle and outer spokes on the physical disc under a small, fixed light. A wrong angle or invisible pattern requires diagnosis before any further write. This is a separate artifact and a separate decision to use a blank.

## Quartet 01 physical result

2026-12-14, LG BH12NS30 / VERBAT-IMe single-layer BD-R, 12,200,000 sectors, unspared, plate exposure 0.5. Master SHA-256 `2ed5dd8c79449c9816a7d0e3faa844ab115c3b2276a0b9ef519880739f1a1b16`. The later verification matched 53/53 sampled sectors. This is not exhaustive data verification or an optical test. The fresh 48-rung calibration covered 24.00–57.93 mm as one interval (2.057 mm largest sample gap, 0.245° residual RMS); the state check remained inconclusive and the read speed unvalidated. Visible spokes cannot prove micrometre-scale track registration.

**Observation:** the viewer reported no visible depth at any angle tried. In the supplied photograph some spokes, ticks and the flat star are sharp; the portraits and a star intended to appear 6 mm behind the surface are diffuse. The photograph resembles the fraction of HIGH cells per tile, especially around that star. This is consistent with a static density image but does not identify the cause. The actual light geometry and angular response were not measured.

**Gap in the experiment:** we tested the [encoder](spectrum.md) and [binary masks](plate.md) separately. We did not establish that the writer and recording layer turn those patterns into directional light. The first-print model treats the tracks within each subaperture as coherent, without a calibrated mark-edge response, encoded background or partial-coherence term. See [§14](https://cartelet0423.github.io/BD_Full_Parallax/#s14) and [§20](https://cartelet0423.github.io/BD_Full_Parallax/#s20). A transition-density peak alone is not a measured diffraction order.

## Compass 02 physical result

2026-12-14, LG BH12NS30 / VERBAT-IMe BD-R. [Directional layout](compass.md) with [four source pairs](compass-channel.md), revision `7134669`. Master SHA-256 `fa91cb40892dcc5f5c73441808d6fe45904d855e5edeeca28cbec2d07ff62018`. Track 1 contained 12,200,000 sectors. Readback matched 58/58 sampled sectors with no reported remapping. That does not establish what light the recording directs to the eye.

**Negative optical result.** The viewer reported no holographic effect. In the supplied photograph, the large fixed L and up arrow are readable. In a rotated crop of the left quarter, the separate letter box shows the L foot together with the R bowl and leg, and the arrow box shows both heads. The cube is faint. No independent horizontal or vertical switch or stereo depth was demonstrated. One photograph cannot establish an angular response curve or select a winning source pair.

**Equal density did not hide the symbols.** Each switch aperture contains exactly half HIGH cells. But in the packed design, the shuffled background changes between neighboring along-track samples about 50% of the time, compared with about 5.5% for letter strokes and 11.6% for arrow strokes. These are medians over the respective blank and lit tiles in the third quarter, computed on 537 unpacked samples per row with no wrap or padding. Plotting that rate alone reproduces the combined shapes. It is a possible static cue, not a reading of physical marks or proof of the cause. Suppressing that cue cannot by itself recover directional diffraction.

**Offline revision only.** The [detuned background experiment](stealth.md) changes only the blank tiles in the two switch boxes. On all 5,949 tiles in the third quarter’s two boxes, the 1,561 lit tiles remained byte-identical; the new blank medians were 5.43% and 11.56%. The intended views still separate in a coherent mask simulation. If tracks act independently, the separation disappears. This is not a correction to the recorded disc, a change to the historical generator or clearance to write another disc.

### Handheld video: no controlled pass through the target views

A [one-phone simulation](phone.md) suggests sliding a level camera and its LED together about 8–9 mm either side of the center at a height of roughly 19 cm. On an ideal flat reflector the LED reflection is the midpoint of the LED and lens projected onto the surface. The practical landmarks are the **edges of the 15 mm center hole**, not the recording area. The reflection may disappear over the hole. A moving light is not equivalent to observing under a fixed source.

The first 15.8 s handheld video is **inconclusive**. Both heads are visible in the same arrow box in several views. The cube outline appears, but motion relative to the fixed marks was not established. An exploratory glint tracker retained 223 of 474 frames with both a fit to the white hub rim and a compact bright spot. Even its closest tracked spot (10.46 s) was outside that rim. The other frames are unclassified, not negative samples. Tilt and exposure were uncontrolled; there were no defensible pairs of labeled endpoints for a switching measurement. No optical cause or successful encoding can be inferred from this clip.

### The cage on all four cubes

The viewer reports many bars on **every** cube. In a second 34.29 s handheld clip the three-pip quarter is especially legible. Aligning its 11 × 10 mm box to 220 × 200 pixels at 17.98 s gives three bright right uprights near columns 176, 191 and 207, versus 175, 191 and 206 for the three intended views. The three rises are present before local contrast enhancement. These are selected, approximately aligned frames, not controlled viewpoints. The three-pip source pair is not a demonstrated winner.

Each wireframe has four uprights. With no view selection the three projections can contribute **twelve** uprights, some overlapping. There is a way to expose the cage in the saved pattern without evaluating a single viewing ray. See the [four-quarter texture audit](cage.md) and the [east-only mirror experiment](mirror.md). Neither changed the disc or established parallax.

## Before another artwork experiment

Follow the author's [small experiments first](https://cartelet0423.github.io/BD_Full_Parallax/#reproduce). Test along-track and cross-track gratings separately against equal-density scrambled controls. Then try two high-contrast symbols selected by horizontal motion and a separate pair selected by vertical motion. Keep a flat control in frame. Require repeatable independent changes of **which symbol is visible**, not just rainbow or brightness changes. A reduced-depth or 2D image is not a pass.

1. Validate placement over the active area with the same calibration disc. If a new grid or contrast coupon is needed, specify that separate experiment and get its own approval.
2. Establish a HIGH/LOW pattern pair with measured optical contrast. The [compensated master](master.md) improved the transition pattern in parity regions but did not establish optical contrast. Validate known carriers in both axes, with a fixed source and camera and no glare.
3. Check held-out angular response, registration, source/pupil sampling convergence and false depth on flat controls. The example design uses a 3 mm emitter about 109.7 mm above the axis and a 4 mm pupil 530 mm away. This is not a promise of what a handheld flash will show.
4. Recheck boundaries, redundancy, independent decoding, sector count, first/last LBA, closure margin, file digest and mapping. The [offline master verifier](master.md) uses a software reference and sampled units. It does not measure the physical marks.
