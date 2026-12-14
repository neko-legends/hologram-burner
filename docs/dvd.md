# DVD picture discs — separate from the Blu-ray solver

A DVD picture uses contrasts between recorded patterns to make artwork visible on the **data side** under suitable light. It is not ink printing, a normal playable movie, or proof of full-parallax 3D. The physical DVD workflow below uses [disc-probe](https://github.com/Ashley-QwQ/disc-probe), not the `hologram` Python package. Do not feed the BD model, sector count or track pitch to a DVD generator.

## Tools and working folder (Linux)

Use a compatible optical writer with reliable power and USB/SATA connection, and single-layer blanks from the same batch. Plan on separate measurement, validation grid and art discs. A known good calibration disc can be reused for measurements. Changing batch, writer, bridge, read or write speed calls for fresh checks. A matching media ID alone does not prove a matching batch.

Start in the repository root with the virtual environment from [the build guide](build.md). Install `dvd+rw-tools` through your OS if needed. Use a fresh session folder on a volume with space for several 4.7 GB images. The following pins the external CLI without modifying an existing checkout:

```bash
git clone https://github.com/Ashley-QwQ/disc-probe.git ../disc-probe
DP=$(realpath ../disc-probe)
REV=475ff9b7f4fe80e1bcad518705925a10cfa17517
if [ "$(git -C "$DP" rev-parse HEAD)" != "$REV" ]; then
    git -C "$DP" worktree add --detach "$DP-pinned" "$REV" && DP="$DP-pinned"
fi
test "$(git -C "$DP" rev-parse HEAD)" = "$REV" || exit 1
export DP
export PYTHONPATH="$DP${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
command -v dvd+rw-mediainfo growisofs
python -m discprobe --help
mkdir -p "$HOME/optical-lab/dvd/iso"
cd "$HOME/optical-lab/dvd"
```

If the checkout already exists, skip cloning. If `$DP-pinned` already exists, select and verify that checkout instead of overwriting it. Record your exact revision. Consult the [pinned manual](https://github.com/Ashley-QwQ/disc-probe/blob/475ff9b7f4fe80e1bcad518705925a10cfa17517/docs/MANUAL.en.md) and each command's `--help`. The external tool writes results relative to the current directory. For a practice run without hardware use `python -m discprobe geo --media dvd --sim cav --ranges 0-2295088 --out sim-dvd`. Do not use simulated geometry for media.

## 1. Identify the drive and measure the blank

These commands are read-only. A status query can retract an open tray on Linux. Let the operator handle the tray; never eject during a job.

```bash
lsblk -S -o NAME,TYPE,VENDOR,MODEL,REV,TRAN
DRIVE=/dev/sr0   # example only; verify which optical drive you own
python -m discprobe info --drive "$DRIVE"
dvd+rw-mediainfo "$DRIVE"
```

Confirm the correct device and firmware, disc family, blank/empty status, next writable address zero, start at zero, free sectors and supported speeds. Require an unmounted, idle drive with ordinary device permissions. If a field is unexpected, stop. Record **blank writable capacity**, not the readable size of a blank (often zero). Our MCC/004 DVD+R had 2,295,104 sectors of 2,048 bytes; other discs may differ.

## 2. Make a calibration image on disk

Use the number measured on your blank. This example assumes the capacity above. `random` generates a file only, not a physical write.

```bash
SECTORS=2295104
python -m discprobe random --media dvd --sectors "$SECTORS" --output iso/random.iso
```

Before each DVD write, check its own verification record, byte count and blank capacity. Save the digest, preview, manifest, geometry, speed and burn log together. Do not rename another image's verification file or edit its values. This example checks the calibration ISO; substitute the correct path for grid and art.

```bash
python - iso/random.iso "$SECTORS" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); size = int(sys.argv[2])
v = json.loads(pathlib.Path(str(p)+'.verification.json').read_text())
s = p.stat()
if not (v['status']=='passed' and s.st_mtime_ns==v['mtime_ns'] and
        s.st_size==v['size'] and 0<s.st_size<=size*2048 and s.st_size%2048==0):
    raise SystemExit('STOP: stale, incomplete or oversized image')
print('Image length:',s.st_size//2048,'sectors')
PY
sha256sum iso/random.iso
```

**Physical write — irreversible.** Obtain approval for this exact ISO, drive and blank. Recheck the drive just before writing. Use the nearest supported speed to 8× as a starting point, not a promise of reliability. Do not use a write command as a probe. The following is the measurement burn only; run once for an approved blank, never as a retry loop.

```bash
python -m discprobe burn --drive "$DRIVE" --media dvd --iso iso/random.iso --speed 8 --yes-write
```

## 3. Read back and fit the spiral

Let the drive become ready. If the tray opened, reinsert the same disc. Verify closure and length as described below before measuring. Record the read speed separately from write speed.

```bash
dvd+rw-mediainfo "$DRIVE"
python -m discprobe checkburn --drive "$DRIVE" --iso iso/random.iso
python -m discprobe timing --drive "$DRIVE" --media dvd --speed 4x
python -m discprobe geo --drive "$DRIVE" --media dvd --speed 4x --ranges 0-2295088
python -m discprobe results geo
python -m discprobe guide --media dvd
```

The example range is for the recorded 2,295,104-sector disc, stopping one 16-sector block short. Choose only readable ranges on your own disc. Check for CAV (constant angular velocity), jitter, completion status, measured intervals, largest gap, repeat checks, uncertainty and correction validity. A fit alone is not enough. If interrupted, inspect the saved `partial.json` and use `geo --drive "$DRIVE" --media dvd --resume "$GEO"` on that disc, with `GEO` set to the original run directory. If the saved drive, speed or checkpoint comparison fails, use a fresh read run, not modified evidence.

## 4. Validate a grid before making art

Set `GEO` to the **actual complete run directory**. Example only: the whole requested design range must be covered, including the inner radius. Inspect the CLI's advice for the run. Use `--correction "$GEO/correction.json"` on both generation commands only when that measured correction is required and validated. Otherwise omit it. Stop if a needed file is absent or refused.

```bash
: "${GEO:?Set GEO to the accepted DVD run folder}"
python -m discprobe image --media dvd --geo "$GEO" --line-mm 0.3 --r-max 56 --output iso/grid.iso
```

Review the preview. The measurement disc cannot be reused as a blank. After checking verification and **separate approval for the grid**, use the same DVD write procedure with the grid ISO on a fresh matching blank. Check complete session and size, then inspect the data side under a small light near the camera, away from glare. Look for straight lines and spokes across the entire radius and for missing bands. Use `python -m discprobe gridscan --help` for calibrated flatbed scans. Do not treat an angled phone photo as an undistorted scan. If the grid is twisted, revise the calibration, not the illustration.

For a high-contrast grayscale picture, use large shapes; reserve the hub. The external tool thresholds the picture. This is **not** a conversion of the quartet's depth data into a hologram.

```bash
python -m discprobe image --media dvd --geo "$GEO" --picture artwork.png --r-max 56 --output iso/art.iso
```

For experimental color use the separate [disc-colour workflow](https://github.com/Ashley-QwQ/disc-probe/blob/475ff9b7f4fe80e1bcad518705925a10cfa17517/skills/disc-colour/SKILL.md); its appearance depends on camera and flash geometry. Each final burn requires its own preview, record, media recheck and approval.

## Read-back and troubleshooting

- Compare recorded sectors with `ISO bytes / 2048` and confirm **disc and last session complete**. A writer exit code is insufficient. `checkburn` samples data, not every sector and not the visible picture.
- On our LG BH12NS30 a complete 8× calibration write initially gave 96 `2/04/01` responses (becoming ready). A later read of **the same disc** matched all 96 blocks. Do not spend a second blank because of an immediate not-ready sample.
- If there is no medium, a USB reset or a short recording, check the connection and have the operator reload the same disc. Our older USB drive once recorded only 6.54% despite a completion message.
- A pattern disc can be difficult to read. Report matches, differing, unreadable and untested blocks separately. Zero differing blocks does not prove unreadable ones match. If part of the picture is absent, compare the affected sector range to the generated bytes before blaming the artwork. Preserve raw reports; never paper over missing coverage or discard failed samples.
