# Unspared BD-R SRM Preflight, Burn, and Verification Tool

`tools/burn/bd_burn.py` is a zero-dependency Linux CLI for verifying that the optical writer and media match the exact unspared single-layer BD-R SRM layout required by `hologram.master` (`LBA 0 -> PSN 0x100000`, `ISA0 = 0`, `OSA = 0`, `DFL = empty`, raw 2048-byte user sectors with no ISO 9660 filesystem wrapper).

## Hardware-Verified Recording Mode (HL-DT-ST BD-RE BH12NS30 + growisofs 7.1)

Verified read-only on Calibration #1 (`VERBAT-IMe`, `12,200,000` sectors burned with `growisofs -use-the-force-luke=spare:none -dvd-compat -speed=6 -Z /dev/sr0=<image>`):

- **SCSI `READ DISC STRUCTURE` Format `0x08` (DDS):** `LBA 0 PSN = 0x100000`, `Last User LBA = 12,219,391`, `ISA0 = 0`, `OSA = 0`, `ISA1 = 0`, `defect_list_psn = 0`.
- **SCSI Format `0x09` (DFL) & `0x0A` (Spare/PAC):** empty (`0` remapped clusters).
- **Bit-exact read-back:** sampled sectors across LBA `0..12,199,999` matched bit-for-bit.
- **Raw non-ISO9660 images (`user.bin`):** verified in `/usr/bin/growisofs` 7.1 that `CD001` checks apply only to `-M` / multi-session appends (`seek != 0`), not `-Z <drive>=<file>` (`seek == 0`), which streams raw bytes directly via `builtin_dd obs=32k`.

## Usage

### 1. Read-only preflight before burning
```bash
python3 tools/burn/bd_burn.py preflight \
  --drive /dev/sr0 \
  --image /mnt/scratch/kai-print-1214/first/master/user.bin \
  --sha256-file /mnt/scratch/kai-print-1214/first/digest.sha256 \
  --expected-mid VERBAT-IMe \
  --speed 6
```
Exits `0` only when the image size/digest pass and `/dev/sr0` holds an unmounted, blank, empty-session `BD-R SRM` (`0x41`) matching `expected-mid` with `NWA = 0` and at least `sectors + 19,392` free blocks.

### 2. Burn (explicit confirmation required)
```bash
python3 tools/burn/bd_burn.py burn \
  --drive /dev/sr0 \
  --image /mnt/scratch/kai-print-1214/first/master/user.bin \
  --sha256-file /mnt/scratch/kai-print-1214/first/digest.sha256 \
  --expected-mid VERBAT-IMe \
  --speed 6 \
  --log /mnt/scratch/kai-print-1214/first/first-print-burn.log \
  --eject \
  --yes-write
```

### 3. Read-only post-burn verification on a recorded BD-R
```bash
python3 tools/burn/bd_burn.py verify-disc \
  --drive /dev/sr0 \
  --image /path/to/image.bin \
  --expected-mid VERBAT-IMe \
  --samples 32
```
