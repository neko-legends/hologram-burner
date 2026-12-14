# One-disc BD split timing adapter (optional, GPL-3.0-or-later)

Isolated research tooling, not imported by the burner. Coupled to disc-probe
`475ff9b7f4fe80e1bcad518705925a10cfa17517` (local `/home/jun/git/disc-probe`, see its LICENSE).
`split_geo.py` extracts that commit's package and license into a fresh temporary directory,
adds `split_proof.py` and inserts one call in `geo.Ladder.run` after `tp.setup()` and
before the cache test. It does not install anything or edit the checkout. No arbitrary
command forwarding. Use the supplied Python and the exact original image and sidecar
at `/mnt/scratch/kai-bd-calibration-20261213/bd-calib-verbat-ime-split.{iso,image.json}`.

## Offline acceptance (from this repository root)

Run this standalone fixture explicitly. It needs the local 25 GB capture and is not part of the portable pytest suite.

```sh
/mnt/scratch/kai-bd-ai-1213/.venv/bin/python -B tools/calibration/check_split.py
```

Uses `/mnt/scratch/kai-print-1214/geometry` for temporary files. Reads the whole ISO for SHA-256.
Only an image-backed mock transport is used. The integration test stops at the first cache
command, **not** a simulated timing or export success. Old `summary.json` and `targets.csv`
are copied before the rejection test: even a refused stock CLI export can write diagnostics
next to its input.

## Operator only, after review

Start with the original BD-R in the same drive, keep it inserted, close other drive users.
From this repository root, in Bash:

```bash
set -eo pipefail
adapter=$PWD/tools/calibration/split_geo.py
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
work=$(mktemp -d /mnt/scratch/kai-print-1214/geometry/run.XXXXXXXX)
cd "$work"
DISCPROBE_PLAIN=1 "$py" -I -B "$adapter" --measure-split 2>&1 | tee geo.log
```

The launcher runs `geo --media bd --drive /dev/sr0 --speed 8990 --ranges 0-12199968
--reps 48 --max-targets 48 --host-delay-ms 35 --bd-zones 25 --no-animation`.
Stock Linux SG opens a writable descriptor for SET CD SPEED; these are read-only media
operations, not a read-only file descriptor. No burn/format commands. The stock CLV
probe requires the default one-sector read; **do not pass 32**. Only a measured CAV
handoff reopens the drive for the 32-sector angle ladder. CLV has no release hook.
The proof runs on that second handle, not the preliminary one. No resume, reapply,
simulation, prior targets or saved grant. Keep `geo.log` with the new results.

Inspect the **new** run: require the proof line, CAV, no `stopped`, `target_reached`,
absent identity, only edge reservations, real stable measurements and adequate measured
intervals. A switch to CLV, failed proof, dropped target, speed/state change, missing edge
or failed quality/coverage check is not success. Do not edit the summary or fill gaps.
For a separately confirmed 12,219,392-sector target blank only (not inferred from the
12,200,000 recorded sectors), run unchanged stock export from the same shell:

```bash
mkdir stock
 git -C /home/jun/git/disc-probe --no-replace-objects archive 475ff9b7f4fe80e1bcad518705925a10cfa17517 discprobe LICENSE | tar -x -C stock
set -- "$work"/results/geo-*/summary.json
test "$#" = 1 && test -f "$1" || exit 1
(cd stock && "$py" -B -m discprobe disexport --media bd --geo "$1" --sectors 12219392 --output "$work/new-bd.json")
```

## What is proven

* Byte-pinned sidecar (including types, bounds, no lead or ID, B9/A5 ordering), full ISO
  size and SHA-256. Regenerate the split grid and geometry via `calibdisc`, then use the
  pinned `imagedisc._sector_q` and `bd.masks` as in `imagedisc._job_chunk`, without using
  ISO or drive bytes to generate any picture sector. Compare every 2048-byte sector.
* Require stock `discid.inspect_copies`'s exact all-missing result at 21, 4066400,
  8133152 and 12199168, exact reservations, BD-R SRM setup and fresh capacity including
  block length. Reject any extra layout rather than change unrelated guards. Use stock
  `TimingProbe._read` metadata reads with READ(12) FUA and exact 65536-byte responses.
  Compare the same 380 aligned units to the verified image, including both edge units.
  ISO9660 sectors 16–20 have timestamps and are compared to the pinned original only;
  the **whole** first and last ID units stay protected, including their stock guards.
* `safe_ranges` expands each interior reservation by 3000 sectors, rounded out to 3008.
  Only after **all** reads match, release the two formula-only reservations
  `[4066400,4066432)` and `[8133152,8133184)`. The newly eligible windows are exactly
  `[4063392,4069440)` and `[8130144,8136192)`. No discovery read is a timing point.
  The stock ladder chooses its targets; it need not select those exact LBAs.
* Stock `coverage()` partitions by readable ranges and failed candidates; the old three
  islands cannot be combined after the fact. `_repair_ranges` is for default random DVD
  slots, not explicit ranges; BD does not run the extra `_fill_coverage` pass. `target_reached`
  alone is insufficient. Stock `cmd_disexport` checks 25.8–54.4 mm by default on BD CAV,
  not the whole physical disc. `guide.install_blocker` also checks stopped/changed state,
  BD anchors, rung count and chi-square. No change to any of these checks or algorithms.
  A pass does not establish continuous sampling, full-disc accuracy, grid validation,
  firmware cache behavior or identity of unsampled disc sectors. No live result is included.
