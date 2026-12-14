# Offline compensated master simulation

This Linux CLI makes a **regular user-byte file**, not channel marks or a filesystem. Geometry and addressing are unverified. The [spectrum](spectrum.md) **levels proxy failed**. Reference transitions are not brightness. There is no physical or independent standards validation.

Use Python 3.13, the project requirements, a [v1 packed plate](bulk.md), the measured JSON from `hologram.spectrum` and the [separate reference](../tools/reference/README.md). From the checkout root, for the two experimental bands:

```bash
export OPENBLAS_NUM_THREADS=1
D=/mnt/scratch/kai-print-1214
P=/mnt/scratch/kai-bd-ai-1213
py=$P/.venv/bin/python
# NEW output directory names in an existing plain directory
for row in 'art 155830 4 2 155831 155832' 'join 156874 3 1 156875 156876'; do
  set -- $row
  out=$D/master/$1
  args=("$D/plate/band" "$D/spectrum/results.json" "$out" --first "$2" --count "$3" --chunk "$4")
  "$py" -m hologram.master build "${args[@]}" --workers 2 || exit 1
  "$py" -m hologram.master verify "${args[@]}" --sample "$5" --sample "$6" \
    /home/jun/.dotnet/dotnet "$P/output/recording/probe/Probe.dll" || exit 1
done
```

Use new names for repeats; `verify` alone needs only the published directory, inputs and reference. Counts and absolute addresses are in 32-sector RUBs. The two examples are **partial demos**; the latter includes the seam within RUB 156875. Every declared band must pass the plate checks and the end arc must fit the specified spiral. Only the entire interval `[0,sectors/32)` with radial coverage including 26.52–55.78 mm is labeled a full simulation. This checks input extents, not the actual contents or registration of the artwork. LOW outside the bands. The geometry, seed, handedness and sectors come from the supplied plate, not an independent calibration.

## Data path

The supported spectrum contract is the measured winner `010011101111010101010001101` / `0010` at 420T (also the pair in the separate parity diagnostic). Recompute training selection, held and strip gates from the reported metrics; require the documented indexing and thresholds, edges true, levels false. This is not a rerun of training. Spectrum and plate JSON SHA-256s bind the run to the exact supplied inputs, including band hashes. Absolute PSN = `0x100000 + 32*rub`. Frame-local b=0…1239 includes BIS; sample only differing LDC bits at `962136*rub + 2760 + 1932*f + 30 + 1.5*(b + preceding_DC + .5)` T. Scatter into all 248×304 natural slots, **including** requested EDC and parity. [Pair compensation](parity.md) trades selected systematic positions for the requested EDC and parity, relaxing one parity bit per incompatible pair. Only the 65,536 user bytes per RUB are serialized. No BIS, DC, sync, guard or link control.

`OUT.parts/run.json` pins the range, chunking and inputs. Each `rub-NNNNNNNN` directory contains `user.bin` and `meta.json` with absolute start, sector, PSN, relative byte offset, size and hashes. Repeat an interrupted build with identical inputs and arguments (worker count can change). Missing chunks are computed independently. Assembly requires exactly the expected chunk names, addresses, lengths and checksums; a damaged part is an error, not overwritten. Resume validates existing parts during assembly, so errors can surface after missing parts have been generated. No append or manual chunk list. The published directory contains `user.bin` and `manifest.json` (ordered coverage, input identity, limits, per-chunk and whole SHA-256). Sector k starts at `2048*(k-32*first)` bytes. Existing output is refused even when empty. Linux `renameat2` no-replace publication, directory lock, trusted stationary local paths only; no symlinks, `..`, device destinations or file aliases. Not crash-durable: hard interruption may leave unpublished temporary directories. Checksums are not signatures.

The parent validates all bands once. Spawned CPU processes reuse their mapper and cache the current band/track across jobs. Bound queued work to four chunks per worker per batch; workers stream payloads directly to parts. Memory includes per-worker band/turn, arrays and solver, plus metadata proportional to chunk count. Assembly streams in address order. Space for 12,200,000 sectors: 24,985,600,000 bytes each for parts and image (49,971,200,000 combined), plus manifests, plate and filesystem overhead. Parts remain after publication. Fresh 256-RUB demo starting 155830, four workers, 32 RUBs/chunk: 2.254 s including validation and assembly (~113.6 RUB/s); not a sustained full-run estimate.

## Checking the bytes

`verify` checks the entire file's length and hashes against regenerated coverage and supplied inputs, then seeks into **that file**. First and last, each in-range band boundary and neighbors, repeatable absolute `--sample` values, and `--random` random addresses without replacement (default three or all if fewer, `--seed 123`) are checked as whole RUBs. The verifier uses independent quadrature for turn anchors, local Newton inversion, scalar boundary checks, packed bit extraction, DC positions and inverse interleave. Tested for BD-scale geometry on x86 extended precision; not designed for extreme pitch/radius ratios. The pinned probe supplies the entire mask and re-encoded LDC. Check sector bytes, pair relaxation coordinates, untouched source positions, EDC, RS syndromes, DC order and NRZI via the existing APIs. Reuse the solver only to additionally pin the exact choice of free bytes. A flipped input bit must change the probe parity. Not exhaustive semantic verification of unsampled RUBs.

Stdout is JSON lines. For the entire frame area (including SYNC), systematic frames 0–431 and parity frames 432–495 separately, compare a same-address SHAKE control and design to the actual cell-center mask. Report transition and level low-band correlations, signed fundamental projection at the strongest in-band mask bin, constant frame counts and nonconstant frames with nonpositive raw transition covariance. Constant spans have undefined correlation, not a pass. The final record includes a **separate synthetic** 420T probe comparison against direct, flat, wrong-period, random and corrupted cases. It is not an image measurement. Only a successful exit completes verification.

For the two demos above, all seven sampled RUBs had nonconstant masks in both spans. Systematic edge correlations ranged 0.456–0.480, parity 0.414–0.646. Whole-frame-area level correlations stayed within ±0.001. At 156875, systematic/parity edge correlations were 0.477/0.641 against −0.001/−0.005 random. Some frames were constant or showed nonpositive covariance; the result is not uniform. No physical transfer model, cross-unit channel test or optical reconstruction follows from these software checks.
