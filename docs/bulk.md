# Offline spiral → user-sector chunks

Software experiment only. Constant-pitch, **simulated/unverified** geometry. The files contain just the user bytes of successive 32-sector recording units (RUBs), not channel marks, a filesystem, or a validated physical layout. Use Python 3.13 with the repository requirements on Linux. No reference executable needed to generate chunks.

```sh
python -m hologram.bulk PLATE OUT --first 0 --count 8 --chunk 3 \
  --high-bits 1010011 --low-bits 00101
```

Use stationary local directories (no symlinks, `..`, special files or device paths). Start with a fresh output directory. All three integers are in RUBs: zero-based absolute start, positive length, maximum units per file. This example emits 3+3+2 RUBs. Each `OUT/rub-NNNNNNNN/` is renamed into place as a unit with `user.bin` and `manifest.json`. Offset of sector k (zero based from the start of the modeled zone) is `2048*(k-32*start)` in the containing chunk. PSN starts at `0x100000+32*start`. `OUT/run.json` pins the plate manifest SHA-256, geometry, phase patterns and range. Each chunk repeats these parameters plus its own address, length and payload SHA-256. Stdout: one JSON record per published or verified chunk and final wall/CPU seconds (including input checks).

Repeat exactly to resume; use a different OUT for another range or design. Existing chunks must match metadata, length and digest. Missing chunks are computed from absolute addresses, not previous state. Interrupted staging directories (`tmp*`) aren't published; a hard kill can leave one behind. Atomic visibility, not power-loss durability. Verify before using results; hashes detect accidental changes, not a forged manifest. Assumes trusted local filesystem, no concurrent mutation. A directory lock excludes another writer of this CLI in the same OUT.

## Plate v1

`PLATE/plate.json`: version 1, positive `u` (r₀/T), `v` (pitch/T), `bit_nm` (T in nm), integer `first_turn` ≥0, positive integer `bands`, `tracks`, `samples`, integer `seed`, `handedness` ±1, positive `sectors` divisible by 32 and ordered `rows` with integer `band`, `tiles`, and lowercase file `sha256`. Band i starts at `first_turn+i*tracks`; tile count is `max(1,round(2π*(u+v*(first_turn+(i+.5)*tracks))/(5*samples)))`. Write `band-0000.npy` etc. (NPY 1/2, C uint8 `[tiles,tracks,ceil(samples/8)]`, MSB first, zero padding) before publishing plate.json. All declared bands are checked even on partial runs. Only a band and unpacked current turn need to be cached; switching bands can briefly hold both.

Absolute turn q starts on +x; y points up, angle = `handedness*2πq`. **Both** tile and sample order follow increasing q: the producer has already reversed CCW tangents for clockwise masks. No second reversal. `floor(q)` selects the turn, `floor(fract(q)*tiles*samples)` addresses a flattened, unpadded track. Half-open intervals across every tile and turn, LOW outside the bands. T cancels from the arc in bit units. We integrate `hypot(2π(u+vq),v)` analytically, locate the turn by Newton plus boundary comparisons, and invert a local linear-speed approximation. For speed `2πh`, `h=hypot(u+vn,v/(2π))` at integer turn n, the omitted integrated curvature over one turn is bounded by `2π*v²*(v/(2π))²/(6*h³)` T. Near sample boundaries we bisect against the analytic primitive. Finite precision remains (tested with x86 extended `longdouble`); no model of radial drift. Tests compare against numerical quadrature and scalar root finding.

## Placement and independent checks

Source bit b is MSB-first within the 155-byte frame **before** DC insertion. Each supplied binary string (1–32 digits) restarts at b=0; index by `b % len(pattern)` including BIS positions, not compressed user-bit rank. These examples are test patterns, not a spectral recommendation. Position in T: `962136*RUB+2760+1932*f+30+1.5*(b+dc+.5)`, `dc=max(0,1+floor((b-25)/45))`. The reference may shift physical marks by several T. Only differing pattern bits need a mask lookup. Scatter packed source bytes via the [probe layout hypothesis](../tools/reference/README.md) (`col*216+row`); exclude BIS, rows ≥216 and sector offsets ≥2048. Verify that all 65,536 destination bytes occur exactly once. EDC, parity, BIS, DC, sync, guards and linking are not forced.

Scrambler hypothesis derived from black-box data, not upstream code. Recover systematic bytes of an all-zero payload (zero EDC) from the probe LDC. All 32 sector streams agree within the tested RUBs. Searching 16-bit linear recurrences on consecutive MSB-first bits of the origin prefix `00888d0d2da45e2c` gives feedback `parity(state & 0xd008)` when shifting left. Undo eight clocks from the first two bytes to recover the initial state. Varying individual RUB address bits gives `0x8000 | (RUB & 0x7fff)`; the low byte is emitted before advancing eight clocks. Compute 16 basis responses once, XOR those selected by the seed. Compare the **entire** 32×2052-byte mask with the separate GPL probe, including the 32767→32768 wrap. This is a tested model of one implementation, not normative validation.

## Reproduce the sustained test

Use fresh paths for measurement. The synthetic plate is a signed angular code with tile and track changes, not artwork. Its fit numbers are simulation inputs only. For the final check supply [the separately built probe](../tools/reference/README.md) pinned to `8c29ae9` and its .NET host. Run with assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
python test_bulk.py bench
python -m hologram.bulk bench run --first 106521 --count 1860 --chunk 512 --high-bits 1010011 --low-bits 00101
python test_bulk_reference.py "$HOME/.dotnet/dotnet" /path/to/Probe.dll bench run
```

The last command compares all writable source bits to an independently calculated angular code, checks reference EDC, parity, syndromes, mask and selected DC rows, and traces individual payload positions back through the inverse permutation and scalar arc. It exercises a two-band seam, first/last zone units, random and adjacent addresses, CLI chunk boundaries, same-address SHAKE control and a flipped bit. It does not test optical contrast, adjacent-unit channel behavior or hardware.

Measured on the worker, one process, turns [40000,40576), 576 tracks × 537 samples per tile, all 1,860 wholly contained RUBs, fresh output: 10.91 s wall / 10.78 s CPU, 170.5 RUB/s including validation, hashing and buffered writes. Linear projection at this pattern and density for 381,250 RUBs: ~37.3 min wall, ~36.8 CPU-minutes; **not** a full run. Payload exactly 24,985,600,000 bytes plus manifests, filesystem overhead and input plate (sum of `tiles*tracks*ceil(samples/8)` plus headers). No second complete output copy required. Actual time depends on differing-bit fraction, band sizes, outside-plate area, I/O and system load; preflight reads every band and generation reads touched bands again. No fsync or cold-cache guarantee.
