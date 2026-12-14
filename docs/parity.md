# Filling the parity frames (software experiment)

```python
from hologram import parity
user = parity.encode(target, stream)  # bytes, length 65536
user, relaxed = parity.compensate(target, stream)  # same payload + exceptions
```

`target` is a uint8 array of **scrambled** bytes, shape `(248,304)`, including requested EDC and RS parity. If starting with desired frame rows, assign `target.ravel()[recording.permutation()] = rows[:, channel.LDC]` on a C-contiguous target. Do not compact the source bit clock around BIS. `stream` is the uint8 XOR mask, shape `(2052,)` repeated for each sector or `(65664,)` in sector order. This module does not derive masks or addresses. Neither input is modified. `relaxed` is a tuple of `(row, column, XOR mask)` exceptions to requested **RS parity**, not a list of changed user bytes.

## Construction

1. Linear scrambled data offset `k` is row `k % 216`, column `k // 216`, not the row-major coding fixture. Two adjacent 2052-byte sectors occupy exactly 19 columns. The RS root 1 implies that XOR of systematic bytes equals XOR of parity bytes per column. The EDC polynomial has factor x+1, so every valid unmasked sector has even bit count. Thus requested parity XOR mask must have even bit count **within each pair**. A repeated mask cancels. Checking just the global count misses pairs of odd pairs. For each odd pair `p` flip the LSB requested at `(216+2*p, 19*p+9)` before solving. This meets the lower bound of one bit per incompatible pair; no claim of minimum systematic changes.
2. In each column choose 32 pivot bytes. Four phase turns across 19 columns stagger the rows; no pivot is an EDC byte. Compute the RS parity defect and multiply by the inverse of the pivot submatrix to cancel it. GF products are cached as packed 32-byte vectors. The same 19 inverses serve all pairs.
3. Remove the mask and compute both sector EDC residues. Each spare byte plus its 32 pivot corrections is an RS null move. Include a spare in the split column to transfer oddness between sectors. Tabulate the response to each spare bit as a 64-bit pair of EDC residues. All are even (multiplication by x modulo the EDC polynomial preserves parity). Adding one odd sentinel and solving for all 64 unit vectors proves the moves span the full 63-dimensional even subspace or initialization fails. Cache the resulting patches indexed by eight residue bytes. A nonzero sentinel at runtime is an error. Apply the patch only to user positions and return **only** user bytes. Forward encoding regenerates the desired EDC and the parity with the reported exceptions. No BIS, DC, EDC or RS output slot is written by the solver.
4. Across systematic frames 0–431 the eligible set covers 16 or 24 of 152 LDC slots per frame, never adjacent within a frame even cyclically. Not every eligible byte must change. Frames 432–495 preserve all requests except at most one bit per frame. The pattern repeats; this is not a claim of spectrally white error.

## Reproduce

From the checkout root with the pinned requirements and the optional [isolated reference probe](../tools/reference/README.md):

```sh
python -m pytest -q test_parity.py
OPENBLAS_NUM_THREADS=1 python -m hologram.parity "$HOME/.dotnet/dotnet" /absolute/path/to/Probe.dll
```

The CLI times one cold call after import and 1000 warm scalar calls cycling 32 seeded random targets and repeated masks. `projected_s` scales warm time to 381250 units, excluding mapping, reference, I/O and all other work. One local run took 0.072 s cold, 1.711 s warm total (~652 s projected); not a full run.

The probe supplies the mask and independently re-encodes each payload at first PSNs 1048576, 5666944 and 9991744. Check full sector bytes, scrambled order, BIS placement, RS generation and Horner syndromes, plus requested EDC and relaxed parity on the design. Flip one user bit and re-encode: still valid for that payload, rejected for the original, with changed RS parity. The tone alone cannot detect this corruption.

Use a 420T square grating, first 42 of every 84 consecutive 5T samples HIGH from unit origin. At each estimated source center (including DC displacement), index HIGH `010011101111010101010001101` or LOW `0010` by frame-local bit number modulo string length, including BIS positions before discarding their requests. Measure reference transitions including SYNC, separately from the beginning of each span through its last whole 420T cycle by length. `signed` is twice the mean product with sin(2πt/420) at unit-relative cell centers; `amplitude` is the corresponding complex magnitude. `min_frame` is the minimum signed projection over individual 1932T frames after removing each frame's mean. Require positive projection in every design frame, span signed tones above flat LOW, random and wrong-period (360T) magnitudes, and parity signed tone above the direct parity magnitude.

| First PSN | Direct 0–431 | Corrected 0–431 | Direct 432–495 | Corrected 432–495 |
|---:|---:|---:|---:|---:|
|1048576|0.10162|0.08155|0.00152|0.10178|
|5666944|0.10163|0.08160|0.00173|0.10212|
|9991744|0.10164|0.08109|0.00183|0.10207|

Signed transition tones only. Direct assigns systematic user positions without compensation. The hole closes on this grating **at a cost in systematic tone**; a residual gain step remains. Six incompatible pairs (4, 10, 11, 13, 14, 15; zero-based) at each PSN. No optical, alias-suppression, hardware, cross-unit or format-conformance conclusion follows from a single reference implementation.
