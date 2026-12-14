# A source pair for an edge-density grating, not measured brightness

Run from the repository root in the Python environment with the [isolated pinned reference](../tools/reference/README.md) built. No hardware, sector files or upstream code in Python. Example with the research fixtures:

```sh
P=/mnt/scratch/kai-bd-ai-1213
O=/mnt/scratch/kai-print-1214/spectrum
mkdir -p "$O"
export TMPDIR="$O" OPENBLAS_NUM_THREADS=1
"$P/.venv/bin/python" -m pytest -q
"$P/.venv/bin/python" -m hologram.spectrum "$P/aligned/check-deepseek/experiment.npz" "$HOME/.dotnet/dotnet" "$P/output/recording/probe/Probe.dll" > "$O/results.json"
```

The JSON includes the chosen strings, training comparisons in candidate/pair order, per-address held measurements, pass flags and SHA-256s. The levels hash covers the full unit (one byte per T, no Guard3); transition hash covers all 496 frames including sync. A failed proxy is data, not a CLI error. Invalid reference checks raise errors.

## Bit contract and selection

For the supplied probe: `high_bits=010011101111010101010001101`, `low_bits=0010`. For source bit b=0…1239, MSB first across the scrambled interleaved 155-byte row **including BIS**, before DC insertion, use `int((high_bits if mask else low_bits)[b % len(chosen_string)])`. Restart phase each frame, not each mask sample or run. The §19 source-center estimate is `30 + 1.5*(b + preceding_DC + .5)` T from frame start. Only writable systematic bits are set by XOR against the probe mask; EDC, parity, BIS, DC and sync are not targeted. Base payload = SHAKE256 of ASCII `neko-spectrum:<decimal PSN>`, 65536 bytes. Every trial uses the full encoder; check EDC, systematic bytes, RS parity/syndromes, BIS insertion, DC order, sync/17PP, interior runs and continuous NRZI across frames. This checks consistency, not independent format conformance.

* Training first PSNs 0x100000 and 0x345660: pack 64 strings (all lengths 1–4, equal runs of 3–16, SHAKE strings of lengths 13–32; includes redundant periods) into consecutive five-frame blocks starting at frame 0. Rank by mean transition density across addresses. Cross top three with bottom three. In new units at the same addresses, measure these nine pairs in consecutive ten-frame blocks, each starting HIGH, alternating every 210T. Maximize worst training signed edge fundamental; first tie wins. Block position and incoming state can confound ranking. No optimization over held data.
* Frozen pair: first PSNs 0x567880 and 0x987640. Apply a 420T (84 × 5T) square grating starting HIGH at frame 0 sync, uninterrupted through frame boundaries. Compare with identically addressed unconstrained random payload, flat HIGH, flat LOW, and 210T-period grating. Measure **all** frame cells including sync and indirect parity effects, not run-in/out. `parity_only` isolates frames 432–495 (LDC parity plus BIS/DC/sync).
* Also test `masks[4,0,71:74]` individually at nearest-turn addresses with offsets −1, 0, +1, centered as in `recording.locate`. Reference is each 537-sample strip expanded to 2685 T cells, including any sync; first cell center at or after the left boundary. Compare to random at the same PSN. Not a joint multitrack fit.

## Diagnostics and outcomes

`edges` is the transition entering each cell, `levels` the binary NRZI level. Mean = edge density or level occupancy. For each, subtract mean, take rectangular-window rFFT divided by length, square magnitudes, double non-DC/non-Nyquist bins. Report power through 0.1 cycles/T (5T Nyquist, excluding DC), strongest bin there, and remaining power; bin frequency = bin index / cells. `low_correlation` compares the inverse low-band signal with the centered, unfiltered target at zero lag (null if undefined); `class_delta` is raw target-true minus target-false mean. Tone amplitude = twice normalized DFT magnitude at 1/420 cycles/T over the longest whole-cycle prefix; `signed` projects that phasor onto the target fundamental. Broadband low power alone cannot identify a grating.

Heuristic gates, not optical thresholds: signed ≥0.02 and ≥3× largest control magnitude on **each** held address; on **each** strip require correlation ≥0.1 and greater than absolute random correlation. No lag, gain or polarity fit.

| First PSN | Signed edge tone | Largest control magnitude (edges) | Signed level tone | Edge correlation, parity region |
|---:|---:|---:|---:|---:|
|5666944|0.08953|0.000295|0.000271|−0.00475|
|9991744|0.08949|0.000302|−0.000139|−0.00216|

At 5666944 flat HIGH/LOW edge densities were 0.33246/0.19340; level low-band powers were **0.02630/0.16341**, opposite the edge ranking. Grating/random edge low-band powers were 0.01347/0.01369 despite the strong coherent tone. Strip correlations (tracks 71,72,73) were 0.607/0.656/0.643 for edges vs −0.136/0.030/0.026 random; levels −0.005/−0.015/0.012 failed. The edge gate passes, but parity regions lose modulation, and neither level occupancy nor a measured optical field supports calling HIGH bright. Edges would need a physical scattering model; mark shape, phase, optical transfer, real addressing/remapping, drive balancing and write strategy remain unknown. No parity compensation, cross-unit state, inverse decoder, RMTR certification, 2D replay or drive calibration here.
