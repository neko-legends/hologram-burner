# Compass channel experiment (offline)

**Every NRZI level gate failed.** These are four tests on one unchanged v1 optical mask, not four predictions of brightness. A transition is not a mark level and neither is a measured scattering coefficient. These regular files contain only simulated user bytes. No physical addressing, hardware, material, cross-RUB state, format conformance or optical gain is established.

## Reproduce

Use the pinned Python environment, reference and original [spectrum](spectrum.md) JSON. From the checkout root, in Bash (fresh local paths):

```bash
set -e
D=/mnt/scratch/kai-print-1214
P=/mnt/scratch/kai-bd-ai-1213
py=$P/.venv/bin/python
probe=$P/output/recording/probe/Probe.dll
host=/home/jun/.dotnet/dotnet
work=$D/modulation
export OPENBLAS_NUM_THREADS=1 TMPDIR=$work DOTNET_EnableDiagnostics=0
"$py" -m pytest -q
# Skip if the exact measurement already exists; no overwrite.
"$py" -m hologram.compass_train "$host" "$probe" "$work/train.json"
args=("$D/plate/band" "$D/spectrum/results.json" "$work/train.json" "$work/demo" --first 155830 --count 4 --chunk 2)
"$py" -m hologram.compass_channel build "${args[@]}" --workers 2
"$py" -m hologram.compass_channel verify "${args[@]}" --sample 155831 --sample 155832 "$host" "$probe"
```

For the **separate full job**, set `PLATE` to the completed Compass plate directory (not the two-band fixture) and `OUT` to a fresh output name in a plain existing directory with space for parts and image. Reuse the environment above:

```bash
args=("${PLATE:?}" "$D/spectrum/results.json" "$work/train.json" "${OUT:?}" --first 0 --count 381250 --chunk 128)
"$py" -m hologram.compass_channel build "${args[@]}" --workers 4
"$py" -m hologram.compass_channel verify "${args[@]}" --random 64 --seed 123 "$host" "$probe" > "${OUT}.verify.jsonl"
```

Full simulation requires 163 bands of 576 tracks, 537 samples, clockwise, 12,200,000 sectors and the [master](master.md) coverage checks. Partial ranges allow fewer bands. Require the exact original report and pinned `Probe.dll`; freeze the canonical measurement SHA-256 `3eb954ddf5d87341210b6ba8f08720fbf0400985a414688d2c49e31ec1937ddc` as well as the four ordered pairs. Changed measurements, including harmless differences in floating-point serialization on other systems, require a separate review rather than silent reselection. These are integrity checks, not signatures. The plate manifest and every band are checked, but this does not certify the artwork as Compass. Confirm the intended plate hash separately.

Same stationary local paths, master chunk format, locks, checksums and Linux no-replace publication as the original. Allow **49,971,200,000 bytes** for both full collections of payloads plus plate, logs, metadata and overhead. Repeat an interrupted build with identical args except worker count. Any present parts must validate during assembly. No automatic cleanup after hard interruption. Do not reuse a published output name. Verify from the final `user.bin`, not from the parts. Only a zero exit with the final JSON record completes verification.

## Selection rule, frozen before measuring

Quadrant 0 keeps the original pair. Use `spectrum.candidates()` in order, remove repetitions of earlier primitive periods and exclude the original strings. At both original training PSNs use the first five frames per remaining candidate, stacked in one parity-compensated RUB. Compare mean transition density E and NRZI AC power L through 0.1/T, averaged across addresses. For all ordered pairs of different strings form three shortlists:

1. largest E(high) − E(low);
2. largest L(high) − L(low) (opposite to the old flat ranking);
3. largest absolute L difference among pairs with |ΔE| ≤ 0.015, oriented to positive L difference, to look for a mark effect without a strong edge step.

Keep first nine per list (stable ties). For each list measure nine consecutive 48-frame systematic blocks at each training address and period 420 and 110 T (about 0.032 and 0.122 cycles/µm at T=74.5 nm). Square wave starts HIGH per block. Maximize worst signed transition fundamental for list 1; list 2 maximize worst signed level fundamental if any reaches 0.02 at both periods and addresses, else take greatest flat power difference. List 3 maximize worst signed level fundamental. In each case exclude already selected unordered pairs; first tie wins. No held data for selection. A low-power difference is not a coherent mark response.

## Frozen results

Training PSNs `0x100000,0x345660`; 54 flat blocks followed by zero requests in the unused frames, likewise zero parity requests in the mixed shortlist trials. Training block position and incoming state can confound results. Winners at zero-based shortlist indices 2, 0, 4. Best worst-case level tone on list 2 was only 0.000107; fallback applied. List 3's best worst-case level tone was −0.000664, with training ΔE=0.000983 and ΔL=0.037049. No evidence for coherent level control.

Held first PSNs `0x567880,0x987640`. Each pair separately fills a whole compensated unit for each grating, flat HIGH and flat LOW; also compare same-address SHAKE payload. Use the other grating period as wrong-period control. The tone is twice the mean projection onto sin(2πt/period) over each span's whole-cycle prefix, counting t in T at cell centers from frame 0 sync including sync, no phase fitting. Compare to twice the complex magnitude for each control. Require ≥0.02 and ≥3× the largest control, **every** period × held address × span. No strip test in this new gate; the original spectrum gate is separately preserved. The JSON includes [spectral metrics](spectrum.md) for both signals and per-case payload/reference digests. Systematic = frames 0–431; parity = 432–495.

| index and axis | HIGH | LOW | signed edge range, systematic | signed edge range, parity | flat level low power H/L¹ | edges / levels |
|---|---|---|---|---|---|---|
| 0 +x | `010011101111010101010001101` | `0010` | .07911… .08163 | .09903… .10290 | .02923 / .14968 | pass / fail |
| 1 +y | `00000000001111111111` | `1000` | .07801… .08059 | .09602… .09889 | .03608 / .14921 | pass / fail |
| 2 −x | `1000` | `10` | −.07373… −.07207 | −.09415… −.09077 | .14921 / .01585 | fail / fail |
| 3 −y | `00000001111111` | `10` | .00072… .00101 | .00001… .00037 | .05361 / .01585 | fail / fail |

¹ Systematic at first held PSN, integrated AC through 0.1/T. Ranges span both held addresses and periods. Largest absolute design level tone across these eight cells per pair was ≤0.00175. Quadrant 2 reverses the transition contrast; quadrant 3 is a near-edge-null control. Neither is relabeled a pass.

## Mapping and verification

The physical angle is −360°q with q increasing along the clockwise spiral. Index `floor(0.5−4q) mod 4` gives half-open CCW sectors [−45°,45°), [45°,135°), [135°,225°), [225°,315°). At 315°,225°,135°,45° retain the preceding clockwise sector through equality. The +x seam stays in quadrant 0. Intersect the analytic [spiral arc](bulk.md) at each odd eighth turn with the sorted source centers `962136*rub+2790+1932*f+1.5*(b+preceding_DC+.5)` T. Split even within a byte. Index both patterns by `b % length`, MSB first across the full 155-byte pre-DC frame including BIS. Never restart at a quadrant crossing. Read mask values where HIGH and LOW differ, LOW outside the plate. Scatter to all LDC slots; use [parity compensation](parity.md) including EDC and minimal pair relaxation. No requested BIS, DC, SYNC or guard values.

Verification uses independent turn bisection, quadrature, explicit physical meridians, full-frame bit expansion with DC insertion indices, packed-bit sampling and inverse interleave. Keep the original complete image hash/coverage check, first/last, seam neighbors, user and random samples, probe EDC/RS/BIS/DC/NRZI and source checks, flipped-byte parity test and **separate** synthetic original-pair diagnostic. Additionally sample crossings around the middle of the covered art and cardinal-axis windows over up to 32 neighboring turns. Require all four crossing directions, all eight quadrant × span combinations and multiple rows per axis for full runs. Unsampled bytes are not semantically checked. A partial run may omit regions.

For each RUB report whole and split metrics vs same-address random, plus contiguous quadrant × span metrics (no correlation on constant masks; no AC bin below 10 cells). Whole-RUB correlation can cancel between opposite codes. For each available axis stack use 2641-T windows contained inside a frame area, near turn phase `(-index mod 4)/4`. Use actual cell centers, local spiral angle φ from arc inversion, clockwise `u=r sin φ`, outward `v=r cos φ−mean(r cos φ)`, in µm. Report `|mean((x−mean(x)) exp(−2πi(f_r v+f_t u)))|` without doubling for mask, edges, levels and both random signals, at (−.768,0), (−.768,±.12), (0,.12) cycles/µm. Also split stacks by frame span where available, omitting straddlers from split scores. Sparse rows and small apertures leak spectral power; even one row may be reported and cannot resolve radial selectivity. Axis windows are fixed, not selected to maximize a carrier; they may fall on blank or registration areas. These are software projections, not the 144-track optical replay or a parallax test.

## Two-band readback (old art, **not** the new directional plate)

For the demo above, RUBs 155830…155833 respectively cross 0→3, 3→2, 2→1 and 1→0. Each contains **both** codes even in systematic frames alone. Repeating with `--first 155768 --count 128 --chunk 16`, four workers, and explicit `--sample` for those four addresses gave payload SHA-256 `a90981bf1fec476082477a67664a90807829f2d4470d93b1144b01951c5f9884` (identical with one worker). Among 118 sampled RUBs, median edge low-band correlations per nonconstant contiguous region ≥10,000 T (descriptive filter only, no exclusions from verification):

| quadrant | systematic (regions) | parity (regions) |
|---|---|---|
| 0 | .474 (58) | .617 (34) |
| 1 | .466 (58) | .605 (32) |
| 2 | −.481 (56) | −.661 (33) |
| 3 | .0003 (57) | −.005 (33) |

Absolute median design-level correlation ≤.0013 and absolute median random-edge correlation ≤.0031 across the same groups. Example −x 32-row all-span window at (−.768,0): mask/edge/level amplitudes .05190/.00556/.000064 vs random edge/level .000196/.000268. At (−.768,+.12): .00886/.00185/.000647 vs .000253/.000828. The four local masks differ in this fixture, so do not compare these axis amplitudes as if optical conditions were controlled.
