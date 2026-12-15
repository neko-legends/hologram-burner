# East cube mirror experiment — offline only

## Locked before scoring

Nine sites: nearest east aCb grid center (Euclidean mm, ties by band then tile) to each point in {32,36,40} × {−23,−19,−15}, independent of stroke and replay. At every site force blank, a, C, b and aCb. Compare historical `compass.tile` at the actual membership under historical centered illumination with the same membership under the new design. Also regenerate mirror blank/C with centered source for a negative control. No tuning on these sites.

For each of a,C,b use the arithmetic mean over all nine sites of the singleton at its own eye. Require ≥25×10⁻⁶ and ≥10 times **each** of blank and the two competing singletons there and that singleton at each other eye (ratios of means). At σ=1 µm require ≥12.5×10⁻⁶ and ≥3 times each. Both gates, all eyes, full 4096 paired flat rays required. Report the first 2048 separately and worst individual sites; σ=3 µm and independent tracks are stress controls only. Shared and actual states are not singletons for scoring.

## Method and reproduction

From the repository root, with a **fresh** output path and the measured summary pinned by SHA-256 in `quartet.stealth_replay.FIT`:

```sh
D=/mnt/scratch/kai-print-1214
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$D/mirror"
taskset -c 0-5 "$py" -m pytest -p no:cacheprovider -q test_mirror.py test_compass.py test_stealth.py
taskset -c 0-5 "$py" -m quartet.mirror "$D/compass02/measured/summary.json" "$D/mirror/scores.json"
```

Exit success means the survey ran; `passed` in JSON tests the two mean gates. `sites[].states` includes packed SHA-256 and raw powers; `summary.{half,full}` gives means, per-view ratios (`state@eye` identifies the denominator), and worst cases by band/tile. The output is exclusive-create, not resumable.

Use [Compass](compass.md) data-side grid (clockwise, seed 123), layout, pupil centers and z=530 mm. Shift the 3 mm diameter source to (0,+8,109.6843) mm for **both** design and replay. For each site seed once, draw one phase per aperture regardless of membership. At 556 nm balance a curved grating for a, C, b, C respectively. Keep ON; for OFF reverse all 537 samples in every row together before clockwise MSB-first packing. The fourth is always OFF. No row permutation or noise switch. Tangential position is odd and sag even, so this reverses the tangential carrier without reversing the radial one. At the selected sites all three design tangential frequencies are positive, unlike centered C at zero tangential frequency (not zero radial frequency). Even with centered C, discrete half-selection can split a tied mirror pair, so byte equality is not guaranteed.

Unpacking shows why this removes a cue: each aperture retains 38,664 HIGH, each track retains every undirected lag count, and each pair of tracks retains its same-column pair counts summed over columns. Tests force all eight memberships and explicitly count lags at 79/98, where historical shuffled vs lit changes the one-step along-track rate by >0.25 in each of the first three apertures. **Not** invariant: diagonal orientation, correlations across aperture boundaries, or necessarily anything after channel encoding.

Replay uses `compass_replay.power` on packed bytes: unpack, remove aperture means, direct curved DFT normalized by aperture sample count, average four intensities. Paired scrambled Sobol seed 813, uniform-area source and 4 mm pupil, flat 400–700 nm. For each ray, mix coherent and independent (sum squared track amplitudes) powers with weights η and 1−η, η=exp[−(2πσ q_t/λ)²], before averaging. Large tangential frequencies lose coherence first. Within-row sag can keep independent powers slightly different after mirroring. `old` is historical `compass.tile` generated here, not read from media; only `old`, `centerBlank`, `centerC` use centered illumination.

## Results — nine paired sites, exact alignment

**Mean gates pass, but local rejection fails at 60/99.** Each cell gives singleton target power ×10⁶ / smallest of five mean ratios. Stress modes are not passes.

| rays / mode | a | C | b |
|---|---:|---:|---:|
| first 2048 coherent |127.30 / 119.46|121.58 / 28.16|133.99 / 31.04|
| 4096 coherent |144.54 / 134.87|144.85 / 32.15|159.25 / 35.34|
| first 2048 σ=1 |114.67 / 9.02|89.31 / 6.93|57.44 / 4.46|
| 4096 σ=1 |130.01 / 10.35|104.03 / 8.17|66.90 / 5.25|
| 4096 σ=3 |64.90 / 2.08|33.71 / 1.08|13.23 / 0.42|
| 4096 independent |23.22 / 0.73|31.65 / 0.995|13.23 / 0.42|

At 60/99 full coherent blank@b and C@b reach 26.45 and 26.69 ×10⁻⁶. C@C/C@b is only 5.44 and b@b/C@b only 7.17 (first half 4.45 and 6.26). The weakest full coherent target is a at 72/122 (134.26 ×10⁻⁶); at σ=1 the weakest is b at 109/120 (60.50 ×10⁻⁶), worst ratio b at 60/99 (4.18). At σ=3 and independent the worst ratios are b at 72/122 (0.32 and 0.31); b is brighter at C. Half vs full shifts warn against claiming convergence.

Full coherent means ×10⁶ in a,C,b order: blank (0.47,0.37,4.12), shared all ON (145.18,145.81,155.77). Actual membership mirror (48.95,64.49,21.47) vs historical (59.39,90.42,21.11) mixes differing memberships and illumination; not a gain estimate. Centered negative: blank@C and C@C both 395.36 ×10⁻⁶ to two decimals. Mirroring alone cannot turn that order off.

This is a sparse binary-envelope calculation, not a reconstructed image, physical inference about the reported bars, or a guarantee against other static cues. No channel encoding, fabrication or burn approval. The new source geometry and masks do not apply to the existing disc.
