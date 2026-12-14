# Compass switch blanks — offline experiment only

## Gates fixed before replay

Use all four historical east-quarter probes in each of eight switch memberships (blank, either exclusive, shared per panel). At **every** site compare both counterfactual exclusive strokes and the shared stroke with three blank alternatives at identical coordinates. Also compare the actual four-per-group means. Require byte identity with published samples and unchanged controls/lit, zero padding, exact half per switch aperture. Historical noise must trip the leak detector (absolute along-track one-cell change-rate gap >0.25 at every exclusive comparison).

Candidate screen, no physical meaning: every site vs each stroke must have absolute change-rate gaps ≤0.01 along, ≤0.04 along at lag four, ≤0.13 radial at lag one and ≤0.30 radial at lag two. Include aperture boundaries. Require mean-removed pure tangential power <0.001 at both designed tangential frequencies. For **each exclusive** and each matched site and actual group mean require flat coherent target power ≥0.0001, ≥10× blank at target and ≥10× same stroke at opposite panel eye and opposite stroke at target. Repeat at σ=1 µm with ≥0.00005 and ≥3× each. σ=3 and independent are stress diagnostics, not passes required. Shared strokes should light both, not switch; report separately. No extrapolation to arbitrary eyes, perception, encoded levels or physical success.

## Reproduction

From the checkout, with the original `compass02/measured/summary.json`, `compass02/plate/band-*.npy` and `compass/replay/{replay.json,probes.npy}` under `$D`:

```sh
D=/mnt/scratch/kai-print-1214
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest -q test_stealth.py test_compass.py
"$py" -m quartet.stealth_replay "$D"
```

One writer; reruns replace `stealth/paired.npy` and `stealth/scores.json`. A completed run reports even failed candidates; inspect `summary[panel][variant].passed`, not just exit status. Input fit and replay SHA-256 pinned in `quartet/stealth_replay.py`, probe SHA pinned by replay. Check all historical probes against memory-mapped band slices and controls against `stealth.tile`. Only the two switches are rescored. The NPY axes are `sites` in JSON order, states (noise, flip, shift, first exclusive, second exclusive, shared), 576 rows, 68 bytes clockwise MSB first. One state per site is copied from the actual band after byte comparison. All scoring follows serialization and reload. `summary` includes paired contrasts and absolute feature gaps in panel-filtered site order; `actual` uses ratios of actual membership means, not mean ratios. Zero denominator is null. Powers are raw, not ×10⁶ in JSON.

## Mechanism

`quartet.stealth.tile` delegates everything except empty LR/UD tiles to [Compass](compass.md). The old blank is shuffled exactly half HIGH per aperture. Both alternatives alternate the panel's two carriers across four apertures, using the original curved coordinates, site seed and exact half-selection. `flip` toggles sign with probability ¼ per track. `shift` keeps signed tangential frequency and detunes radial frequency: move the larger magnitude inward and the smaller outward by equal amounts. This approximately preserves mean adjacent-row transitions while moving power away from the intended orders; it does **not** destroy the carriers. LR uses the greater of 30% of the larger magnitude and 46% of the smaller to clear much of the unequal spectral spread. UD uses 0.235 cycles/µm. These are engineering choices, not fitted material properties. Initial independent flips failed radial texture and tangential checks; initial UD shift 0.26 missed the two-row gate (0.30724). Parameters were revised on this cohort, not thresholds. Separate tests include four additional blank sites with both counterfactual strokes and full replay (band/tile 68/1107, 92/1270, 104/40, 60/10), not a blind physical validation.

Use historical flat 4096 joint Sobol samples, all seven eyes, curved mean-subtracted power and independent row-power sum including within-row sag. Both endpoints checked against archived switch replay. For each ray at its own wavelength compute `ft = qt / λ` and §14 `η = exp(−(2π σ ft)²)`; average `η coherent + (1−η) independent` **after** mixing. No mark-width, edge, spectrum weighting or scatter model. No change to [channel results](compass-channel.md); §19 source patterns, encoded transitions and NRZI levels are not these samples.

## Measurements on the pinned cohort

Worst absolute lagged binary mismatch-rate gaps over 16 matched sites × three strokes per panel. No wrap, no padding, average over all valid pairs per tile. `t` is along track, `r` across. Last column is maximum pure tangential coherent power ×10⁶.

| panel / blank | t1 | t4 | r1 | r2 | tangent |
|---|---:|---:|---:|---:|---:|
| LR noise | .45527 | .32251 | .13257 | .41915 | 5.87 |
| LR flip | .00037 | .00149 | .11318 | .36214 | 822.14 |
| LR shift | .00038 | .00152 | .09277 | .17398 | 9.76 |
| UD noise | .38624 | .04293 | .07432 | .49162 | 6.95 |
| UD flip | .00014 | .00057 | .04312 | .38960 | 1158.84 |
| UD shift | .00026 | .00064 | .01768 | .27559 | 12.66 |

**Shift passed the stated screens.** Noise failed texture; flip failed texture and flat contrast on both panels plus UD tangential leakage. Shift still leaves a substantial two-row cue, especially UD. A classifier using finer texture, individual apertures or Fourier peaks could distinguish these tiles.

Shift, four actual sites per membership. Each triple is target divided by blank, same stroke at opposite eye, opposite stroke at target respectively. Last pair is the minimum matched target/blank over 16 sites at flat and σ=1.

| eye | flat ×10⁶ | flat ratios | σ=1 ratios | σ=3 ratios | independent ratios | paired minima |
|---|---:|---|---|---|---|---|
| L | 562.30 | 222/1465/1199 | 28.85/42.12/34.16 | 3.19/3.37/3.27 | 1.05/.94/1.04 | 132.30/23.32 |
| R | 755.94 | 271/1612/1970 | 35.69/43.28/53.36 | 2.86/2.98/3.07 | 1.01/1.02/.92 | 141.56/26.13 |
| U | 616.60 | 309/2646/2247 | 9.60/10.52/9.99 | 1.01/1.07/1.01 | 1.00/1.07/1.01 | 268.91/9.16 |
| D | 712.90 | 223/2598/3059 | 11.63/11.48/12.09 | 1.00/.94/1.00 | .99/.94/1.00 | 186.36/10.93 |

Shared flat means ×10⁶: L/R 295.66/376.59, U/D 309.21/356.08. Over all 32 shifted blanks, maximum power at a nominal stroke frequency and its real-mask conjugate was 37.82 ×10⁻⁶ each; mean-removed DC <2×10⁻¹⁹ (raw duty remains ½). No specular prediction. **Off-target risk:** LR blank flat at stereo eye b reached 134.10 ×10⁻⁶ versus 3.35 for noise. These are not full angular scans. σ=3 essentially loses UD switching and independent tracks lose both. This reduces one static mask cue, not evidence of a visible hologram, a diagnosis of the observed failure or approval to fabricate anything.
