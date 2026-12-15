# Stationary dual-band site (offline scalar model)

```python
from hologram.dualband import carriers, mask

xy = (0., 40.5)
f = carriers(xy)  # rows left/right, columns tangential/radial, cycles/µm
site = mask(xy, (4, 7, 0, 1), .3725, .319717, (40, 80), 144)
```

Coordinates are mm, x right, y up, normal +z. Only `|x| < 16` and
`|y−40.5| < 16` are modeled. At the site, add unit vectors **toward** the
lamp (5,0,200) and each pupil (−32,0,530), (+32,0,530). Project onto
`(−y,x)` and `(x,y)` normalized, then divide by 0.556 µm. At x=0 a
centered lamp gives equal and opposite tangential frequencies: a real row
has equal power at both signs. The lamp offset separates their magnitudes.

`address` is (nonnegative band, nonnegative tile, row bit, column bit).
The unmirrored logical array has 288 rows and `268 + column` columns, uint8
0/1. The nominal BD-R model windows are step 0.36–0.39 µm along the arc
(near 5 × 0.0745) and pitch 0.31–0.33 µm outward (near 0.32), inclusive;
these are input bounds, not measured tolerances. Use finite real geometry
and integer address, counts and duty, never booleans.

For normalized left/right luminances L,R the nominal allocation is
`2 * round([40,80] * [L,R])` elementwise (ties to even), not a calibrated
brightness law. The caller chooses nonnegative even counts summing to
`2h ≤ 288` and constrains the requested static duty (in full-row equivalents)
to `[h, 288−h]`. The primitive rejects infeasible inputs rather than clipping.
It places `duty−h` HIGH rows first, then active blocks, then LOW rows.
Each block is exactly half HIGH by cosine rank, so the total is `duty × width`.

Seed NumPy's local default generator with `[7351, *address]`; draw two
uniform phases in cycles, then choose left first if the next draw is below
0.5. With centered column arc angle θ, radius R in µm and centered row
index t within an n-row block, phase is
`ft R sin θ + fr (−2R sin²(θ/2) + pitch t) + 0.14 t²/n + phase_eye`.
The quadratic term sweeps radial frequency; it does not by itself separate
conjugate tangential orders in an independent-row model.

`test_dualband.py` averages squared curved-row Fourier amplitudes, not
complex fields across rows. It samples 4 mm diameter lamp and pupil disks
and flat 400–700 nm light weighted by a Gaussian (556 nm, σ=45 nm).
The pure-mask comparisons test relative selectivity at three sites only.
Moving or broadening the source changes the sampled bands. Absolute off-axis
power may be too low to see. These are sampled scalar masks, not encoded
marks: channel transfer, mark shape, scattering and row coherence can alter
contrast or erase it. No physical stereo or visibility has been validated.
