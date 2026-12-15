# Stationary horizontal correspondence

`hologram.stereo.match` takes two nonempty, finite real 2D luminance arrays of equal shape. Rectify them first onto the **same plane grid**, with x increasing rightward. Do not independently recenter the images. `radius=8` and `max_shift=12` are positive integers in pixels.

```python
from hologram.stereo import match
import numpy as np

m = match(left, right)
# roi is a boolean mask fixed before matching, for one candidate plane.
keep = roi & m.valid
print('matched / requested', keep.sum(), roi.sum())
if keep.any():
    print('pixel disparity quartiles', np.percentile(m.disparity[keep], [25, 50, 75]))
```

All fields have the input shape in **left** coordinates. `disparity[y,x]` is `x_right - x_left`, NaN where `valid` is false. `score` is the best usable integer zero-mean normalized cross correlation (ZNCC), NaN where none is available. It can be high even when the match fails. A valid zero shift is entirely possible: the same textured picture in both views is not evidence of depth away from the plane.

## Selection

For each eye as reference, search all horizontal integer offsets from `-max_shift` to `+max_shift`. Require the entire search and square windows (side `2*radius+1`) to fit; no wrap, padding contributions or partial windows. Too little space gives no matches. Reject windows with standard deviation below 1% of that eye's full luminance range, or nearly one-dimensional gradients (diagonal-difference structure tensor determinant ≤ 0.02 times squared trace). These relative checks do not measure absolute visibility.

Require ZNCC ≥ 0.8, a lead greater than 0.05 over every usable rival at least two samples away, and two usable immediate neighbours with downward second difference magnitude above 0.01. Refine by fitting a parabola through the three scores. Search endpoints cannot win acceptance; leave margin beyond plausible shifts. Check the reverse estimate at the nearest right pixel: it must cancel the forward shift to within half a pixel. Scores are streamed rather than storing a volume of all shifts.

## Interpretation

Diffraction intensity or agreement with a target in either eye does not establish that the same feature appears at different positions. A blocked eye cannot supply binocular evidence. Glare may hide texture, dominate the contrast scale or create spurious matches. Repeats can be ambiguous or falsely unique within a limited search. Mixed depths and occlusions can bias a window toward one surface; a smooth or flat patch may simply be unmeasurable. Invalid means unknown, not zero.

Fix registration, regions and search bounds from independent geometry, not by fitting a desired shift. Compare against a flat control processed identically and check signs and magnitudes against independently specified features. Report coverage including rejected pixels for each region and control alongside the disparity distribution; sparse survivors are not evidence for the rest of the image.

For ideal straight rays from eyes separated horizontally by `B`, distance `D` in front of the plane, a stationary virtual point `z` behind it has physical plane disparity `d = B*z/(D+z)`. For example, given a calibrated plane pitch and one measured feature:

```python
d = disparity_px * mm_per_pixel  # same units as B and D
z = D * d / (B - d)             # behind plane for 0 < d < B
```

Positive disparity here means behind the plane, negative means in front. This geometric conversion becomes unstable near `d = B`; it is not an optical prediction or a test of perceived depth.
