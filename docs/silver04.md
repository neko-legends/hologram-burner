# Compass 04 · Silver Dragon (GPT) — offline Plate v1

![Silver Dragon digital target comparison](../examples/silver04/proof.webp)

The gold wings, moons, reference stars, paired line widths and lettering in the [frame mask](../examples/silver04/frame.png) are stationary. The silver subject uses direction-dependent targets. Colors are a diagram legend only. For the comparison, Compass 03 uses the saved inner-right (+16 mm) binary memberships; there was no dedicated frontal view. Compass 04 shows active row count divided by 96 at the center eye. Both portraits are enlarged to approximately the same height, without predicting optical intensity.

## Reproduce a band with the frame

Supply a real, separately validated geometry summary. Passing the shape checks in the generator is not geometric validation.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
fit=/path/to/verified/summary.json
"$py" -m quartet.silver04 "$fit" OUT --bands 90 1 --frame examples/silver04/frame.png --jobs 2
"$py" -m pytest -q -p no:cacheprovider test_silver04.py
```

Choose `--bands FIRST COUNT` (zero-based absolute grid indices) **or** `--full`. Partial plate files start at `band-0000.npy`; `first_turn` retains global registration. Use a new local directory or resume the same inputs and scope. Keep a single writer and stationary inputs. A partial file or unreceipted band after interruption requires a fresh directory; unknown files are not overwritten. The design binds source, fit, sample, optional frame and runtime versions; worker count does not affect phases. Only digital labels are produced.

`quartet.silver04.Portrait().sample(x,y)` accepts broadcast global mm (+x right, +y up) and returns three luminances, eye x = −32, 0, +32 mm at y=0, D=530 mm. The unrotated central view maps the whole 450 × 434 alpha box to 28 mm high at (0,41). Linearized color, upper-left normal lighting and local contrast precede alpha multiplication. Depth spans z = −14 to −2 mm. Invert the monotonic source scanlines shifted by `−z * eyeX / (530 − z)`, then bilinearly sample the native art. This is horizontal parallax of one relief, without hidden surfaces or vertical views.

`centers(grid,b,j)[row,col,xy]` and `levels(grid,b,j,portrait)[row,col,eye]` use physical increasing radius and CCW order. Each 576 × 537 tile splits into two 288-row halves, each 268 + 269 columns. `tile(grid,b,j,portrait,frame=None)` packs clockwise for the production grid (269 columns first), big-endian, seven zero pad bits. Within tile-center bounds |x| ≤ 17, 26 ≤ y ≤ 55.9 mm, each eye gets a 96-row aperture at the subcell's global 556 nm carrier with centered source height 109.6843 mm. The nearest even count to 96 × luminance selects contiguous centered rows. Remaining rows keep tangential phase and curvature but use radial Nyquist. Each aperture is balanced to exactly half HIGH, including blanks. Active area is not a calibrated brightness, color or contrast model.

`--frame PATH` or `frame=load_frame(Path(...))` accepts a 4800 × 4800 grayscale L PNG. The returned boolean mask uses pixel `[floor(2400−40y), floor(2400+40x)]` at each subcell center. A value ≥128 sets the whole subcell HIGH **only** if all three counts are zero. Otherwise the original optical pattern stays intact. Outside the rectangle, unmarked subcells are LOW. Static marks are exempt from duty balancing.

## What the offline checks say

The 163-band experimental plate (fit SHA-256 `7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4`) has 839,848 subcells. The frontal view has 54,527 nonzero portrait sites, over a span of 28.9 × 27.9 mm. A frame collision check found no fixed marks on sites with nonzero portrait counts in any view. All 309,804 optical apertures were balanced. A separate rank check on 11,808 sampled apertures matched the prescribed active-row phases. These checks concern the binary plate, not recovered light. Fine structures can still disappear on the medium.

- Frame SHA-256: `6d1a32f0c414ad40021783902c615143ae6745ffe81f853b7c522fe39428cd23`
- Framed band 90 `.npy`: `3107ff539855cc8e3efbd4581883575141a566891b627c610ba605b2c88c925c`
- Full framed `plate.json`: `ae52da321914e9c927c4f36ed8fa89c05c3e5f07332e8050ea207cec21819141`

Moving the portrait to 12 o’clock makes horizontal eye separation largely tangent to the track at the face, rather than radial. This can reduce wavelength mixing at the cost of sensitivity to track registration. In a controlled, all-on binary-mask study of 15 locations, 45/45 eye/site ratios exceeded 3× for intended versus strongest competing aperture at an assumed 1 µm track shift standard deviation (400–700 nm, uniform weighting, centered 3 mm emitter, 4 mm pupil). At 3 µm only 15/45 did. These are not on/off contrasts. A separate reference-encoder study across the eyes in band 90 (280 subcells, 684 recording units) showed strong tracking of the requested shading with an unsigned transition proxy, but not with channel levels alone or independent rows. Optical material response and alignment are unmeasured. Neither 49 visible shades nor successful stereoscopy is established.

**Credits:** Lightdesk Silver Dragon (GPT), adapted by Neko Legends from [AI Girls 3D by Manny / ningfangtianwai-pixel](https://github.com/ningfangtianwai-pixel/ai-girls-3d), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [sample credits](../studio/public/samples/CREDITS.txt) for artwork and map changes. This experiment converts that sample to shaded grayscale relief views and binary patterns. No endorsement implied.
