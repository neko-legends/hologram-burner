# Silver 04 — north portrait (offline Plate v1)

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/mnt/scratch/kai-bd-ai-1213/.venv/bin/python
fit=/mnt/scratch/kai-print-1214/first/measured/summary.json
"$py" -m quartet.silver04 "$fit" OUT --bands 90 1 --jobs 2
"$py" -m pytest -q -p no:cacheprovider test_silver04.py
```

Choose `--bands FIRST COUNT` (zero-based absolute grid indices) **or** `--full`. Partial plate files start at `band-0000.npy`; `first_turn` retains global registration. Use a new local directory or resume the same inputs and scope. Keep a single writer and stationary inputs. A partial file or unreceipted band after interruption requires a fresh directory; unknown files are not overwritten. The design binds source, fit, sample, optional frame and runtime versions; worker count does not affect phases. Only digital labels are produced.

`quartet.silver04.Portrait().sample(x,y)` accepts broadcast global mm (+x right, +y up) and returns three luminances, eye x = −32, 0, +32 mm at y=0, D=530 mm. The unrotated central view maps the whole 450 × 434 alpha box to 28 mm high at (0,41). Linearized color, upper-left normal lighting and local contrast precede alpha multiplication. Depth spans z = −14 to −2 mm. Invert the monotonic source scanlines shifted by `−z * eyeX / (530 − z)`, then bilinearly sample the native art. This is horizontal parallax of one relief, without hidden surfaces or vertical views.

`centers(grid,b,j)[row,col,xy]` and `levels(grid,b,j,portrait)[row,col,eye]` use physical increasing radius and CCW order. Each 576 × 537 tile splits into two 288-row halves, each 268 + 269 columns. `tile(grid,b,j,portrait,frame=None)` packs clockwise for the production grid (269 columns first), big-endian, seven zero pad bits. Within tile-center bounds |x| ≤ 17, 26 ≤ y ≤ 55.9 mm, each eye gets a 96-row aperture at the subcell's global 556 nm carrier with centered source height 109.6843 mm. The nearest even count to 96 × luminance selects contiguous centered rows. Remaining rows keep tangential phase and curvature but use radial Nyquist. Each aperture is balanced to exactly half HIGH, including blanks. Active area is not a calibrated brightness, color or contrast model.

`--frame PATH` or `frame=load_frame(Path(...))` accepts a 4800 × 4800 grayscale L PNG. The returned boolean mask uses pixel `[floor(2400−40y), floor(2400+40x)]` at each subcell center. A value ≥128 sets the whole subcell HIGH **only** if all three counts are zero. Otherwise the original optical pattern stays intact. Outside the rectangle, unmarked subcells are LOW. Static marks are exempt from duty balancing.

**Credits:** Lightdesk Silver Dragon (GPT), adapted by Neko Legends from [AI Girls 3D by Manny / ningfangtianwai-pixel](https://github.com/ningfangtianwai-pixel/ai-girls-3d), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [sample credits](../studio/public/samples/CREDITS.txt) for artwork and map changes. This experiment converts that sample to shaded grayscale relief views and binary patterns. No endorsement implied.
