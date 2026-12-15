# Compass 02 endpoint screen (offline, experimental)

This tests one selected quarter of the **existing** [Compass](../../docs/compass.md), not the revised background. The reported merged symbols are a negative observation; there is no real sweep in these tests. No camera, device, drive, network, tracking, depth estimate or inference about recording physics. A candidate is only a pattern of contrast in these samples; a negative is not proof of absence. A phone light moving with the camera at ~19 cm does **not** implement the designed fixed source and 530 mm pupil. Glints, local tone mapping, compression and changing illumination remain confounds.

## Run from the repository root

Use the project Python environment. Only the CLI/video test needs optional `cv2` with FFmpeg and `CAP_PROP_N_THREADS` (tested with OpenCV 5.1). No global dependency change.

```sh
python -m tools.sweep sweep.mp4 endpoints.json new-result.json
python -m pytest -q test_sweep.py
```

Use trusted standalone local MP4/MOV (`ftyp` first) or AVI files in stationary plain directories. No links, `..`, streams, playlists, URLs or devices. The output must be new; exclusive create, not crash-atomic. A decode/open or schema error can produce a nonzero exit; discard incomplete files. **Exit zero means a report was written**, not a positive result. A missing selected frame or unusable anchor set is recorded in `frames[].quality` and invalidates the screen. Sequential decode counts returned frames, not timestamps; don't rely on damaged video. Use the same decoder and turn off automatic portrait rotation when reading coordinates.

Example `endpoints.json` fragment (complete syntax but just one illustrative frame, hence inconclusive):

```json
{"quarter": 1, "frames": [
  {"index": 0, "eye": "L", "anchors": [[111.84,263.53],[368.40,24.55],[111.84,696.47],[368.40,935.45],[294,446.4],[420,345.6]]}
]}
```

For each selected frame, zoom in and read six `[u,v]` pixel centers in the **unrotated decoded raster**, origin top left `(0,0)`, u right, v down. Index starts at zero. Do not reuse positions if the camera moved. Use the same physical quarter throughout, identified by 1–4 pips at the CCW side (bars at clockwise side). Mentally turn that quarter to point right on the data side: local +x radially right, +y up. Do not mirror. The ordered correspondences, not the quarter number, encode rotation; `quarter` is metadata. Put them in this order even for a rotated image:

1. Centerline of the spoke on the pip side (+43°) crossing the inner ring (r=26.45 mm).
2. Same spoke crossing the outer ring (55.65 mm).
3. Bar side (−43°), inner ring.
4. Bar side (−43°), outer ring. All four are `(r cos θ,r sin θ)` in local mm; choose the spoke **within** this quarter, not its neighbor across the gap.
5. Outside bottom-left corner of the **fixed** L foot `(34.5,2.8)`.
6. Midpoint of the **top horizontal edge** of the fixed up arrow's tip `(45,11.2)`.

Only this quarter needs to be visible, including both fixed glyphs, both switch panels and the anchors. Label the **camera position**, not the apparent motion of the disc or the glyph you see: `L/R` = −/+ local x; `U/D` = +/− local y. If the quarter points up in the raster, for example, R is toward the top, U toward the left. Keep exposure and focus comparable. Pips, actual motion and labels are not automatically verified.

## Predeclared screen, not fitted to a capture

Select endpoints by motion **before** looking for contrast. Use two visits per side (e.g. L R L R L, U D U D U: continue past a single return trip). Supply distinct increasing frame indices. One frame per visit is enough; adjacent repeats of a label count as one visit. All selected frames must pass quality; no dropping bad endpoints. A single axis can be screened alone but cannot establish independence. During the other sweep each stroke must stay stable (range ≤0.18 fixed units); otherwise flag cross-axis ambiguity. Do not pool quarters.

Measure every exclusive 1.2 mm cell of L foot, R bowl/leg and both arrowheads; omit all shared cells from scores. Use guarded central 0.44 mm squares. Subtract a local plane fitted separately per channel to blank cell interiors in the same box (including side margins). Normalize by absolute mean fixed L and fixed up contrast, requiring both clear, same signed polarity throughout and comparable magnitude. Reject large blank residuals, noisy interiors, clipped, excessively colored, dim samples, poor registration, missing coverage and weak controls. Units are decoded 8-bit channel values, not linear light.

For either common polarity (+ or −), in **every** visit and **every** channel require median exclusive contrast in own view ≥0.35 fixed units and ≥15 codes, competing magnitude ≤0.15 units, and ≥75% of cells individually ≥0.25 units on and within ±0.20 off. Thus both strokes gain at least 0.20 units in their respective views; no best-frame search, polarity flipping, label swap, or credit for the other stroke merely disappearing. Report both axes separately. These are practical conservative heuristics, not calibrated detection limits.

## Reading and auditing the JSON

`axes.LR` and `axes.UD` give compressed visits and status. For `no reciprocal evidence`, `both weak` means both satisfy the off test at every own-axis endpoint, `both persist` means both satisfy the same on test throughout (compatible with merged texture); `mixed or unexpected` includes reversed labels or partial effects. `candidate` applies only to that axis. Check visits on both axes before interpreting the orthogonal control. Never infer independent switching from one axis alone.

`frames` contains index, eye, quality and, where available, the fitted mm-to-pixel homography, maximum back-projection error, minimum sampled scale, local blank plane center, maximum blank residual, fixed signed contrasts, and `strokes` with signed median `raw_bgr` above blank, normalized `median` and normalized `cells` in BGR order. Cells follow [the bitmaps](../../quartet/compass.py) row-major, top down, only where exactly one symbol is set (3 L, 10 R, 6 U, 6 D). Switch centers are `(36,19)` and `(41,-5)`; fixed centers `(37.5,7)` and `(45,7)`. Cell `(i,j)` offsets are `1.2*(j-2,3-i)` mm, adding j=−1 and 5 for switch blanks. Each median uses a 5×5 bilinear patch, leaving 0.38 mm to the nominal edge. To bypass video use `tools.sweep.score.measure(image,H,index,eye)` with a uint8 BGR array and positive-denominator homography; `screen(rows)` accepts those rows in order. The array caller supplies registration; no manual residual check there.

Quality gates in `score.py` and `__main__.py`:

* Fit all six anchors, no outlier removal; maximum inverse residual 0.22 mm. Require coverage of `[30,49] × [−10,24]` mm, negative image Jacobian, ≥8 px/mm and max/min singular scale ≤1.5 at the corners. Fixed internal edge probes at ±0.27 mm need 20th percentile signed step ≥0.42 of fixed contrast per direction per glyph.
* On a 0.1 mm grid over measured glyph regions, channels must stay strictly between 5 and 249, channel spread ≤32, fifth percentile channel mean ≥22. Interior standard deviations ≤10, blank plane errors ≤9 codes. Both fixed contrasts ≥24 in magnitude per channel, each fixed cell within 35% of its glyph median and fixed L/up ratio within 30% of unity.
* These samples cannot exclude tiny highlights, smooth neutral glare, local distortion or movement away from the fixed marks. A static pattern under spatially selective lighting could mimic switching. Strong color, blur, nonuniform backgrounds, low density contrast or real but leaky switching may fail. Review the original frames and report failures too. The video test creates and decodes synthetic MJPEG with translation, quarter turn and perspective; it is not evidence from the disc.
