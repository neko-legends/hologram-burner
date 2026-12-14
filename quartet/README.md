# Quartet layout and depth proof

From the project root, using the dependencies in the main README, plus ffmpeg for the optional target video:

```sh
export OPENBLAS_NUM_THREADS=1
# Skip layout if you already created proof/maps in the quick start.
python -m quartet.layout examples/quartet proof
python -m quartet.relief proof/maps proof --video
python -m quartet.evaluate proof
```

Use a fresh output name. `quartet.layout` expects a studio sheet with four separate large silhouettes on black, arranged in a 1024² grid (DeepSeek and Claude above Gemini and GPT). Use same-size `color.png`, relative `depth.png` (white nearer), and `normal.png` (right/up/towards camera encoded as RGB). It corrects small whole-pixel shifts via silhouette overlap, not feature-level warps. Verify the landmarks by eye. These AI depth and normal maps are estimates, not measurements. The sample input sheets and a color proof are in `examples/quartet/`. New output stays local. The paired design in this experiment adapts the provided renders from [Manny / ningfangtianwai-pixel, AI Girls 3D](https://github.com/ningfangtianwai-pixel/ai-girls-3d), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with new chibi poses and expressions, derived maps and a custom annular layout. Fan art, no endorsement implied.

The 1920² layout occupies a nominal 26–56 mm annulus, NOT a validated disc profile. The hub and rim in the preview are presentation only. The color film moves the observer in both axes over a 1–8 mm relief behind the plane; it is not optical replay. Nearest splats can leave revealed edges and pinholes (the proof closes one-pixel gaps). There is no second layer of unseen hair or hands. `quartet.evaluate` uses the independent monochrome optical model from `hologram`, not the preview renderer, at four fixed 3×3 patches. For other designs change patch coordinates. Use `--summarize` only on the same saved run. The constant baseline predicts each hogel's training mean on every held-out angle; the reported coverage is the fraction of held-out samples with a visible source hit. Transparent regions and holes count as black. The source/pupil quadrature is experimental. These results are exploratory, not a pass/fail manufacturing tolerance.
