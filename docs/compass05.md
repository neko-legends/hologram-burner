# Compass V — Silver Dragon

The primary goal is **stationary stereoscopic depth** at two pupil positions, not full parallax. Compass 04 data read successfully at sampled locations but failed to produce stationary physical depth. Compass V is an offline experiment, not physical hologram validation or permission to burn.

Artwork: Manny / [ningfangtianwai-pixel, ai-girls-3d](https://github.com/ningfangtianwai-pixel/ai-girls-3d), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The C04 mesh was cropped, shaded and rendered from opposing cameras for a new engraving. The adapter takes the resulting site budgets as given; it does not render the mesh again.

## Intended view

With +x right and +y up, the north portrait is centered at (0, 40.5) mm. Pupil centers are (±32, 0, 740) mm, diameter 4 mm. The 1.5 mm emitting spot is centered at (0.34 × 32 / 740 × 118, 0, 110) mm. The carrier wavelength is 0.556 µm. Front/back targets were calculated at D = 530 mm with z scaled by 740/530 for replay.

Four fixed diamond bezels provide references. The lower left four-point star is intended for the left pupil only, the lower right star for the right pupil only. The upper left diamond should sit in front of its bezel and the upper right behind its bezel. These are design intentions, not observed results.

## Offline use

```text
python -m quartet.compass05 FIT SITES OUT (--full | --bands FIRST COUNT) [--jobs N]
```

`FIT` and `SITES` are external regular files, not bundled. Their exact SHA-256 pins are `FIT` and `SITES` in `quartet/compass05.py`. Use plain directories without symlinks. `OUT` must be new or empty; there is no resume. After an interruption use a fresh directory. `--bands` selects contiguous zero-based global bands; `--full` selects all 163. The selected turn boundaries must lie in a single measured interval of the historical fit. Coverage does not bound model error between measurements.

The entire little-endian uint16 NPY table (203260 × 7) is checked even for a slice. Each row is `(band, tile, radial_half, column, left_rows, right_rows, duty)`, strictly sorted by the first four fields. Even left/right counts are at most 88/184. For half their sum `h`, duty is positive and lies in `[h, 288-h]`. Duty 288 is solid; other entries must be strictly inside the 32 mm north square. Omitted sites are zero.

`mask(xy, address, step, pitch, active, duty)` returns an unmirrored 288 × (268 + column) uint8 array. `xy` is in mm, `address` is the global four-field key, `active` is the left/right pair. Use the band's `Grid.model` logical 5T step and track pitch in µm. The first `duty-h` rows are solid. Each active aperture is independently half-filled by phase rank with quadratic slope 0.28; phase and aperture order use seed 7351 plus the address. Remaining rows are zero.

`tile(grid, b, j, entries)` takes the validated seven-field rows for global tile `(b, j)` and returns 576 × 68 packed bytes. Clockwise packing reverses the joined columns once. Plate v1 numbers files locally from `band-0000.npy`, but `first_turn` and site addresses retain the global offset. `design.json` records geometry, inputs, code hashes and versions; `progress.json` records band checksums. `plate.json` is the final manifest for `bulk.Plate`.

Portable checks and a separate real-input check (use a new `OUT`):

```sh
python -m pytest -q test_compass05.py
python -m quartet.compass05 FIT SITES OUT --bands 80 1 --jobs 2
python test_compass05.py FIT SITES OUT
```

The last command reloads the slice, checks tiles and omissions, compares one mixed-label post-DC request against the independent mapping in memory, and checks pin and overwrite rejection. It does not produce sector output.
