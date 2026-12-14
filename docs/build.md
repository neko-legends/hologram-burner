# Build and verify the lab from a clean checkout

The name describes the goal. The current program is an **offline optical simulator and one-strip recording experiment**, not a finished writer. You can run every command on this page without an optical drive. See [DVD](dvd.md) or [Blu-ray](blu-ray.md) before buying or using media.

## 1. Python environment

Tested on Linux x86-64 with Python 3.13, Git, and the versions in `requirements.txt`. The ordinary lab is Python, not a C# solution. It does not need a GPU, cloud account or API credentials. You need authorized access to the private repository. Keep several GB free for experiments and use a new output directory for each run.

```bash
git clone https://github.com/neko-legends/hologram-burner.git
cd hologram-burner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

Alternatively, if you have `uv` instead of a `python3.13` executable, use this setup from the repository root **instead of** the venv and pip commands above:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

Windows PowerShell for the offline Python steps, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
$env:OPENBLAS_NUM_THREADS = '1'
python -m pytest -q
```

If activation is unavailable, use the environment's Python executable directly. The shell scripts and physical-drive examples below target Linux, not Windows or WSL. A missing wheel usually means an unsupported Python/platform combination; do not silently substitute a different scientific stack when comparing results.

## 2. Reproduce the four-character design

```bash
python -m quartet.layout examples/quartet proof
python -m quartet.relief proof/maps proof
python -m hologram --preview --out proof/synthetic
```

`proof/maps` must not already exist. `layout.json` reports alignment and clipping; check each face, hand and silhouette against the input. `plate.webp` shows the design. `Quartet-layout.webp` shows the central view with the mock disc outline. It is **not** a prediction of color on the disc. The bundled image credit and input constraints are in [quartet/README.md](../quartet/README.md).

For the optional motion proof, install FFmpeg with `libx264` on `PATH`. The captions use Pillow's built-in font. To choose a different one append `--font /path/to/font.ttf` using an existing file. The video has no soundtrack.

```bash
ffmpeg -version
python -m quartet.relief proof/maps proof --video
ffprobe -v error -show_entries stream=width,height,nb_frames,duration proof/Quartet-Depth-Study.mp4
```

Expect 384 frames, 900×1044, 16 seconds. A subject moving relative to the disc as the eye moves is **geometric parallax**. Black gaps at newly exposed edges can be missing information in a single-layer depth map. A normal map can change shading; it cannot reveal the other side of a hand.

## 3. Fit and replay optical masks

Start with one 3×3 patch before scaling up. `--center` is x right, y up in millimetres from the disc center, **not** image row/column. The mapped scene is 120 mm square. `--near 1 --far 8` places the relief behind the plane. Avoid reusing an output path for different inputs.

```bash
python -m hologram --maps proof/maps --center -32.35 29.72 --side 3 --near 1 --far 8 --out proof/deepseek
python -m hologram.check proof/deepseek
python -m quartet.evaluate proof
```

- `target.png` is requested luminance, `solved.png` the relaxed estimate, `mask.png` the actual binary **envelope**, and `replay.png` the simulated Fourier response of that mask. Each tile represents a viewing position. None is an ISO or a drive command.
- `run.json` records parameters and errors. `experiment.npz` preserves arrays. `quartet.evaluate` runs four independent patches, not the whole annulus. `proof/patches.json` compares 312 held-out angles to a fixed brightness baseline learned from the other 313. Lower RMSE is better. Include coverage and failed patches; do not fit gain to held-out angles.
- `--preview` changes the physics sampling **and** aperture size. Do not compare it directly to the full settings. `hologram.check` repeats the center mask with finer FFT padding, wavelength and ray sampling. If numbers move substantially, do not claim convergence. A quick run is not a print test.

## 4. Optional Blu-ray reference build

For one optical strip, install Bash, Git, tar and .NET **SDK 8** (not just the runtime). Use a full checkout of the public reference project containing the pinned revision. Run from this repository, in the activated Python environment, after step 3. `D` must be an absolute executable; use your installation path if dotnet is not on PATH.

```bash
git clone https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio.git ../DiscImageStudio
git -C ../DiscImageStudio cat-file -e '8c29ae93d5a6785f5a754b7e3d4491d6cc2e4e1b^{commit}'
D=$(command -v dotnet)
"$D" --list-sdks
O="$PWD/proof/recording"
bash tools/reference/build.sh ../DiscImageStudio "$O" "$D"
python -m hologram.recording proof/check-deepseek/experiment.npz "$D" "$O/probe/Probe.dll"
```

If you already have that checkout, skip the clone. The build extracts only the pinned encoding sources and license notices into a disposable directory. Keep it out of version control. See [licensing and probe assumptions](../tools/reference/README.md). With the bundled fixture the lab observed 1,707/1,731 source bits vs. 871/1,731 for a same-address control. These are **not physical marks**, visible contrast or a rating of the full image. The probe never writes an ISO.

## 5. Reproducibility checklist

Save the Git commit, Python/dependency versions, map hashes, command line, full-precision `run.json`, `experiment.npz` and any calibration metadata separately. Do not commit drive serials, generated disc images, private artwork or local logs. If the output directory exists, select a new one instead of deleting a previous run. A fresh shell needs environment activation again.
