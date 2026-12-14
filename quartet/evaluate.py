"""Run or summarize the four assigned patch experiments. No artwork-to-disc conversion."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PATCHES = {
    "deepseek": (-32.35, 29.72),
    "claude": (29.0, 23.05),
    "gemini": (-36.25, -33.71),
    "gpt": (29.1, -30.57),
}


def compare(values):
    t, train, y = values["target"], values["train"], values["replay"]
    if (
        train.dtype != bool
        or train.shape != (len(t),)
        or not train.any()
        or train.all()
        or y.shape != t.shape
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Need finite views × hogels with nonempty fit and held sets")
    flat = t[train].mean(axis=0)
    return {
        "constant_rmse": float(np.sqrt(np.mean((t[~train] - flat) ** 2))),
        "binary_rmse": float(np.sqrt(np.mean((t[~train] - y[~train]) ** 2))),
        "held_views": int((~train).sum()),
        "coverage": float(values["coverage"][~train].mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--summarize",
        action="store_true",
        help="reuse existing experiment.npz files for the same run",
    )
    args = p.parse_args()
    report = {}
    for name, (x, y) in PATCHES.items():
        dest = args.folder / ("check-" + name)
        if not args.summarize:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "hologram",
                    "--maps",
                    str(args.folder / "maps"),
                    "--center",
                    str(x),
                    str(y),
                    "--side",
                    "3",
                    "--near",
                    "1",
                    "--far",
                    "8",
                    "--out",
                    str(dest),
                ],
                check=True,
            )
        run = json.loads((dest / "run.json").read_text())
        opts = run["options"]
        if (
            opts["center"] != [x, y]
            or opts["side"] != 3
            or opts["near"] != 1
            or opts["far"] != 8
            or opts["preview"]
        ):
            raise ValueError(f"Unexpected parameters for {name}")
        with np.load(dest / "experiment.npz") as values:
            report[name] = compare(values)
    print(json.dumps(report, indent=2))
    (args.folder / "patches.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
