"""Screen selected endpoints of one local Compass 02 video. See README.md."""

import argparse
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from hologram.bulk import directory, regular

from .score import QualityError, measure, project, require, screen

ANGLE = np.radians(43)
MARKS = np.array(
    [
        [r * np.cos(ANGLE), s * r * np.sin(ANGLE)]
        for s in (1, -1)
        for r in (26.45, 55.65)
    ]
    + [[34.5, 2.8], [45, 11.2]]
)


def registered(cv, image, entry):
    index, eye = entry.get("index"), entry.get("eye")
    try:
        try:
            points = np.asarray(entry.get("anchors"), dtype=float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise QualityError("invalid anchors") from exc
        require(
            points.shape == MARKS.shape and np.isfinite(points).all(), "invalid anchors"
        )
        require(
            np.all((points >= 0) & (points < image.shape[1::-1])),
            "anchors outside frame",
        )
        H, _ = cv.findHomography(MARKS, points, 0)
        require(
            H is not None and np.isfinite(H).all() and np.linalg.matrix_rank(H) == 3,
            "degenerate fit",
        )
        error = float(
            np.linalg.norm(project(np.linalg.inv(H), points) - MARKS, axis=1).max()
        )
        require(error <= 0.22, f"anchor residual {error:.3f} mm")
        row = measure(image, H, index, eye)
        row.update(max_error_mm=error, mm_to_px=H.tolist())
        return row
    except QualityError as exc:
        return {"index": index, "eye": eye, "quality": str(exc)}


def read_video(cv, video, frames):
    # Never let OpenCV choose a camera, sequence or playlist backend.
    with video.open("rb") as f:
        header = f.read(12)
    if header[4:8] == b"ftyp":
        fmt = "mov"
    elif header[:4] == b"RIFF" and header[8:] == b"AVI ":
        fmt = "avi"
    else:
        raise ValueError("Expected local MP4/MOV (ftyp) or AVI")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"input_format;{fmt}|protocol_whitelist;file"
    )
    cv.setNumThreads(1)
    cap = cv.VideoCapture(str(video), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open local video with FFmpeg")
        cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv.CAP_PROP_ORIENTATION_AUTO):
            raise ValueError("Cannot disable orientation metadata")
        rows = []
        current = -1
        ok = True
        for entry in frames:
            index = entry["index"]
            while ok and current < index:
                ok, image = cap.read()
                current += 1
            if not ok:
                row = {
                    "index": index,
                    "eye": entry["eye"],
                    "quality": "missing or undecodable frame",
                }
            else:
                row = registered(cv, image, entry)
            rows.append(row)
        return rows
    finally:
        cap.release()


def local(path):
    return directory(path.parent) / path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "alignment", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        import cv2 as cv
    except ImportError as exc:
        parser.error(f"Optional OpenCV with FFmpeg required: {exc}")
    try:
        spec = json.loads(regular(local(args.alignment)).read_text())
        if (
            not isinstance(spec, dict)
            or type(spec.get("quarter")) is not int
            or spec["quarter"] not in range(1, 5)
        ):
            raise ValueError("Expected quarter 1..4")
        frames = spec.get("frames")
        if not isinstance(frames, list):
            parser.error("Expected frames list")
        previous = -1
        for entry in frames:
            if (
                not isinstance(entry, dict)
                or type(entry.get("index")) is not int
                or entry["index"] <= previous
                or entry.get("eye") not in tuple("LRUD")
            ):
                raise ValueError(
                    "Expected strictly increasing nonnegative frame indices and L/R/U/D labels"
                )
            previous = entry["index"]
        rows = read_video(cv, regular(local(args.video)), frames)
        result = {"quarter": spec["quarter"], "axes": screen(rows), "frames": rows}
        text = json.dumps(result, allow_nan=False, indent=2)
        with local(args.output).open("x", encoding="utf-8") as output:
            output.write(text + "\n")
        print(json.dumps(result["axes"]))
    except (OSError, ValueError, cv.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
