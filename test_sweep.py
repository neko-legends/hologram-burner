"""Synthetic only; array tests do not need OpenCV."""

import json
import subprocess
import sys

import numpy as np
import pytest

from quartet.compass import BOX, layout
from tools.sweep.score import measure, screen

H = np.array([[12.0, 0.0, -120.0], [0.0, -12.0, 480.0], [0.0, 0.0, 1.0]])


def render(active, polarity=1, controls=True):
    v, u = np.indices((960, 600))
    x, y = (u + 120) / 12, (480 - v) / 12
    value = 95 + 0.64 * x + 0.41 * y
    # Synthetic registration rings/spokes. The CLI checks the supplied points,
    # not the ring brightness.
    radius = np.hypot(x, y)
    angle = np.abs(np.degrees(np.arctan2(y, x)))
    value[
        (abs(radius - 26.45) < 0.21)
        | (abs(radius - 55.65) < 0.21)
        | (abs(angle - 43) < 0.32)
    ] += 65
    for name in ("LR", "UD", "flatL", "flatU"):
        cx, cy = BOX[name]
        for i in range(7):
            for j in range(5):
                px, py = cx + (j - 2) * 1.2, cy + (3 - i) * 1.2
                panel, lit = layout(px, py)
                assert panel == name
                fixed = name.startswith("flat")
                if lit and (controls if fixed else set(lit).intersection(active)):
                    # Half-open raster cells; adjacent strokes never add twice.
                    left, right = [round((px + t) * 12 - 120) for t in (-0.6, 0.6)]
                    top, bottom = [round(480 - (py + t) * 12) for t in (0.6, -0.6)]
                    value[top:bottom, left:right] += 65 if fixed else 45 * polarity
    return np.repeat(np.rint(value).astype("uint8")[:, :, None], 3, axis=2)


@pytest.fixture(scope="module")
def images():
    return {e: render(e) for e in ["", *"LRUD", "LRUD", "LR", "UD"]}


def run(images, sequence="LRLRUDUD", active=lambda e: e):
    return [measure(images[active(e)], H, i, e) for i, e in enumerate(sequence)]


def status(rows, axis="LR"):
    return screen(rows)[axis]["status"]


def test_exclusive(images):
    rows = run(images)
    assert [r["quality"] for r in rows] == ["ok"] * 8
    assert [len(rows[0]["strokes"][e]["cells"]) for e in "LRUD"] == [3, 10, 6, 6]
    assert status(rows) == status(rows, "UD") == "candidate: bright"
    assert status(run({e: render(e, -1) for e in "LR"}, "RLRL")) == "candidate: dark"
    assert status(run(images, "LRL")).startswith("inconclusive")
    assert status(run(images, "UDUD")).startswith("inconclusive")
    assert status(rows + rows).startswith("inconclusive")
    assert status(rows[:4] + [measure(255 - images["U"], H, 4, "U")]).startswith(
        "inconclusive"
    )


@pytest.mark.parametrize(
    "mapping",
    [
        {"L": "", "R": ""},
        {"L": "LRUD", "R": "LRUD"},
        {"L": "R", "R": "L"},
        {"L": "L", "R": ""},
        {"L": "LR", "R": "R"},
    ],
)
def test_no_reciprocity(images, mapping):
    rows = run(images, "LRLR", mapping.get)
    assert status(rows) == "no reciprocal evidence"
    if mapping["L"] == mapping["R"]:
        assert screen(rows)["LR"]["pattern"] == (
            "both persist" if mapping["L"] else "both weak"
        )


def test_control_axis(images):
    rows = run(images, active=lambda e: e if e in "LR" else "UD")
    assert status(rows) == "candidate: bright"
    assert status(rows, "UD") == "no reciprocal evidence"
    rows = run(images, active={"L": "L", "R": "R", "U": "L", "D": "R"}.get)
    assert status(rows).startswith("inconclusive: cross-axis")
    inverted = [
        measure(images[e] if e == "L" else 255 - images[e], H, i, e)
        for i, e in enumerate("LRLR")
    ]
    assert status(inverted) == "inconclusive: fixed polarity changed"
    rows = run(images, "LRLR")
    rows[-1] = measure(images["L"], H, 3, "R")
    assert status(rows) == "no reciprocal evidence"


def test_static_exposure_translation(images):
    rows = []
    for i, e in enumerate("LRLR"):
        image = np.rint(images["LRUD"] * (0.72 + 0.09 * i) + i).astype("uint8")
        moved = np.roll(image, (i * 5, -i * 3), axis=(0, 1))
        transform = H.copy()
        transform[:2, 2] += [-i * 3, i * 5]
        rows.append(measure(moved, transform, i, e))
    assert all(r["quality"] == "ok" for r in rows)
    assert status(rows) == "no reciprocal evidence"


def test_bad_quality(images):
    def rejected(image, transform=H):
        row = measure(image, transform, 1, "L")
        assert row["quality"] != "ok"
        return row["quality"]

    base = images["L"]
    rejected(render("L", controls=False))
    # At 4 px the interiors are still clean; only the fixed edge probes fail.
    assert rejected(np.roll(base, 4, axis=1)) == "fixed edge drift or blur"
    rejected(np.roll(base, 5, axis=1))
    rejected(np.roll(base, 5, axis=0))
    rejected(base[:500])
    rejected(base[::2, ::2], np.diag([0.5, 0.5, 1]) @ H)
    assert (
        rejected(base[:, ::-1], np.array([[-1, 0, 599], [0, 1, 0], [0, 0, 1]]) @ H)
        == "mirrored"
    )
    rejected(np.random.default_rng(42).integers(0, 27, base.shape, dtype="uint8"))
    rejected(base // 8)
    for color in ((255, 255, 255), (80, 135, 190), (200, 200, 200)):
        glare = base.copy()
        glare[245:260, 340:350] = color
        rejected(glare)


def test_without_opencv():
    # Fresh interpreter: other tests may already have loaded cv2 or the writer.
    script = """
import runpy, sys
sys.modules['cv2'] = None
from test_sweep import H, measure, render
assert measure(render('L'), H, 0, 'L')['quality'] == 'ok'
assert 'quartet.plate' not in sys.modules
sys.argv = ['tools.sweep', 'video.avi', 'anchors.json', 'result.json']
runpy.run_module('tools.sweep', run_name='__main__')
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 2, proc.stderr
    assert "Optional OpenCV with FFmpeg required" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_cli_video(tmp_path):
    cv = pytest.importorskip("cv2")
    cv.setNumThreads(1)
    video = tmp_path / "sweep.avi"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 10, (960, 600))
    assert writer.isOpened()
    frames = []
    # Quarter pointing up in the encoded frame; independent mark coordinates.
    points = np.array(
        [
            [111.84, 263.53],
            [368.40, 24.55],
            [111.84, 696.47],
            [368.40, 935.45],
            [294, 446.4],
            [420, 345.6],
        ]
    )
    try:
        for i, eye in enumerate("LRLRUDUD"):
            transform = np.array(
                [[1, 0.011, i - 4], [-0.007, 1, i], [0.00002, 0.00001, 1.0]]
            )
            image = cv.warpPerspective(render(eye), transform, (600, 960))
            writer.write(cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE))
            uv = cv.perspectiveTransform(points[None], transform)[0]
            frames.append(
                {
                    "index": i,
                    "eye": eye,
                    "anchors": np.column_stack((uv[:, 1], 599 - uv[:, 0])).tolist(),
                }
            )
    finally:
        writer.release()

    def invoke(name, entries, source=video, target=None, success=True):
        spec = tmp_path / (name + ".json")
        with spec.open("x") as f:
            json.dump({"quarter": 2, "frames": entries}, f)
        output = target or tmp_path / (name + ".out")
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "tools.sweep",
            str(source),
            str(spec),
            str(output),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if not success:
            assert proc.returncode != 0
            return
        assert proc.returncode == 0, proc.stderr
        return json.loads(output.read_text())

    result = invoke("good", frames)
    assert [r["quality"] for r in result["frames"]] == ["ok"] * 8
    for pair in ("LR", "UD"):
        assert result["axes"][pair]["status"] == "candidate: bright"
    swapped = [
        dict(frame, eye={"L": "R", "R": "L", "U": "D", "D": "U"}[frame["eye"]])
        for frame in frames
    ]
    for axis in invoke("swapped", swapped)["axes"].values():
        assert axis["status"] == "no reciprocal evidence"
    result = invoke("missing", frames + [{"index": 12, "eye": "L"}])
    assert "missing" in result["frames"][-1]["quality"]
    assert result["axes"]["LR"]["status"].startswith("inconclusive")
    frames[0]["anchors"][0][0] += 22
    assert "residual" in invoke("wrong", frames)["frames"][0]["quality"]
    invoke("duplicate", frames + frames, success=False)
    out = tmp_path / "good.out"
    saved = out.read_bytes()
    invoke("overwrite", [], target=out, success=False)
    link = tmp_path / "link"
    link.symlink_to(video)
    invoke("linked", [], source=link, success=False)
    assert out.read_bytes() == saved
