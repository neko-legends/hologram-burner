"""Sample a registered uint8 BGR frame in continuous east-quarter millimetres."""

import itertools

import numpy as np

from quartet.compass import BOX, GLYPHS


class QualityError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise QualityError(reason)


def project(H, xy):
    p = xy @ H[:, :2].T + H[:, 2]
    require(np.all(p[..., 2] > 0), "projective horizon")
    return p[..., :2] / p[..., 2:]


def sample(image, H, xy):
    uv = project(H, xy)
    require(
        np.all((uv >= 0) & (uv < np.array(image.shape[1::-1]) - 1)), "missing coverage"
    )
    u, v = uv.astype(int).T
    a, b = (uv - np.stack((u, v), axis=1)).T[..., None]
    return (1 - b) * ((1 - a) * image[v, u] + a * image[v, u + 1]) + b * (
        (1 - a) * image[v + 1, u] + a * image[v + 1, u + 1]
    )


def grid(x, y):
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


PATCH = grid(np.linspace(-0.22, 0.22, 5), np.linspace(-0.22, 0.22, 5))


def fixed_edges(image, H, center, mask, delta):
    # Probe pairs just inside each side of known fixed transitions. Check each
    # direction separately: an entire-cell bias can escape a median test.
    for axis in (0, 1):
        d = np.diff(mask.astype(int), axis=axis)
        row, col = np.nonzero(d)
        direction = np.eye(2)[1 - axis] * [1, -1]
        edge = center + np.column_stack((col - 2, 3 - row)) * 1.2 + 0.6 * direction
        step = 0.27 * direction * d[row, col, None]
        strength = (
            sample(image, H, edge + step) - sample(image, H, edge - step)
        ) / delta
        require(np.percentile(strength, 20) >= 0.42, "fixed edge drift or blur")


def panel(image, H, name, diagnostics):
    center = np.array(BOX[name])
    fixed = name.startswith("flat")
    width = 2 if fixed else 3
    xy = grid(np.arange(-width, width + 1), np.arange(3, -4, -1)) * 1.2
    masks = {}
    for label in name[-1] if fixed else name:
        bitmap = np.array([list(s) for s in GLYPHS[label]]) == "1"
        masks[label] = np.pad(bitmap, ((0, 0), (width - 2, width - 2))).ravel()
    count = sum(masks.values())
    blank = count == 0
    # Whole measured grid incl shared stems and the spaces between patches.
    region = center + grid(
        np.arange(-width * 12 - 4, width * 12 + 5) / 10, np.arange(-40, 41) / 10
    )
    pixels = sample(image, H, region)
    require(pixels.min() > 5 and pixels.max() < 249, name + " clipped")
    require(np.percentile(pixels.mean(axis=1), 5) >= 22, name + " dim")
    require(np.max(np.ptp(pixels, axis=1)) <= 32, name + " color/glare")
    patches = sample(image, H, (center + xy[:, None] + PATCH).reshape(-1, 2)).reshape(
        len(xy), -1, 3
    )
    require(np.max(patches.std(axis=1)) <= 10, name + " noisy/edge contamination")
    values = np.median(patches, axis=1)
    design = np.column_stack((xy, np.ones(len(xy))))
    plane = np.linalg.lstsq(design[blank], values[blank], rcond=None)[0]
    contrast = values - design @ plane
    residual = float(abs(contrast[blank]).max())
    diagnostics[name] = {"blank_bgr": plane[-1].tolist(), "max_blank_error": residual}
    require(residual <= 9, name + " uneven blank")
    if fixed:
        delta = np.median(contrast[~blank], axis=0)
        diagnostics[name]["fixed_bgr"] = delta.tolist()
        require(np.all(delta >= 24) or np.all(delta <= -24), name + " weak control")
        require(
            np.max(abs(contrast[~blank] / delta - 1)) <= 0.35,
            name + " unstable control",
        )
        fixed_edges(image, H, center, bitmap, delta)
        return delta
    return {e: contrast[m & (count == 1)] for e, m in masks.items()}


def measure(image, H, index, eye):
    """H maps local mm (+y up) to image pixel centers (+v down)."""
    row = {"index": index, "eye": eye, "quality": "ok", "panels": {}}
    try:
        require(
            image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3,
            "expected uint8 BGR",
        )
        H = np.asarray(H, dtype=float)
        require(H.shape == (3, 3) and np.isfinite(H).all(), "invalid registration")
        corners = grid([30, 49], [-10, 24])
        sample(image, H, corners)
        jac = np.stack(
            [
                (project(H, corners + d * 0.01) - project(H, corners)) * 100
                for d in np.eye(2)
            ],
            axis=2,
        )
        require(np.all(np.linalg.det(jac) < 0), "mirrored")
        scales = np.linalg.svd(jac, compute_uv=False)
        row["min_px_mm"] = float(scales.min())
        require(
            scales.min() >= 8 and scales.max() / scales.min() <= 1.5,
            "resolution or perspective",
        )
        a, b = [panel(image, H, n, row["panels"]) for n in ("flatL", "flatU")]
        require(np.all(abs(a / b - 1) <= 0.3), "fixed controls disagree")
        row["fixed_sign"] = int(np.sign(a[0]))
        scale = abs((a + b) / 2)
        strokes = {}
        for pair in ("LR", "UD"):
            for e, raw in panel(image, H, pair, row["panels"]).items():
                strokes[e] = {
                    "raw_bgr": np.median(raw, axis=0).tolist(),
                    "cells": (raw / scale).tolist(),
                    "median": np.median(raw / scale, axis=0).tolist(),
                }
        row["strokes"] = strokes
    except QualityError as exc:
        row["quality"] = str(exc)
    return row


def matches(stroke, on, sign):
    median = np.array(stroke["median"]) * sign
    cells = np.array(stroke["cells"]) * sign
    if on:
        return (
            np.all(median >= 0.35)
            and np.all(np.array(stroke["raw_bgr"]) * sign >= 15)
            and np.mean(np.all(cells >= 0.25, axis=1)) >= 0.75
        )
    return (
        np.all(abs(median) <= 0.15)
        and np.mean(np.all(abs(cells) <= 0.20, axis=1)) >= 0.75
    )


def screen(rows):
    """No selective exclusions. Evaluate the two axes independently."""
    result = {}
    for pair in ("LR", "UD"):
        own = [r for r in rows if r["eye"] in pair]
        other = [r for r in rows if r["eye"] not in pair]
        visits = "".join(
            r["eye"]
            for i, r in enumerate(own)
            if not i or own[i - 1]["eye"] != r["eye"]
        )
        if any(r["eye"] not in tuple("LRUD") for r in rows):
            status = "inconclusive: invalid endpoint"
        elif any(r["quality"] != "ok" for r in rows):
            status = "inconclusive: rejected frame"
        elif any(r["index"] <= p["index"] for p, r in itertools.pairwise(rows)):
            status = "inconclusive: frame order"
        elif len(visits) < 4:
            status = "inconclusive: need two visits each"
        elif len({r["fixed_sign"] for r in rows}) != 1:
            status = "inconclusive: fixed polarity changed"
        elif other and any(
            np.ptp([r["strokes"][e]["median"] for r in other], axis=0).max() > 0.18
            for e in pair
        ):
            status = "inconclusive: cross-axis variation"
        else:
            status = "no reciprocal evidence"
            for sign, polarity in ((1, "bright"), (-1, "dark")):
                if all(
                    matches(r["strokes"][e], e == r["eye"], sign)
                    for r in own
                    for e in pair
                ):
                    status = "candidate: " + polarity
                    break
        result[pair] = {"visits": visits, "status": status}
        if status == "no reciprocal evidence":
            observed = [r["strokes"][e] for r in own for e in pair]
            if all(matches(s, False, 1) for s in observed):
                pattern = "both weak"
            elif any(all(matches(s, True, sign) for s in observed) for sign in (1, -1)):
                pattern = "both persist"
            else:
                pattern = "mixed or unexpected"
            result[pair]["pattern"] = pattern
    return result
