"""Counterfactual Compass switch tiles. No plate writer."""

import numpy as np

from hologram import optics
from quartet import compass as c
from quartet import plate

PANELS = ("LR", "UD")
BLANKS = ("noise", "flip", "shift")


def tile(grid, b, j, point, variant="shift"):
    panel, lit = c.layout(*point)
    if panel not in PANELS or lit:
        return c.tile(grid, b, j, point)
    return switch(grid, b, j, point, panel, variant)


def switch(grid, b, j, point, panel, state):
    """Force membership without moving the site or changing the historical seed."""
    if panel not in PANELS or state not in (*BLANKS, *panel, panel):
        raise ValueError("unknown switch state")
    m = grid.model(b)
    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    mask = np.empty((m.bands, m.tracks, m.samples), bool)
    u, sag = optics.arc(grid.radius(b), m)
    v = (np.arange(m.tracks) - m.tracks // 2)[:, None] * m.pitch
    carriers = {e: c.carrier(point, e, m) for e in panel}
    # Move the larger |fr| toward zero and the smaller away by the same
    # amount. Keep ft signed: reversing just fr could select the other eye.
    strong = max(panel, key=lambda e: abs(carriers[e][1]))
    weak = next(e for e in panel if e != strong)
    delta = (
        max(0.30 * abs(carriers[strong][1]), 0.46 * abs(carriers[weak][1]))
        if panel == "LR"
        else 0.235
    )
    for i, band in enumerate(mask):
        phase = rng.random()
        if state == "noise":
            band.flat[:] = np.arange(band.size) < band.size // 2
            rng.shuffle(band.reshape(-1))
            continue
        lit = panel if state in BLANKS else state
        eye = lit[i % len(lit)]
        ft, fr = carriers[eye]
        if state == "shift":
            fr += delta if eye == strong else -delta
        if state == "flip":
            # Correlate neighboring signs to retain some radial texture.
            phase += 0.5 * (np.cumsum(rng.random(m.tracks) < 0.25) % 2)[:, None]
        band[:] = c.balanced(ft * u + fr * (v + sag) + phase)
    return plate.pack(mask, grid.handedness)


def texture(packed):
    if (
        packed.dtype != np.uint8
        or packed.shape != (576, 68)
        or (packed[:, -1] & 127).any()
    ):
        raise ValueError("invalid Compass packing")
    a = np.unpackbits(packed, axis=1, count=537)
    if not (a.reshape(4, -1).sum(1) == 38664).all():
        raise ValueError("unbalanced switch aperture")
    return {
        "t1": float(np.mean(a[:, 1:] != a[:, :-1])),
        "t4": float(np.mean(a[:, 4:] != a[:, :-4])),
        "r1": float(np.mean(a[1:] != a[:-1])),
        "r2": float(np.mean(a[2:] != a[:-2])),
    }
