"""Offline tests for post-DC 10-bit 17PP channel encoding and verification."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hologram import bulk, master, master_verify, parity
from hologram import postdc_channel as pc


def _fixture_plate(tmp_path: Path) -> bulk.Plate:
    root = tmp_path / "plate"
    root.mkdir()
    p = {
        "version": 1,
        "first_turn": 0,
        "tracks": 576,
        "samples": 537,
        "handedness": -1,
        "seed": 123,
        "sectors": 12200000,
        "bands": 1,
        "u": 32000.0,
        "v": 4.0,
        "bit_nm": 74.5,
    }
    tiles = round(math.tau * (32000.0 + 4.0 * 288) / (537 * 5))
    f = root / "band-0000.npy"
    a = np.random.default_rng(7).integers(256, size=(tiles, 576, 68), dtype=np.uint8)
    a[:, :, -1] &= 128
    np.save(f, a)
    p["rows"] = [{"band": 0, "tiles": tiles, "sha256": bulk.digest(f)}]
    (root / "plate.json").write_bytes(master.canonical(p))
    return bulk.Plate(root)


def test_postdc_indexing_shifts_across_dc_slots():
    # Post-DC index P = b + d(b) skips DC control slots (every 45 source bits after b=25),
    # keeping 2-bit 17PP word parity aligned across all 28 DC boundaries!
    assert pc.P_ALL[24] == 24
    assert pc.P_ALL[25] == 26  # DC slot 0 sits at post-DC index 25
    assert pc.P_ALL[69] == 70
    assert pc.P_ALL[70] == 72  # DC slot 1 sits at post-DC index 71
    pat = pc.postdc_pattern("10")
    assert pat[24] == 1 and pat[25] == 1  # both even post-DC positions -> aligned!
    assert pat[69] == 1 and pat[70] == 1
    assert len(pc.postdc_pattern(pc.HIGH_BITS)) == 1240
    assert len(pc.postdc_pattern(pc.LOW_BITS)) == 1240


def test_writer_matches_independent_request(tmp_path: Path):
    pl = _fixture_plate(tmp_path)
    info = pc.codebook_info()
    w = pc.Writer(pl, info)
    for rub in (0, 17, 63):
        t_fast = w.target(rub)
        t_ind = pc.independent_request(pl, rub, pc.HIGH_BITS, pc.LOW_BITS)
        assert np.array_equal(t_fast, t_ind)
        # Verify RS + EDC parity compensation runs cleanly
        u = parity.encode(t_fast, bulk.stream(rub))
        assert len(u) == bulk.SIZE


def test_build_resume_and_corruption_rejection(tmp_path: Path):
    pl = _fixture_plate(tmp_path)
    info = pc.codebook_info()
    run = pc.parameters(pl, info, first=2, count=5, chunk=2)
    out = tmp_path / "out"
    res1 = pc.build(pl, run, out, workers=2)
    path, digest = master_verify.inspect_image(out, run)
    assert digest == res1["sha256"] and path.stat().st_size == 5 * bulk.SIZE

    # Refuse overwrite
    with pytest.raises(ValueError, match="Output exists"):
        pc.build(pl, run, out, workers=1)

    # Resume missing chunk cleanly and get byte-identical output
    saved = tmp_path / "saved"
    out.rename(saved)
    parts = tmp_path / "out.parts"
    (parts / "rub-00000004").rename(tmp_path / "missing")
    res2 = pc.build(pl, run, out, workers=1)
    assert res2["resumed"] == 2 and res2["sha256"] == digest
    assert (out / "user.bin").read_bytes() == (saved / "user.bin").read_bytes()
    assert (out / "manifest.json").read_bytes() == (saved / "manifest.json").read_bytes()

    # Corrupt byte fails image inspection
    with (out / "user.bin").open("r+b") as f:
        b0 = f.read(1)
        f.seek(0)
        f.write(bytes([b0[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        master_verify.inspect_image(out, run)

    # Corrupt part metadata fails assembly
    out.rename(tmp_path / "bad")
    meta = parts / "rub-00000002/meta.json"
    meta.write_bytes(master.canonical(dict(json.loads(meta.read_bytes()), run="0" * 64)))
    with pytest.raises(ValueError, match="checksum"):
        pc.build(pl, run, out, workers=1)
    assert not out.exists()


def test_codebook_validation():
    with pytest.raises(ValueError, match="differ"):
        pc.codebook_info("1010", "1010")
    info = pc.codebook_info()
    assert info["high_bits"] == "1110011101"
    assert info["low_bits"] == "0000101011"
