"""Tests for fail-closed BD-R SRM preflight and post-burn DDS verification."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from tools.burn import bd_burn


def _make_di(maker: bytes = b"VERBAT", media_type: bytes = b"IMe") -> bytes:
    buf = bytearray(256)
    buf[4:6] = b"DI"
    buf[12:15] = b"BDR"
    buf[104:110] = maker.ljust(6, b"\x00")[:6]
    buf[110:113] = media_type.ljust(3, b"\x00")[:3]
    return bytes(buf)


def _make_dds(
    *,
    lba0_psn: int = 0x100000,
    last_user_lba: int = 12_219_391,
    isa0: int = 0,
    osa: int = 0,
    isa1: int = 0,
    dfl_psn: int = 0,
) -> bytes:
    buf = bytearray(128)
    buf[4:6] = b"DS"
    buf[6] = 0
    struct.pack_into(">I", buf, 4 + 4, 4)
    struct.pack_into(">I", buf, 4 + 24, dfl_psn)
    struct.pack_into(">I", buf, 4 + 32, lba0_psn)
    struct.pack_into(">I", buf, 4 + 36, last_user_lba)
    struct.pack_into(">I", buf, 4 + 40, isa0)
    struct.pack_into(">I", buf, 4 + 44, osa)
    struct.pack_into(">I", buf, 4 + 48, isa1)
    return bytes(buf)


BLANK_MEDIAINFO = """\
INQUIRY:                [HL-DT-ST][BD-RE  BH12NS30 ][1.00]
GET [CURRENT] CONFIGURATION:
 Mounted Media:         41h, BD-R SRM
 Write Speed #0:        12.0x4495=53946KB/s
 Write Speed #1:        6.0x4495=26973KB/s
 Write Speed #2:        4.0x4495=17982KB/s
READ DISC INFORMATION:
 Disc status:           blank
 Number of Sessions:    1
 State of Last Session: empty
READ TRACK INFORMATION[#1]:
 Track State:           invisible incremental
 Track Start Address:   0*2KB
 Next Writable Address: 0*2KB
 Free Blocks:           12219392*2KB
 Track Size:            12219392*2KB
READ CAPACITY:          0*2048=0
"""

RECORDED_MEDIAINFO = """\
INQUIRY:                [HL-DT-ST][BD-RE  BH12NS30 ][1.00]
GET [CURRENT] CONFIGURATION:
 Mounted Media:         41h, BD-R SRM
 Write Speed #0:        6.0x4495=26973KB/s
READ DISC INFORMATION:
 Disc status:           appendable
 Number of Sessions:    2
 State of Last Session: empty
READ TRACK INFORMATION[#1]:
 Track State:           complete incremental
 Track Start Address:   0*2KB
 Free Blocks:           0*2KB
 Track Size:            12200000*2KB
 Last Recorded Address: 12199999*2KB
READ CAPACITY:          12200000*2048=24985600000
"""


def test_parse_bd_di_and_dds_and_dfl():
    di = bd_burn.parse_bd_di(_make_di())
    assert di["ok"] is True
    assert di["mid"] == "VERBAT-IMe"
    assert di["disc_type"] == "BDR"

    dds = bd_burn.parse_bd_dds(_make_dds())
    assert dds["ok"] is True
    assert dds["lba0_psn"] == 0x100000
    assert dds["isa0_clusters"] == 0
    assert dds["osa_clusters"] == 0

    dfl = bd_burn.parse_bd_dfl(bytes(16))
    assert dfl == {"ok": True, "entries": 0, "empty": True}


def test_check_image_file_accepts_raw_non_iso9660_and_checks_sha256(tmp_path: Path):
    raw = tmp_path / "user.bin"
    payload = b"\xf4\x80\xaf/" * (bd_burn.RUB_BYTES // 4)
    raw.write_bytes(payload)
    digest_file = tmp_path / "digest.sha256"
    digest_file.write_text(f"{hashlib.sha256(payload).hexdigest()}  user.bin\n")

    ok = bd_burn.check_image_file(raw, sha256_path=digest_file, expected_sectors=32)
    assert ok["ok"] is True
    assert ok["has_iso9660_pvd"] is False
    assert ok["rubs"] == 1

    bad_digest = tmp_path / "bad.sha256"
    bad_digest.write_text("0" * 64 + "  user.bin\n")
    bad = bd_burn.check_image_file(raw, sha256_path=bad_digest, expected_sectors=32)
    assert bad["ok"] is False
    assert any("SHA-256 mismatch" in e for e in bad["errors"])


def test_blank_preflight_passes_valid_blank_and_refuses_recorded_or_wrong_mid():
    img = {"ok": True, "sectors": 12_200_000, "errors": []}
    blank = bd_burn.parse_mediainfo(BLANK_MEDIAINFO)
    blank["di"] = bd_burn.parse_bd_di(_make_di())
    blank["mount_point"] = None

    ok = bd_burn.evaluate_blank_preflight(img, blank, growisofs_path="/usr/bin/growisofs")
    assert ok["ready_to_burn"] is True

    # Must refuse Calibration #1 (non-blank disc)
    rec = bd_burn.parse_mediainfo(RECORDED_MEDIAINFO)
    rec["di"] = bd_burn.parse_bd_di(_make_di())
    rec["mount_point"] = "/run/media/jun/DISCPROBE_IMAGE"
    denied = bd_burn.evaluate_blank_preflight(img, rec, growisofs_path="/usr/bin/growisofs")
    assert denied["ready_to_burn"] is False
    assert any("not 'blank'" in e for e in denied["errors"])
    assert any("mounted" in e for e in denied["errors"])

    # Must refuse wrong MID
    wrong_mid = dict(blank, di=bd_burn.parse_bd_di(_make_di(b"RITEK ", b"BR3")))
    denied_mid = bd_burn.evaluate_blank_preflight(img, wrong_mid, growisofs_path="/usr/bin/growisofs")
    assert denied_mid["ready_to_burn"] is False
    assert any("VERBAT-IMe" in e for e in denied_mid["errors"])


def test_recorded_disc_rejects_spare_area_shift():
    rec = bd_burn.parse_mediainfo(RECORDED_MEDIAINFO)
    rec["di"] = bd_burn.parse_bd_di(_make_di())
    rec["dds"] = bd_burn.parse_bd_dds(_make_dds())
    rec["dfl"] = bd_burn.parse_bd_dfl(bytes(16))

    assert bd_burn.evaluate_recorded_disc(rec, expected_sectors=12_200_000)["layout_ok"] is True

    shifted = dict(rec, dds=bd_burn.parse_bd_dds(_make_dds(lba0_psn=0x120000, isa0=4096)))
    bad = bd_burn.evaluate_recorded_disc(shifted, expected_sectors=12_200_000)
    assert bad["layout_ok"] is False
    assert any("0x100000" in e for e in bad["errors"])
    assert any("isa0_clusters=4096" in e for e in bad["errors"])


def test_growisofs_command_enforces_spare_none(tmp_path: Path):
    cmd = bd_burn.build_growisofs_command("/dev/sr0", tmp_path / "user.bin", 6.0)
    assert "-use-the-force-luke=spare:none" in cmd
    assert "-dvd-compat" in cmd
    assert "-speed=6" in cmd
    assert cmd[-2] == "-Z"
