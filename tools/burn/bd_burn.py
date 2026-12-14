#!/usr/bin/env python3
"""Fail-closed BD-R SRM unspared preflight, burn, and post-burn verifier.

Verifies that a Linux optical writer (tested on HL-DT-ST BD-RE BH12NS30 with
growisofs 7.1) is ready to record a raw 2048-byte user-sector stream onto a
blank, unformatted, unspared single-layer BD-R SRM without defect-management
remapping or spare-area shifting, and verifies recorded discs via SCSI Disc
Definition Structure (DDS) + bit-exact sampled sector read-back.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SECTOR_BYTES = 2048
RUB_SECTORS = 32
RUB_BYTES = SECTOR_BYTES * RUB_SECTORS
EXPECTED_BD_DATA_START_PSN = 0x100000
DEFAULT_LEADOUT_MARGIN_SECTORS = 19392
SG_IO = 0x2285
SG_DXFER_FROM_DEV = -3
DEFAULT_TRAY_SCRIPT = Path.home() / "nest/skills/dvd-tray/scripts/tray.py"


class _SgIoHdr(ctypes.Structure):
    _fields_ = [
        ("interface_id", ctypes.c_int),
        ("dxfer_direction", ctypes.c_int),
        ("cmd_len", ctypes.c_ubyte),
        ("mx_sb_len", ctypes.c_ubyte),
        ("iovec_count", ctypes.c_ushort),
        ("dxfer_len", ctypes.c_uint),
        ("dxferp", ctypes.c_void_p),
        ("cmdp", ctypes.c_void_p),
        ("sbp", ctypes.c_void_p),
        ("timeout", ctypes.c_uint),
        ("flags", ctypes.c_uint),
        ("pack_id", ctypes.c_int),
        ("usr_ptr", ctypes.c_void_p),
        ("status", ctypes.c_ubyte),
        ("masked_status", ctypes.c_ubyte),
        ("msg_status", ctypes.c_ubyte),
        ("sb_len_wr", ctypes.c_ubyte),
        ("host_status", ctypes.c_ushort),
        ("driver_status", ctypes.c_ushort),
        ("resid", ctypes.c_int),
        ("duration", ctypes.c_uint),
        ("info", ctypes.c_uint),
    ]


def parse_bd_di(payload: bytes) -> dict[str, Any]:
    """Parse BD Disc Information (READ DISC STRUCTURE MediaType=1 Format=0x00)."""
    if len(payload) < 116:
        raise ValueError("BD DI payload shorter than 116 bytes")
    for off in range(4, min(len(payload) - 112, 512), 112):
        unit = payload[off : off + 112]
        if unit[:2] == b"DI":
            disc_type = unit[8:11].decode("ascii", errors="replace").strip()
            maker = unit[100:106].decode("ascii", errors="replace").rstrip("\x00 ")
            media_type = unit[106:109].decode("ascii", errors="replace").rstrip("\x00 ")
            mid = f"{maker}-{media_type}" if media_type else maker
            return {
                "ok": True,
                "disc_type": disc_type,
                "maker": maker,
                "media_type": media_type,
                "mid": mid,
            }
    return {"ok": False, "error": "No DI header found in BD Disc Information"}


def parse_bd_dds(payload: bytes) -> dict[str, Any]:
    """Parse BD Disc Definition Structure (MediaType=1 Format=0x08)."""
    if len(payload) < 60:
        raise ValueError("BD DDS payload shorter than 60 bytes")
    dds = payload[4:]
    if dds[:2] != b"DS":
        return {"ok": False, "error": f"Unexpected DDS signature {dds[:2]!r}"}
    return {
        "ok": True,
        "format_version": dds[2],
        "updates": struct.unpack(">I", dds[4:8])[0],
        "drive_area_psn": struct.unpack(">I", dds[16:20])[0],
        "defect_list_psn": struct.unpack(">I", dds[24:28])[0],
        "lba0_psn": struct.unpack(">I", dds[32:36])[0],
        "last_user_lba": struct.unpack(">I", dds[36:40])[0],
        "isa0_clusters": struct.unpack(">I", dds[40:44])[0],
        "osa_clusters": struct.unpack(">I", dds[44:48])[0],
        "isa1_clusters": struct.unpack(">I", dds[48:52])[0],
        "spare_flags": dds[52],
    }


def parse_bd_dfl(payload: bytes) -> dict[str, Any]:
    """Parse BD Defect List header (MediaType=1 Format=0x09)."""
    if len(payload) < 8:
        return {"ok": False, "error": "BD DFL payload too short"}
    length = struct.unpack(">H", payload[:2])[0]
    body = payload[4 : 4 + max(0, length - 2)]
    if not any(body):
        return {"ok": True, "entries": 0, "empty": True}
    if len(body) >= 16 and body[:2] == b"DL":
        entries = struct.unpack(">I", body[12:16])[0]
        return {"ok": True, "entries": entries, "empty": entries == 0}
    return {"ok": True, "entries": None, "empty": False}


def parse_mediainfo(text: str) -> dict[str, Any]:
    """Extract structured drive, profile, status, track, and capacity facts."""
    info: dict[str, Any] = {
        "inquiry": None,
        "mounted_media": None,
        "profile_hex": None,
        "disc_status": None,
        "sessions": None,
        "last_session_state": None,
        "write_speeds": [],
        "tracks": [],
        "read_capacity_sectors": None,
        "unformatted_sectors": None,
    }
    if m := re.search(r"INQUIRY:\s*(.+)", text):
        info["inquiry"] = m.group(1).strip()
    if m := re.search(r"Mounted Media:\s*([0-9A-Fa-f]+)h,\s*(.+)", text):
        info["profile_hex"] = int(m.group(1), 16)
        info["mounted_media"] = m.group(2).strip()
    if m := re.search(r"Disc status:\s*(\S+)", text):
        info["disc_status"] = m.group(1).strip()
    if m := re.search(r"Number of Sessions:\s*(\d+)", text):
        info["sessions"] = int(m.group(1))
    if m := re.search(r"State of Last Session:\s*(\S+)", text):
        info["last_session_state"] = m.group(1).strip()
    for m in re.finditer(r"Write Speed #\d+:\s*([0-9.]+)x", text):
        info["write_speeds"].append(float(m.group(1)))
    if m := re.search(r"READ CAPACITY:\s*(\d+)\*2048", text):
        info["read_capacity_sectors"] = int(m.group(1))
    if m := re.search(r"unformatted:\s*(\d+)\*2048", text):
        info["unformatted_sectors"] = int(m.group(1))

    track_blocks = re.split(r"READ TRACK INFORMATION\[#(\d+)\]:", text)
    for idx in range(1, len(track_blocks), 2):
        tnum = int(track_blocks[idx])
        body = track_blocks[idx + 1].split("FABRICATED TOC:")[0]
        track: dict[str, Any] = {"number": tnum}
        for key, pat in (
            ("state", r"Track State:\s*(.+)"),
            ("start_lba", r"Track Start Address:\s*(\d+)\*2KB"),
            ("next_writable_lba", r"Next Writable Address:\s*(\d+)\*2KB"),
            ("free_blocks", r"Free Blocks:\s*(\d+)\*2KB"),
            ("size_sectors", r"Track Size:\s*(\d+)\*2KB"),
            ("last_recorded_lba", r"Last Recorded Address:\s*(\d+)\*2KB"),
        ):
            if mm := re.search(pat, body):
                val = mm.group(1).strip()
                track[key] = val if key == "state" else int(val)
        info["tracks"].append(track)
    return info


def parse_sha256_file(path: Path) -> str:
    line = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    digest = line.split()[0].lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid SHA-256 digest in {path}: {digest!r}")
    return digest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def check_image_file(
    image_path: Path,
    *,
    sha256_path: Path | None = None,
    expected_sectors: int | None = None,
    verify_hash: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    if image_path.is_symlink():
        errors.append("image path must be a regular file, not a symlink")
    if not image_path.exists():
        return {"ok": False, "errors": [f"image not found: {image_path}"]}
    st = os.lstat(image_path)
    if not stat.S_ISREG(st.st_mode):
        errors.append("image path is not a regular file")
    size = st.st_size
    if size <= 0 or size % RUB_BYTES != 0:
        errors.append(
            f"image size {size} is not a positive multiple of 1 RUB ({RUB_BYTES} bytes)"
        )
    sectors = size // SECTOR_BYTES
    if expected_sectors is not None and sectors != expected_sectors:
        errors.append(f"image has {sectors} sectors, expected {expected_sectors}")

    # Check whether LBA 16 holds ISO9660 CD001 (informational; growisofs -Z allows raw files).
    has_iso9660 = False
    if size >= 17 * SECTOR_BYTES:
        with image_path.open("rb") as f:
            f.seek(16 * SECTOR_BYTES)
            has_iso9660 = b"CD001" in f.read(32)

    expected_sha = None
    actual_sha = None
    if sha256_path is not None:
        expected_sha = parse_sha256_file(sha256_path)
        if verify_hash:
            actual_sha = sha256_file(image_path)
            if actual_sha != expected_sha:
                errors.append(
                    f"SHA-256 mismatch: actual {actual_sha} != expected {expected_sha}"
                )

    return {
        "ok": not errors,
        "path": str(image_path.resolve()),
        "bytes": size,
        "sectors": sectors,
        "rubs": sectors // RUB_SECTORS,
        "has_iso9660_pvd": has_iso9660,
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "errors": errors,
    }


def read_disc_structure_sg(drive: str, fmt: int) -> tuple[int, bytes, bytes]:
    fd = os.open(drive, os.O_RDONLY | os.O_NONBLOCK)
    try:
        buf = (ctypes.c_ubyte * 4096)()
        sb = (ctypes.c_ubyte * 64)()
        cdb = (ctypes.c_ubyte * 12)(0xAD, 0x01, 0, 0, 0, 0, 0, fmt, 0x10, 0x00, 0, 0)
        hdr = _SgIoHdr(
            interface_id=ord("S"),
            dxfer_direction=SG_DXFER_FROM_DEV,
            cmd_len=12,
            mx_sb_len=64,
            dxfer_len=4096,
            dxferp=ctypes.cast(buf, ctypes.c_void_p),
            cmdp=ctypes.cast(cdb, ctypes.c_void_p),
            sbp=ctypes.cast(sb, ctypes.c_void_p),
            timeout=10000,
        )
        fcntl.ioctl(fd, SG_IO, hdr)
        return int(hdr.status), bytes(sb[: hdr.sb_len_wr]), bytes(buf)
    finally:
        os.close(fd)


def find_mount_point(drive: str) -> str | None:
    resolved = str(Path(drive).resolve())
    with open("/proc/mounts", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in (drive, resolved):
                return parts[1]
    return None


def inspect_drive(drive: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["dvd+rw-mediainfo", drive],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "LC_ALL": "C"},
    )
    media = parse_mediainfo(proc.stdout + "\n" + proc.stderr)
    media["mediainfo_rc"] = proc.returncode
    media["mount_point"] = find_mount_point(drive)

    for label, fmt, parser in (
        ("di", 0x00, parse_bd_di),
        ("dds", 0x08, parse_bd_dds),
        ("dfl", 0x09, parse_bd_dfl),
    ):
        try:
            st, sb, data = read_disc_structure_sg(drive, fmt)
            if st == 0:
                media[label] = parser(data)
            else:
                sk, asc, ascq = (sb[2] & 0xF, sb[12], sb[13]) if len(sb) > 13 else (0, 0, 0)
                media[label] = {"ok": False, "status": st, "sense": f"{sk:x}/{asc:02x}/{ascq:02x}"}
        except OSError as exc:
            media[label] = {"ok": False, "error": str(exc)}
    return media


def evaluate_blank_preflight(
    image_check: dict[str, Any],
    drive_info: dict[str, Any],
    *,
    expected_mid: str = "VERBAT-IMe",
    expected_drive_substr: str = "BH12NS30",
    speed: float = 6.0,
    leadout_margin_sectors: int = DEFAULT_LEADOUT_MARGIN_SECTORS,
    growisofs_path: str | None = None,
) -> dict[str, Any]:
    """Pure fail-closed gate deciding whether a blank BD-R SRM is safe to write."""
    errors: list[str] = []
    if not image_check.get("ok"):
        errors.extend(image_check.get("errors", ["image check failed"]))
    if not growisofs_path:
        errors.append("growisofs not found on PATH")
    inquiry = drive_info.get("inquiry") or ""
    if expected_drive_substr and expected_drive_substr not in inquiry:
        errors.append(f"unexpected drive {inquiry!r} (expected substring {expected_drive_substr!r})")
    if drive_info.get("mount_point"):
        errors.append(f"drive is currently mounted at {drive_info['mount_point']}")
    if drive_info.get("profile_hex") != 0x41:
        errors.append(
            f"mounted media is {drive_info.get('mounted_media')!r} (profile {drive_info.get('profile_hex')}), expected BD-R SRM (0x41)"
        )
    if drive_info.get("disc_status") != "blank":
        errors.append(
            f"disc status is {drive_info.get('disc_status')!r}, not 'blank' — refusing to touch recorded media"
        )
    if drive_info.get("last_session_state") != "empty":
        errors.append(
            f"last session state is {drive_info.get('last_session_state')!r}, expected 'empty'"
        )
    di = drive_info.get("di") or {}
    actual_mid = di.get("mid") if di.get("ok") else None
    if expected_mid and actual_mid != expected_mid:
        errors.append(f"BD-R MID is {actual_mid!r}, expected {expected_mid!r}")

    tracks = drive_info.get("tracks") or []
    t1 = next((t for t in tracks if t.get("number") == 1), None)
    if not t1:
        errors.append("missing Track #1 info from dvd+rw-mediainfo")
    else:
        if t1.get("start_lba") != 0 or t1.get("next_writable_lba") != 0:
            errors.append(
                f"Track #1 start/NWA is {t1.get('start_lba')}/{t1.get('next_writable_lba')}, expected 0/0"
            )
        free_blocks = t1.get("free_blocks") or 0
        needed = int(image_check.get("sectors", 0)) + leadout_margin_sectors
        if free_blocks < needed:
            errors.append(
                f"blank free blocks {free_blocks} < required {needed} (image + {leadout_margin_sectors} lead-out margin)"
            )

    speeds = drive_info.get("write_speeds") or []
    if speeds and not any(abs(s - speed) < 0.2 for s in speeds):
        errors.append(f"requested speed {speed}x not in drive supported speeds {speeds}")

    return {"ready_to_burn": not errors, "errors": errors}


def evaluate_recorded_disc(
    drive_info: dict[str, Any],
    *,
    expected_sectors: int,
    expected_mid: str | None = "VERBAT-IMe",
) -> dict[str, Any]:
    """Verify unspared BD-R SRM physical layout via DDS, DFL, and Track #1."""
    errors: list[str] = []
    if drive_info.get("profile_hex") != 0x41:
        errors.append(f"profile is {drive_info.get('profile_hex')}, expected BD-R SRM (0x41)")
    di = drive_info.get("di") or {}
    if expected_mid and (not di.get("ok") or di.get("mid") != expected_mid):
        errors.append(f"MID is {di.get('mid')!r}, expected {expected_mid!r}")
    dds = drive_info.get("dds") or {}
    if not dds.get("ok"):
        errors.append(f"DDS unavailable: {dds}")
    else:
        if dds.get("lba0_psn") != EXPECTED_BD_DATA_START_PSN:
            errors.append(
                f"DDS LBA 0 PSN is {hex(dds.get('lba0_psn', 0))}, expected 0x100000 (spare area shift detected!)"
            )
        for field in ("isa0_clusters", "osa_clusters", "isa1_clusters"):
            if dds.get(field) != 0:
                errors.append(f"DDS {field}={dds.get(field)} (expected 0 for unspared SRM)")
        if dds.get("defect_list_psn") != 0:
            errors.append(f"DDS defect_list_psn={hex(dds['defect_list_psn'])} (expected 0)")
    dfl = drive_info.get("dfl") or {}
    if dfl.get("ok") and not dfl.get("empty"):
        errors.append(f"non-empty defect list: {dfl}")
    tracks = drive_info.get("tracks") or []
    t1 = next((t for t in tracks if t.get("number") == 1), None)
    if not t1:
        errors.append("Track #1 missing")
    else:
        if t1.get("start_lba") != 0:
            errors.append(f"Track #1 start_lba={t1.get('start_lba')}, expected 0")
        if t1.get("size_sectors") != expected_sectors:
            errors.append(
                f"Track #1 size={t1.get('size_sectors')}, expected {expected_sectors}"
            )
    if drive_info.get("read_capacity_sectors") != expected_sectors:
        errors.append(
            f"READ CAPACITY={drive_info.get('read_capacity_sectors')}, expected {expected_sectors}"
        )
    return {"layout_ok": not errors, "errors": errors}


def sample_lba_positions(total_sectors: int, count: int) -> list[int]:
    if total_sectors <= 0:
        return []
    anchors = {0, 1, 31, 32, total_sectors - 32, total_sectors - 1}
    if count > len(anchors):
        step = max(1, (total_sectors - 1) // max(1, count - 1))
        for i in range(count):
            anchors.add(min(total_sectors - 1, i * step))
    return sorted(x for x in anchors if 0 <= x < total_sectors)


def verify_readback_sectors(
    drive: str, image_path: Path, total_sectors: int, sample_count: int = 32
) -> dict[str, Any]:
    lbas = sample_lba_positions(total_sectors, sample_count)
    matched = 0
    differing: list[int] = []
    unreadable: list[dict[str, Any]] = []
    with open(drive, "rb", buffering=0) as dev, image_path.open("rb") as iso:
        for lba in lbas:
            offset = lba * SECTOR_BYTES
            iso.seek(offset)
            expected = iso.read(SECTOR_BYTES)
            try:
                dev.seek(offset)
                actual = dev.read(SECTOR_BYTES)
            except OSError as exc:
                unreadable.append({"lba": lba, "error": str(exc)})
                continue
            if len(actual) != SECTOR_BYTES:
                unreadable.append({"lba": lba, "error": f"short read ({len(actual)} bytes)"})
            elif actual == expected:
                matched += 1
            else:
                differing.append(lba)
    return {
        "sampled": len(lbas),
        "matched": matched,
        "differing": differing,
        "unreadable": unreadable,
        "ok": len(differing) == 0 and matched > 0,
    }


def build_growisofs_command(drive: str, image_path: Path, speed: float) -> list[str]:
    speed_str = str(int(speed)) if float(speed).is_integer() else str(speed)
    return [
        "growisofs",
        "-use-the-force-luke=spare:none",
        "-dvd-compat",
        f"-speed={speed_str}",
        "-Z",
        f"{drive}={image_path.resolve()}",
    ]


def cmd_preflight(args: argparse.Namespace) -> int:
    img = check_image_file(
        Path(args.image),
        sha256_path=Path(args.sha256_file) if args.sha256_file else None,
        expected_sectors=args.expected_sectors,
        verify_hash=not args.skip_hash,
    )
    drive_info = inspect_drive(args.drive)
    growisofs_path = shutil.which("growisofs")
    verdict = evaluate_blank_preflight(
        img,
        drive_info,
        expected_mid=args.expected_mid,
        expected_drive_substr=args.expected_drive,
        speed=args.speed,
        growisofs_path=growisofs_path,
    )
    report = {
        "command": "preflight",
        "drive": args.drive,
        "growisofs": growisofs_path,
        "planned_command": build_growisofs_command(args.drive, Path(args.image), args.speed),
        "image": img,
        "media": drive_info,
        "verdict": verdict,
    }
    print(json.dumps(report, indent=2))
    return 0 if verdict["ready_to_burn"] else 1


def cmd_verify_disc(args: argparse.Namespace) -> int:
    img = check_image_file(
        Path(args.image),
        sha256_path=Path(args.sha256_file) if args.sha256_file else None,
        verify_hash=not args.skip_hash,
    )
    drive_info = inspect_drive(args.drive)
    layout = evaluate_recorded_disc(
        drive_info,
        expected_sectors=img["sectors"],
        expected_mid=args.expected_mid,
    )
    readback = verify_readback_sectors(
        args.drive, Path(args.image), img["sectors"], sample_count=args.samples
    )
    ok = bool(img["ok"] and layout["layout_ok"] and readback["ok"])
    report = {
        "command": "verify-disc",
        "drive": args.drive,
        "image": img,
        "media": drive_info,
        "layout": layout,
        "readback": readback,
        "ok": ok,
    }
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


def cmd_burn(args: argparse.Namespace) -> int:
    if not args.yes_write:
        print("Refusing irreversible BD-R write without --yes-write.", file=sys.stderr)
        return 2
    img = check_image_file(
        Path(args.image),
        sha256_path=Path(args.sha256_file) if args.sha256_file else None,
        expected_sectors=args.expected_sectors,
        verify_hash=not args.skip_hash,
    )
    drive_info = inspect_drive(args.drive)
    growisofs_path = shutil.which("growisofs")
    verdict = evaluate_blank_preflight(
        img,
        drive_info,
        expected_mid=args.expected_mid,
        expected_drive_substr=args.expected_drive,
        speed=args.speed,
        growisofs_path=growisofs_path,
    )
    if not verdict["ready_to_burn"]:
        print(json.dumps({"command": "burn", "stage": "preflight", "verdict": verdict}, indent=2))
        return 1

    cmd = build_growisofs_command(args.drive, Path(args.image), args.speed)
    log_path = Path(args.log) if args.log else Path(args.image).with_suffix(".burn.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as logf:
        logf.write(f"# Command: {' '.join(cmd)}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
        rc = proc.wait()
        logf.write(f"\n# Exit code: {rc}\n")
    if rc != 0:
        print(f"growisofs exited with code {rc}; see {log_path}", file=sys.stderr)
        return rc

    # Allow drive finalization/reload to settle before DDS + read-back verification.
    time.sleep(args.settle_seconds)
    after_info = inspect_drive(args.drive)
    layout = evaluate_recorded_disc(
        after_info, expected_sectors=img["sectors"], expected_mid=args.expected_mid
    )
    readback = verify_readback_sectors(
        args.drive, Path(args.image), img["sectors"], sample_count=args.samples
    )
    ok = bool(layout["layout_ok"] and readback["ok"])
    report = {
        "command": "burn",
        "log": str(log_path.resolve()),
        "layout": layout,
        "readback": readback,
        "ok": ok,
    }
    print(json.dumps(report, indent=2))
    if args.eject and DEFAULT_TRAY_SCRIPT.exists():
        subprocess.run([str(DEFAULT_TRAY_SCRIPT), "open"], check=False)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--drive", default="/dev/sr0")
        p.add_argument("--image", required=True)
        p.add_argument("--sha256-file")
        p.add_argument("--skip-hash", action="store_true")
        p.add_argument("--expected-mid", default="VERBAT-IMe")

    p_pre = sub.add_parser("preflight", help="read-only check for blank unspared BD-R readiness")
    add_common(p_pre)
    p_pre.add_argument("--expected-drive", default="BH12NS30")
    p_pre.add_argument("--expected-sectors", type=int, default=12_200_000)
    p_pre.add_argument("--speed", type=float, default=6.0)
    p_pre.set_defaults(func=cmd_preflight)

    p_ver = sub.add_parser("verify-disc", help="read-only DDS + bit-exact read-back check on a burned BD-R")
    add_common(p_ver)
    p_ver.add_argument("--samples", type=int, default=32)
    p_ver.set_defaults(func=cmd_verify_disc)

    p_burn = sub.add_parser("burn", help="run preflight, burn unspared BD-R SRM, and verify")
    add_common(p_burn)
    p_burn.add_argument("--expected-drive", default="BH12NS30")
    p_burn.add_argument("--expected-sectors", type=int, default=12_200_000)
    p_burn.add_argument("--speed", type=float, default=6.0)
    p_burn.add_argument("--samples", type=int, default=32)
    p_burn.add_argument("--settle-seconds", type=float, default=15.0)
    p_burn.add_argument("--log")
    p_burn.add_argument("--eject", action="store_true")
    p_burn.add_argument("--yes-write", action="store_true")
    p_burn.set_defaults(func=cmd_burn)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
