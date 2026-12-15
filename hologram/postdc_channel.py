"""Offline post-DC 10-bit 17PP user-sector simulation and independent Probe.dll verifier.

Uses the global 17PP transition-density extremum pair indexed by post-DC bit
position P = b + d(b) so 2-bit 17PP word phase stays locked across all 28 DC
control slots per frame:
  HIGH = '1110011101' (6x2T + 3T, E ~ 0.455, low-band level power ~ 0.008)
  LOW  = '0000101011' (8T + 7T,   E ~ 0.149, low-band level power ~ 0.190)

Produces raw 2048-byte user-sector streams (offline regular files only; no drive
access or physical-gain claim).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np

from . import bulk, channel, master, master_verify, parity, recording, spectrum
from . import compass_train as ctrain
from .bulk import BASE, SIZE, UNIT, directory, require
from .master import canonical, publish, single

HIGH_BITS = "1110011101"
LOW_BITS = "0000101011"
INDEX = "frame-local MSB-first post-DC P = b + d(b) (b=0..1239 incl BIS); bits[P % length]"
MAP = "Compass-03 post-DC 10-bit 17PP v1: clockwise Plate v1 / post-DC LDC / pair compensation v1"
LIMITS = (
    "Offline simulation only; geometry from supplied plate manifest. "
    "Spectrum levels proxy not controlled (DC-free 17PP); transitions are not calibrated reflectance. "
    "No hardware, write-strategy or independent standards validation."
)

B_ALL = np.arange(1240)
P_ALL = B_ALL + np.where(B_ALL < 25, 0, 1 + (B_ALL - 25) // 45)
LDC_B = (channel.LDC[:, None] * 8 + np.arange(8)).ravel()
LDC_P = P_ALL[LDC_B]
CENTERS = (2760 + 1932 * np.arange(496)[:, None] + spectrum.SOURCE[LDC_B]).ravel()


def postdc_pattern(bits: str) -> np.ndarray:
    """Return 1240 pre-DC source bits sampled at post-DC index P % len(bits)."""
    spectrum.pattern(bits)
    arr = np.array(list(bits), dtype=np.uint8)
    return arr[P_ALL % len(bits)]


def codebook_info(high_bits: str = HIGH_BITS, low_bits: str = LOW_BITS) -> dict:
    spectrum.pattern(high_bits)
    spectrum.pattern(low_bits)
    require(high_bits != low_bits, "HIGH and LOW patterns must differ")
    return {
        "high_bits": high_bits,
        "low_bits": low_bits,
        "indexing": INDEX,
        "probe_sha256": ctrain.PROBE,
    }


def unique_pairs(items):
    require(len(dict(items)) == len(items), "Ambiguous plate JSON")
    return dict(items)


def parameters(plate: bulk.Plate, info: dict, first: int, count: int, chunk: int) -> dict:
    run = master.parameters(plate, info, first, count, chunk)
    p = plate.params
    raw = (plate.root / "plate.json").read_bytes()
    require(
        sha256(raw).hexdigest() == plate.hash
        and canonical(json.loads(raw, object_pairs_hook=unique_pairs)) == canonical(p),
        "Plate changed",
    )
    require(
        (p["handedness"], p["sectors"], p["tracks"], p["samples"]) == (-1, 12200000, 576, 537),
        "Expected clockwise BD plate grid",
    )
    if run["scope"] == "full simulation":
        require(p["bands"] == 163, "Expected 163 bands")
    return dict(run, mapping=MAP, limitations=LIMITS)


class Writer:
    def __init__(self, plate: bulk.Plate, info: dict):
        self.plate = plate
        high = postdc_pattern(info["high_bits"])[LDC_B]
        low = postdc_pattern(info["low_bits"])[LDC_B]
        self.low = np.tile(low, 496)
        self.diff = np.flatnonzero(np.tile(high != low, 496))
        self.offsets = CENTERS[self.diff]
        self.dest = recording.permutation()

    def target(self, rub: int) -> np.ndarray:
        bits = self.low.copy()
        bits[self.diff] ^= self.plate.labels(rub, self.offsets)
        target = np.empty((248, 304), np.uint8)
        target.ravel()[self.dest] = np.packbits(bits).reshape(496, 152)
        return target


def _init(plate: bulk.Plate, info: dict):
    global _WRITER
    _WRITER = Writer(plate, info)


def _part(job):
    root, identity, meta = job
    dest = root / master.chunk_name(meta)
    if dest.exists() or dest.is_symlink():
        directory(dest)
        return True
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "part"
        stage.mkdir()
        h = sha256()
        with (stage / "user.bin").open("xb") as f:
            for rub in range(meta["rub"], meta["rub"] + meta["units"]):
                data = parity.encode(_WRITER.target(rub), bulk.stream(rub))
                f.write(data)
                h.update(data)
        (stage / "meta.json").write_bytes(canonical(dict(meta, run=identity, sha256=h.hexdigest())))
        publish(stage, dest)
    return False


def build(plate: bulk.Plate, run: dict, output: Path, workers: int) -> dict:
    require(workers > 0, "Positive worker count required")
    output = Path(output).absolute()
    parent = directory(output.parent)
    require(not output.exists() and not output.is_symlink(), "Output exists")
    require(not output.is_relative_to(plate.root), "Output inside plate")
    root = directory(parent / (output.name + ".parts"), create=True)
    require(not plate.root.is_relative_to(root), "Parts directory overlaps plate")
    with master.locked(root):
        require(not output.exists() and not output.is_symlink(), "Output exists")
        raw = canonical(run)
        config = root / "run.json"
        if config.exists() or config.is_symlink():
            require(single(config).read_bytes() == raw, "Different run")
        else:
            require(not any(root.glob("rub-*")), "Missing run")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                file = Path(tmp) / "run"
                file.write_bytes(raw)
                publish(file, config)
        identity = sha256(raw).hexdigest()
        jobs = ((root, identity, m) for m in master.ranges(run))
        resumed = 0
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init,
            initargs=(plate, run["patterns"]),
        ) as pool:
            while batch := list(islice(jobs, workers * 4)):
                resumed += sum(pool.map(_part, batch))
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            with (stage / "user.bin").open("xb") as out:
                manifest = master.copy_chunks(root, run, out)
            (stage / "manifest.json").write_bytes(canonical(manifest))
            publish(stage, output)
    return {"sha256": manifest["sha256"], "chunks": len(manifest["chunks"]), "resumed": resumed}


def independent_request(plate: bulk.Plate, rub: int, high_bits: str, low_bits: str) -> np.ndarray:
    """Recompute the (248, 304) LDC request using independent scalar-checked mapping."""
    hi = postdc_pattern(high_bits)
    lo = postdc_pattern(low_bits)
    rub * UNIT
    # Map every frame/slot center independently via plate.labels on all 496*1216 LDC bits
    labels = plate.labels(rub, CENTERS)
    bits = np.where(labels, np.tile(hi[LDC_B], 496), np.tile(lo[LDC_B], 496)).astype(np.uint8)
    target = np.empty((248, 304), np.uint8)
    target.ravel()[recording.permutation()] = np.packbits(bits).reshape(496, 152)
    return target


def verify(plate: bulk.Plate, run: dict, output: Path, dotnet: Path, probe: Path,
           samples: list[int], random_count: int, seed: int) -> dict:
    ctrain.pin(probe)
    path, digest = master_verify.inspect_image(output, run)
    cmd = [str(dotnet), str(probe)]
    info = run["patterns"]
    hi_bits, lo_bits = info["high_bits"], info["low_bits"]

    # Pick first, last, explicit samples, and deterministic random RUBs
    first, stop = run["first"], run["stop"]
    chosen = {first, stop - 1}
    for s in samples:
        require(first <= s < stop, f"Sample {s} out of range")
        chosen.add(s)
    rng = np.random.default_rng(seed)
    pool = [r for r in range(first, stop) if r not in chosen]
    if pool and random_count > 0:
        take = min(random_count, len(pool))
        for idx in rng.choice(len(pool), size=take, replace=False):
            chosen.add(pool[int(idx)])
    selected = sorted(chosen)

    perm = recording.permutation()
    records = []
    with path.open("rb") as f:
        for rub in selected:
            f.seek((rub - first) * SIZE)
            user = f.read(SIZE)
            require(len(user) == SIZE, f"Short read at RUB {rub}")
            target = independent_request(plate, rub, hi_bits, lo_bits)
            comp = parity.compensate(target, bulk.stream(rub))
            require(comp.user == user, f"User payload mismatch at RUB {rub}")

            psn = BASE + 32 * rub
            _meta, signals, _hashes = spectrum.encode(cmd, psn, user)
            # Verify parity relaxation & untouched parity bytes directly through Probe.dll
            raw_probe = json.loads(subprocess.check_output([*cmd, str(psn), "0"], input=user))
            bis = recording.unpack(raw_probe["bis"]).reshape(496, 3)
            ecc = recording.unpack(raw_probe["ecc"]).reshape(496, 155)
            words = channel.deframe(ecc, perm, bis)
            expected = target.copy()
            for row, col, mask_bit in comp.relaxed:
                expected[row, col] ^= mask_bit
            require(np.array_equal(words[216:], expected[216:]), f"Probe parity mismatch at RUB {rub}")

            # Check transition correlation vs actual mask at cell centers
            # Sample mask at all 496*1932 frame cell centers
            cell_t = 2760 + np.arange(496 * 1932) + 0.5
            mask_cells = plate.labels(rub, cell_t).astype(bool)
            sys_mask = mask_cells[: 432 * 1932]
            par_mask = mask_cells[432 * 1932 :]
            sys_corr = (
                spectrum.measure(signals[0, : 432 * 1932], sys_mask)["low_correlation"]
                if np.any(sys_mask) and not np.all(sys_mask)
                else None
            )
            par_corr = (
                spectrum.measure(signals[0, 432 * 1932 :], par_mask)["low_correlation"]
                if np.any(par_mask) and not np.all(par_mask)
                else None
            )
            rec_out = {
                "rub": rub,
                "psn": psn,
                "relaxed": len(comp.relaxed),
                "sys_edge_corr": sys_corr,
                "par_edge_corr": par_corr,
                "edge_mean": float(signals[0].mean()),
            }
            records.append(rec_out)
            print(json.dumps(rec_out), flush=True)

    # Flipped-bit corruption rejection check on first selected RUB
    with path.open("rb") as f:
        f.seek((selected[0] - first) * SIZE)
        orig = f.read(SIZE)
    corrupt = bytes([orig[0] ^ 1]) + orig[1:]
    psn0 = BASE + 32 * selected[0]
    probe_orig = json.loads(subprocess.check_output([*cmd, str(psn0), "0"], input=orig))
    probe_bad = json.loads(subprocess.check_output([*cmd, str(psn0), "0"], input=corrupt))
    require(probe_orig["ldc"] != probe_bad["ldc"], "Corrupt bit did not change LDC")

    # Separate synthetic 420T/110T held-PSN tone check for this post-DC pair
    synth = {}
    for psn in (0x567880, 0x987640):
        rub = (psn - BASE) // 32
        _, rand_sig, _ = spectrum.encode(cmd, psn, np.random.default_rng(psn).bytes(SIZE))
        for period in (420, 110):
            on = (CENTERS % period) < (period / 2)
            bits = np.where(on, np.tile(postdc_pattern(hi_bits)[LDC_B], 496),
                            np.tile(postdc_pattern(lo_bits)[LDC_B], 496))
            tgt = np.empty((248, 304), np.uint8)
            tgt.ravel()[perm] = np.packbits(bits).reshape(496, 152)
            u_gr = parity.encode(tgt, bulk.stream(rub))
            _, gr_sig, _ = spectrum.encode(cmd, psn, u_gr)
            sys_t = ctrain.tone(gr_sig[:, : 432 * 1932], period, 2760)
            par_t = ctrain.tone(gr_sig[:, 432 * 1932 :], period, 2760 + 432 * 1932)
            rand_sys = ctrain.tone(rand_sig[:, : 432 * 1932], period, 2760)
            rand_par = ctrain.tone(rand_sig[:, 432 * 1932 :], period, 2760 + 432 * 1932)
            require(sys_t["edges"]["signed"] >= 0.10 and sys_t["edges"]["signed"] >= 10 * rand_sys["edges"]["amplitude"],
                    f"Synthetic systematic tone failed at {hex(psn)} {period}T")
            require(par_t["edges"]["signed"] >= 0.12 and par_t["edges"]["signed"] >= 10 * rand_par["edges"]["amplitude"],
                    f"Synthetic parity tone failed at {hex(psn)} {period}T")
            synth[f"{hex(psn)}_{period}T"] = {
                "sys_signed": sys_t["edges"]["signed"],
                "par_signed": par_t["edges"]["signed"],
                "sys_rand": rand_sys["edges"]["amplitude"],
                "par_rand": rand_par["edges"]["amplitude"],
            }

    sys_corrs = [r["sys_edge_corr"] for r in records if r["sys_edge_corr"] is not None]
    par_corrs = [r["par_edge_corr"] for r in records if r["par_edge_corr"] is not None]
    return {
        "sha256": digest,
        "sampled": selected,
        "corrupt_rejected": True,
        "median_sys_edge_corr": float(np.median(sys_corrs)) if sys_corrs else None,
        "median_par_edge_corr": float(np.median(par_corrs)) if par_corrs else None,
        "synthetic_held": synth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("plate", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--first", type=int, required=True)
        cmd.add_argument("--count", type=int, required=True)
        cmd.add_argument("--chunk", type=int, required=True)
        cmd.add_argument("--high-bits", default=HIGH_BITS)
        cmd.add_argument("--low-bits", default=LOW_BITS)
        if name == "build":
            cmd.add_argument("--workers", type=int, default=4)
        else:
            cmd.add_argument("dotnet", type=Path)
            cmd.add_argument("probe", type=Path)
            cmd.add_argument("--sample", type=int, action="append", default=[])
            cmd.add_argument("--random", type=int, default=32)
            cmd.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    start = time.monotonic()
    plate = bulk.Plate(args.plate)
    info = codebook_info(args.high_bits, args.low_bits)
    run = parameters(plate, info, args.first, args.count, args.chunk)
    if args.action == "build":
        result = build(plate, run, args.output, args.workers)
    else:
        result = verify(plate, run, args.output, args.dotnet, args.probe, args.sample, args.random, args.seed)
    print(json.dumps(dict(scope=run["scope"], limitations=LIMITS, seconds=time.monotonic() - start, **result)), flush=True)


if __name__ == "__main__":
    main()
