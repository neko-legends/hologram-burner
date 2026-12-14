# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline only. Mock transport reads from an independently opened original ISO."""
import io
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import split_geo

SCRATCH = Path('/mnt/scratch/kai-print-1214/geometry')
OLD = Path('/mnt/scratch/kai-bd-calibration-20261213/dense-2232/results/geo-sr0-20261213-223448')


class AtCache(Exception):
    pass


class ImageDrive:
    def __init__(self, stream):
        self.stream = stream
        self.fua = []
        self.change = lambda a, data: data
        self.cap = struct.pack('>II', 12199999, 2048)
        self.profile = 0x41
        self.failure = None

    def execute(self, cdb, size, direction, timeout_s):
        op = cdb[0]
        status = 0
        if op == 0x46:
            data = struct.pack('>IHH', 4, 0, self.profile)
        elif op == 0x25:
            data = self.cap
        elif op in (0x43, 0x51, 0x52):
            status, data = 2, b''  # optional TOC, disc and track info unavailable
        elif op == 0:
            data = b''
        elif op in (0xa8, 0x28):
            if self.tp._experiment == 'cache':
                raise AtCache
            a, count = (struct.unpack('>II', cdb[2:10]) if op == 0xa8 else
                        struct.unpack('>IxH', cdb[2:9]))
            if size != count * 2048 or a + count > 12200000:
                raise AssertionError('bad transfer')
            data = os.pread(self.stream.fileno(), size, a * 2048)
            if cdb[1] == 8:
                self.fua.append((a, count))
                data = self.change(a, data)
                if a == self.failure:
                    status = 2
        else:
            raise AssertionError(f'unexpected opcode {op}')
        return ScsiResult(status, data, None, 0, 1)


class Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        proof.prepare()
        cls.blocks = proof._prepared
        print('Original ISO, pinned spec and regeneration:', len(cls.blocks), 'units', flush=True)

    def ladder(self, media='bd', angular=True):
        stream = proof.BASE.with_suffix('.iso').open('rb')
        self.addCleanup(stream.close)
        drive = ImageDrive(stream)
        sectors = {'bd': 32, 'dvd': 16, 'cd': 1}[media]
        drive.profile = {'bd': 0x41, 'dvd': 0x11, 'cd': 0x09}[media]
        ladder = Ladder(drive, media=media, sectors=sectors, speed_kbs=None, ranges=[(0, 12199968)])
        drive.tp = ladder.tp
        ladder.tp.summary['args'] = dict(media=media, bd_angular=angular, sim=None)
        proof._prepared = self.blocks
        return ladder

    def test_fresh_hook(self):
        ladder = self.ladder()
        tp = ladder.tp
        with self.assertRaises(AtCache):
            ladder.run()
        self.assertEqual(tp.dev.fua, [(a, 32) for a in sorted(self.blocks)])
        self.assertEqual(len(tp.dev.fua), 380)
        self.assertEqual(tp.summary['disc_identity'], proof.ABSENT)
        self.assertEqual(tp.reserved_lba, [(0, 32), (12199168, 12199200)])
        self.assertEqual(tp.summary['reserved_lba'], tp.reserved_lba)
        self.assertEqual(tp.safe_ranges([(0, 12199968)]), [(3040, 12196160)])
        for a in [0, 21, 3008, 12196160, 12199168]:
            with self.assertRaisesRegex(RuntimeError, 'reserved'):
                tp._read(a, 32)
        with self.assertRaisesRegex(RuntimeError, 'no prepared'):
            proof.verify(ladder)

    def test_other_paths(self):
        for media in ('dvd', 'cd', 'bd'):
            with self.subTest(media=media):
                ladder = self.ladder(media, False)
                with self.assertRaises(AtCache):
                    ladder.run()
                self.assertFalse(ladder.tp.dev.fua)
                self.assertEqual(len(ladder.tp.reserved_lba), 4)
                self.assertIs(proof._prepared, self.blocks)

    def test_read_failures_atomic(self):
        for location in [0, 4063392, 4066400, 8133152, 8136160, 12199168]:
            for fault in (lambda b: b[:-1], lambda b: b+b'x', lambda b: b[:-1]+bytes([b[-1]^1]),
                          lambda b: discid.MAGIC + b[len(discid.MAGIC):]):
                with self.subTest(location=location, fault=fault):
                    ladder = self.ladder()
                    ladder.tp.dev.change = lambda a, b: fault(b) if a == location else b
                    with self.assertRaisesRegex(RuntimeError, 'FUA'):
                        ladder.run()
                    self.assertEqual(ladder.tp.reserved_lba, proof.SLOTS)
                    self.assertEqual(ladder.tp.summary['reserved_lba'], proof.SLOTS)
        ladder = self.ladder()
        ladder.tp.dev.failure = 8133152
        with self.assertRaisesRegex(RuntimeError, 'READ\\(12\\)'):
            ladder.run()
        self.assertEqual(ladder.tp.reserved_lba, proof.SLOTS)

    def test_bad_identity_layout_or_capacity(self):
        for fault in ('ok', 'unreadable', 'hash_mismatch', 'absent-copy', 'reservation', 'label',
                      'resume', 'sim', 'profile', 'count', 'bytes', 'short'):
            with self.subTest(fault=fault):
                ladder = self.ladder()
                tp = ladder.tp
                tp.setup()
                copies = tp.summary['disc_identity']['copies']
                if fault == 'absent-copy':
                    copies.pop()
                elif fault == 'reservation':
                    tp.reserved_lba.append((4066400, 4066432))
                elif fault == 'label':
                    tp.summary['random_label'] = {'avoid_lba': [[32, 64]]}
                elif fault == 'resume':
                    ladder.resume = ('saved', [])
                elif fault == 'sim':
                    tp.summary['simulated'] = True
                elif fault == 'profile':
                    tp.summary['setup']['profile'] = '0x0043'
                elif fault == 'count':
                    tp.dev.cap = struct.pack('>II', 12200000, 2048)
                elif fault == 'bytes':
                    tp.dev.cap = struct.pack('>II', 12199999, 4096)
                elif fault == 'short':
                    tp.dev.cap = tp.dev.cap[:-1]
                else:
                    copies[-1]['status'] = fault
                initial = tp.reserved_lba.copy()
                with self.assertRaisesRegex(RuntimeError, 'refused'):
                    proof.verify(ladder)
                self.assertEqual(tp.reserved_lba, initial)
                self.assertFalse(tp.dev.fua)

    def test_corrupt_iso_and_spec(self):
        raw = proof.BASE.with_suffix('.image.json').read_bytes()
        for bad in [raw[:-5], raw.replace(b'true', b'1'), raw.replace(b'A5', b'B9'),
                    raw.replace(b'"lead_lba": 0', b'"lead_lba": 32')]:
            with self.assertRaisesRegex(RuntimeError, 'sidecar'):
                proof.validate_spec(bad)
        a = 4066400
        unit = self.blocks[a]
        class Corrupt(io.BytesIO):
            def seek(self, offset):
                return super().seek(offset - a*2048)
        for bad in [unit[:-1], unit[:2048]+discid.MAGIC+unit[2048+len(discid.MAGIC):]]:
            with self.assertRaisesRegex(RuntimeError, 'ISO'):
                proof.image_blocks(Corrupt(bad), [(a, unit)])

    def test_stock_export_rejects_old(self):
        # Stock CLI may write diagnostics beside a rejected summary. Never point it at evidence.
        folder = ROOT / OLD.name
        folder.mkdir()
        for name in ('summary.json', 'targets.csv'):
            shutil.copyfile(OLD / name, folder / name)
        output = ROOT / 'old.json'
        proc = subprocess.run([sys.executable, '-B', '-m', 'discprobe', 'disexport', '--media', 'bd',
                               '--geo', str(folder / 'summary.json'), '--sectors', '12219392',
                               '--output', str(output)], cwd=ROOT, text=True, capture_output=True)
        print('Stock disexport:', proc.returncode, proc.stderr.strip(), flush=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('extrapolated radii', proc.stderr)
        self.assertIn('37.8318', proc.stderr)
        self.assertIn('49.2813', proc.stderr)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        ROOT = Path(tmp)
        split_geo.stage(ROOT)
        from discprobe import discid, split_proof as proof
        from discprobe.geo import Ladder
        from discprobe.scsi import ScsiResult
        unittest.main(verbosity=2)
