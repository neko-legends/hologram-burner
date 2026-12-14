# SPDX-License-Identifier: GPL-3.0-or-later
"""Evidence specific to the 2026-12-13 split calibration; imported in the disposable package only."""
import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np

from . import bd, calibdisc, discid, imagedisc, mmc, reserved

BASE = Path('/mnt/scratch/kai-bd-calibration-20261213/bd-calib-verbat-ime-split')
ISO_HASH = 'c45734f5f9ed0826ac094ccebab9a01f7640ff44e13606fa9b46d009fa8e7ec2'
SPEC_HASH = 'd5bb8d7e8472e34b193b8f27e3a85d849b03dcbddcff5822f3607bce819675c5'
TOTAL, UNIT, SIZE = 12200000, 32, 2048
STARTS = [21, 4066400, 8133152, 12199168]
SLOTS = [(x // UNIT * UNIT, (x // UNIT + 1) * UNIT) for x in STARTS]
# From stock exclude_ranges: 3000 sectors per side rounded out to a unit.
WINDOWS = [(a - 3008, z + 3008) for a, z in SLOTS[1:3]]
ABSENT = dict(status='absent', reason='absent', hash_verified=False, all_valid_agree=None,
              format_version=2, record=None,
              copies=[dict(index=i, lba=x, status='missing') for i, x in enumerate(STARTS)])
_prepared = None


def require(ok, reason):
    if not ok:
        raise RuntimeError('split verification refused: ' + reason)


def validate_spec(raw):
    # Exact byte allowlist also rejects extra keys, duplicate keys and numeric coercion.
    require(hashlib.sha256(raw).hexdigest() == SPEC_HASH, 'not the original split sidecar')
    spec = json.loads(raw)
    u, v = calibdisc.geometry(spec['r0_mm'], spec['pitch_um'], spec['bit_nm'])
    require(spec['kind'] == 'blu-ray-calibration' and spec['media'] == 'bd' and spec['split'] is True
            and spec['first_lba'] == spec['lead_lba'] == 0 and spec['total_sectors'] == TOTAL
            and spec['textures'] == [spec['light'], spec['dark']] == ['B9', 'A5']
            and (u, v) == (spec['u'], spec['v']) and discid.positions(TOTAL) == STARTS,
            'unsupported layout or geometry')
    return spec


def regenerate(spec):
    design = calibdisc.split_picture(spec['line_deg'])
    require(imagedisc.cell_mm(design) == spec['cell_mm'] and
            imagedisc.group_bytes(design, 'bd') == spec['group_bytes'], 'grid mismatch')
    for lo, hi in [SLOTS[0], *WINDOWS, SLOTS[-1]]:
        require(0 <= lo < hi <= TOTAL and lo % UNIT == hi % UNIT == 0, 'invalid block range')
        for a in range(lo, hi, UNIT):
            q = imagedisc._sector_q(design, spec['textures'], spec['u'], spec['v'],
                                    spec['bit_nm'] * 1e-6, a, UNIT, None, 'bd')
            yield a, (q ^ bd.masks(np.arange(a, a + UNIT))).tobytes()


def compare(a, data, expected, source):
    require(type(data) is bytes and len(data) == len(expected) == SIZE * UNIT,
            f'{source} transfer length/type at {a}')
    for i in range(UNIT):
        sector = slice(i * SIZE, (i + 1) * SIZE)
        require(data[sector] == expected[sector], f'{source} mismatch at LBA {a+i}')


def image_blocks(stream, generated):
    blocks = {}
    for a, expected in generated:
        stream.seek(a * SIZE)
        data = stream.read(UNIT * SIZE)
        if a == 0:
            # The empty ISO9660 header has creation timestamps. It is bound by
            # the full ISO hash, never classified as ordinary or released.
            expected = expected[:16*SIZE] + data[16*SIZE:21*SIZE] + expected[21*SIZE:]
        compare(a, data, expected, 'ISO')
        blocks[a] = data
    return blocks


def prepare():
    global _prepared
    _prepared = None
    spec = validate_spec(BASE.with_suffix('.image.json').read_bytes())
    path = BASE.with_suffix('.iso')
    require(not Path(str(path) + '.writing').exists() and stat.S_ISREG(path.lstat().st_mode),
            'unfinished or non-regular ISO')
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        require(before.st_size == TOTAL * SIZE and hashlib.file_digest(stream, 'sha256').hexdigest() == ISO_HASH,
                'wrong image length or digest')
        blocks = image_blocks(stream, regenerate(spec))
        require(os.fstat(stream.fileno()).st_ctime_ns == before.st_ctime_ns, 'image changed')
    _prepared = blocks


def verify(ladder):
    global _prepared
    blocks, _prepared = _prepared, None  # one inspection; never carry a grant into another run
    require(blocks is not None, 'no prepared evidence')
    tp = ladder.tp
    summary = tp.summary
    args, setup = summary['args'], summary['setup']
    require(ladder.media == tp.media == tp.family == args['media'] == setup['family'] == 'bd'
            and args['bd_angular'] is True and not args['sim'] and not summary.get('simulated')
            and ladder.resume is None and not ladder.completion_sectors and not tp.audio
            and setup['profile'] == '0x0041' and setup['capacity_source'] == 'read capacity'
            and tp.last_lba == setup['last_lba'] == TOTAL - 1 and tp.method == setup['read_method'] == 'read12'
            and tp.sectors == tp.block == ladder.block == setup['block_sectors'] == setup['sectors_per_read'] == UNIT,
            'not fresh BD-R SRM CAV setup')
    require(summary['disc_identity'] == ABSENT and tp.reserved_lba == summary['reserved_lba'] == SLOTS
            and not summary.get('random_label'), 'identity or reservations differ')
    outer = [SLOTS[0], SLOTS[-1]]
    remaining = reserved.exclude_ranges([(0, TOTAL)], outer, UNIT)
    require(tp.safe_ranges([(0, TOTAL)]) == [(remaining[0][0], WINDOWS[0][0]),
            (WINDOWS[0][1], WINDOWS[1][0]), (WINDOWS[1][1], remaining[0][1])], 'unexpected guards')
    cap = tp._cmd(mmc.read_capacity(), 8)
    require(cap.ok and cap.sense is None and len(cap.data) == 8 and
            mmc.parse_capacity(cap.data) == dict(last_lba=TOTAL-1, block_length=SIZE), 'READ CAPACITY')
    for lo, hi in [SLOTS[0], *WINDOWS, SLOTS[-1]]:
        for a in range(lo, hi, UNIT):
            r = tp._read(a, UNIT, fua=True, label='disc-identity')
            require(r.ok and r.sense is None, f'READ(12) at {a}')
            compare(a, r.data, blocks[a], 'FUA')
    print(f'BD split proof: ISO {ISO_HASH}, sidecar {SPEC_HASH}; four absent copies; '
          f'FUA verified {WINDOWS} plus both retained edge blocks; releasing only {SLOTS[1:3]}', flush=True)
    tp.reserved_lba[:] = outer
    summary['reserved_lba'] = list(outer)
