# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot launcher. Only --measure-split selects the physical geo command."""
import argparse
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

PIN = '475ff9b7f4fe80e1bcad518705925a10cfa17517'
SOURCE = '/home/jun/git/disc-probe'
GEO = ['geo', '--media', 'bd', '--drive', '/dev/sr0', '--speed', '8990',
       '--ranges', '0-12199968', '--reps', '48', '--max-targets', '48',
       '--host-delay-ms', '35', '--bd-zones', '25', '--no-animation']


def stage(root):
    archive = subprocess.check_output(['git', '--no-replace-objects', '-C', SOURCE,
                                       'archive', '--format=tar', PIN, 'discprobe', 'LICENSE'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(root, filter='data')
    package = root / 'discprobe'
    geo = package / 'geo.py'
    code = geo.read_text()
    anchor = '        tp.setup()\n'
    if code.count(anchor) != 1:
        raise RuntimeError('unexpected Ladder setup site')
    geo.write_text(code.replace(anchor, anchor + '''        if self.media == 'bd' and tp.summary.get('args', {}).get('bd_angular') is True:
            from . import split_proof
            split_proof.verify(self)
'''))
    shutil.copyfile(Path(__file__).with_name('split_proof.py'), package / 'split_proof.py')
    if 'discprobe' in sys.modules:
        raise RuntimeError('discprobe already imported')
    sys.path.insert(0, str(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--measure-split', action='store_true', required=True)
    parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        stage(Path(tmp))
        from discprobe import split_proof, __main__
        split_proof.prepare()
        __main__.main(GEO)


if __name__ == '__main__':
    main()
