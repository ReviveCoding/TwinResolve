"""Rebuild a historical study workspace from a hash-verified evidence release."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

STUDIES = Path(__file__).resolve().parents[1] / 'experiments'
RELEASES = json.loads((STUDIES / 'releases.json').read_text(encoding='utf-8'))


def restore(stage, archive_dir, destination):
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    # The metered dispatch code imports its five-minute simulator as a sibling directory.
    stages = ['control', 'metered'] if stage == 'metered' else [stage]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        workspace = Path(temp) / 'study'
        workspace.mkdir()
        for name in stages:
            release = RELEASES[name]
            archive = archive_dir / release['archive']
            with archive.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != release['sha256']:
                    raise ValueError(f'Archive checksum mismatch: {archive.name}')
                stream.seek(0)
                with ZipFile(stream) as zipped:
                    for member in zipped.infolist():
                        path = PurePosixPath(member.filename)
                        if path.is_absolute() or '..' in path.parts or '\\' in member.filename or ':' in member.filename:
                            raise ValueError(f'Invalid archive member: {member.filename!r}')
                        zipped.extract(member, workspace)
            shutil.copytree(STUDIES / name, workspace, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        workspace.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=sorted(RELEASES))
    parser.add_argument('--archives', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    restore(args.stage, args.archives, args.output)
    print(args.output.resolve())
