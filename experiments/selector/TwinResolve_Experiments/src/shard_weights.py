"""Copy a safetensors checkpoint to byte-identical small shards to bound loader RSS."""
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:3])
target.mkdir(parents=True, exist_ok=True)
for item in source.iterdir():
    if item.suffix in ('.json', '.txt') and item.name != 'model.safetensors.index.json':
        shutil.copy2(item, target / item.name)
with (source / 'model.safetensors').open('rb') as inp:
    size = struct.unpack('<Q', inp.read(8))[0]
    header = json.loads(inp.read(size))
    metadata = header.pop('__metadata__', None)
    keys = sorted(header, key=lambda k: header[k]['data_offsets'][0]); groups = []; group = []; total = 0
    for key in keys:
        start, end = header[key]['data_offsets']
        if group and total + end - start > 96 * 1024**2:
            groups.append(group); group = []; total = 0
        group.append(key); total += end - start
    if group:
        groups.append(group)
    name_map = {}; total_size = 0
    for i, group in enumerate(groups):
        name = f'model-{i+1:05}-of-{len(groups):05}.safetensors'
        h = {'__metadata__':metadata} if metadata else {}; offset = 0
        for key in group:
            start, end = header[key]['data_offsets']; length = end - start
            h[key] = dict(header[key], data_offsets=[offset, offset+length]); offset += length; name_map[key] = name
        total_size += offset
        b = json.dumps(h, separators=(',',':')).encode(); b += b' ' * (-len(b) % 8)
        digest = hashlib.sha256()
        with (target / name).open('wb') as out:
            out.write(struct.pack('<Q',len(b))); out.write(b)
            for key in group:
                start, end = header[key]['data_offsets']; inp.seek(8+size+start); left = end - start
                while left:
                    chunk = inp.read(min(4 << 20, left)); assert chunk; left -= len(chunk); digest.update(chunk); out.write(chunk)
        confirm = hashlib.sha256()
        with (target / name).open('rb') as saved:
            saved.seek(8 + len(b))
            for chunk in iter(lambda: saved.read(4<<20), b''):
                confirm.update(chunk)
        assert digest.digest() == confirm.digest()
(target / 'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total_size}, 'weight_map':name_map}, indent=2))
print(f'{len(name_map)} tensors verified in {len(groups)} shards')
