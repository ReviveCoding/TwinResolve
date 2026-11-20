"""Optionally reconstruct the pinned raw public inputs for the archive support audit."""
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_acn"
COMMIT = "abb7cf15cc7108913e965d4375cc7270d532b65f"

def fetch(item):
    path = RAW / "traces" / (item["digest"] + ".gz")
    if not path.is_file():
        target = "https://raw.githubusercontent.com/tongxin-li/ACN-Data-Static/" + COMMIT + "/" + quote(item["path"])
        with urlopen(Request(target, headers={"User-Agent": "TwinResolve-reproduction/1.0"}), timeout=45) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError("Public input checksum mismatch")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Stored input checksum mismatch")

if __name__ == "__main__":
    records = json.loads((ROOT / "data" / "public_trace_manifest.json").read_text())
    (RAW / "traces").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, records))
    (RAW / "trace_sampling.json").write_text(json.dumps(records))
    (RAW / "trace_public_hashes.json").write_text(json.dumps({r["digest"]: r["sha256"] for r in records}))
