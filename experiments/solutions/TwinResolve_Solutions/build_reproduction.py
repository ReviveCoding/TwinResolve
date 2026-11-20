"""Compile only the historical dispatch engines required for these experiments."""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
prior = Path(os.environ["TWIN_PRIOR"])
base = Path(os.environ["TWIN_BASE"])
(root / "build").mkdir(exist_ok=True)
(base / "cache").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(prior / "src/build_dispatch.py")], check=True)
subprocess.run([sys.executable, str(base / "src/setup_kernel.py")], check=True)
import kernel
kernel.build()
