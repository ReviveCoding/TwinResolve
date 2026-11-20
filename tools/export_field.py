"""Export the exact numeric subset needed for the published field refit."""
import argparse
from pathlib import Path

import numpy as np


def export(source, destination):
    with np.load(source, allow_pickle=False) as original:
        arrays = {k: original[k] for k in ('site', 'role', 'static', 'y', 'seq', 'exposure')}
        _, arrays['session'] = np.unique(original['trace'], return_inverse=True)
    np.savez_compressed(destination, **arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field_fresh_npz', type=Path)
    parser.add_argument('destination_npz', type=Path)
    args = parser.parse_args()
    export(args.field_fresh_npz, args.destination_npz)
