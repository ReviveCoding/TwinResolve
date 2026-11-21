import csv
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from twinresolve import __main__ as checks


class EvidenceIntegrityTests(unittest.TestCase):
    def test_previous_dispatch_constraint_violations_are_rejected(self):
        study = checks.STUDIES / 'metered/twin_dispatch_revision'
        verify = checks.load_study(study / 'verify.py').verify
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(study, root, dirs_exist_ok=True)
            path = root / 'old_confirmation.npz'
            with np.load(path) as archive:
                fields = dict(archive)
            fields['old'][0, 3] = 1
            np.savez(path, **fields)
            with self.assertRaises(ValueError):
                verify(root)

    def test_field_rejects_duplicate_in_place_of_missing_comparison(self):
        rows = checks.read_csv(next((checks.EVIDENCE / 'registered_tables').glob('09_*.csv')))
        results = {}
        sites = {'Caltech': 'caltech', 'Office': 'office_01', 'JPL': 'jpl'}
        models = {'physical': 'physics', 'tree': 'direct', 'treeRes': 'residual'}
        for row in rows:
            if row['Predictor'] in models:
                site = sites[row['Field data'].split()[0]]
                results.setdefault(site, {})[models[row['Predictor']]] = float(row['Session-averaged MAE (A)'])
        rows[1] = rows[0].copy()
        with patch('twinresolve.field.refit', return_value=results), patch.object(checks, 'read_csv', return_value=rows):
            with self.assertRaises(ValueError):
                checks.field()

    def test_registry_rejects_changed_definitions_and_evidence(self):
        source = checks.EVIDENCE / 'registry'
        cases = [
            ('named_contrasts.csv', 'release.normal.P0M.FULL', {'reference': 'B.normal.H0735'}),
            ('named_contrasts.csv', 'interaction.normal', {'linear_weights': '{}'}),
            ('named_contrasts.csv', 'release.stress.H0735.FULL', {'gain': 'nan'}),
            ('conditions.csv', 'R.archive.hist262', {'score': '0'}),
            ('conditions.csv', 'R.archive.hist262', {'status': 'matched_otherwise'}),
        ]
        for name, identifier, changes in cases:
            with self.subTest(name=name, identifier=identifier, changes=changes), TemporaryDirectory() as tmp:
                root = Path(tmp)
                shutil.copytree(source, root / 'registry')
                path = root / 'registry' / name
                rows = checks.read_csv(path)
                key = 'cell_id' if name == 'conditions.csv' else 'id'
                row = next(row for row in rows if row[key] == identifier)
                row.update(changes)
                with path.open('w', newline='') as output:
                    writer = csv.DictWriter(output, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                with patch.object(checks, 'EVIDENCE', root), self.assertRaises(ValueError):
                    checks.registry()
