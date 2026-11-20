"""Compare full spending and isolate the meter rule with identical tariff limits."""
import json
from pathlib import Path
import native,study
root=Path(__file__).resolve().parent
def arm(name):
    a,c,m,p=name.split('_');return a,int(c),int(m),int(p)
if __name__=='__main__':
    locks=[json.loads((root/f/'locked.json').read_text())[key] for f in ['.','meter'] for key in ['policy','energy_at_budget']]
    variants=list(dict.fromkeys([arm(x) for x in locks]+[('expand',8,8,8)]))
    for target,binary in [('simple_diagnostics',root),('meter_diagnostics',root/'meter')]:
        folder=root/target;folder.mkdir(exist_ok=True)
        native.HERE=binary;study.HERE=folder
        for s in ['confirmation','stress']:
            p=folder/f'{s}_worlds.npz'
            if not p.exists():p.symlink_to(Path('..')/p.name)
            study.measure(s,False,variants)
