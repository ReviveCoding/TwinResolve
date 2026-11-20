"""Post hoc check of random mixing independent of the site or current vehicles."""
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import draws

OUT = Path(__file__).resolve().parent / "data"


def calculate():
    records = []
    for split in ["confirm","stress"]:
        z = np.load(OUT / f"panels_{split}.npz")
        arms = z["arms"].tolist()
        base, urgent, v2, uniform = [z["scores"][:,arms.index(name)] for name in ["tariff_4_4","tariff_4_6","v2_4","uniform_4"]]
        base_gain = v2[:,0]-base[:,0]
        extra_gain = base[:,0]-urgent[:,0]
        p_energy = (.10-base_gain.mean())/extra_gain.mean()
        base_cost = base[:,1]-uniform[:,1]
        extra_cost = urgent[:,1]-base[:,1]
        assert np.min(extra_cost)>0
        ix = draws(len(base),260113)
        boot_base = base_cost[ix].mean(1)
        boot_extra = extra_cost[ix].mean(1)

        def cost_upper(p):
            return np.quantile(boot_base+p*boot_extra,.975)

        low,high = 0.,1.
        assert cost_upper(low)<.02<cost_upper(high)
        for _ in range(60):
            middle = (low+high)/2
            if cost_upper(middle)<=.02:
                low = middle
            else:
                high = middle
        p_service = (v2[:,2]-base[:,2]).mean()/(urgent[:,2]-base[:,2]).mean()
        records.append([split,p_energy,cost_upper(p_energy),low,
                        base_gain.mean()+low*extra_gain.mean(),p_service,low>=p_energy])
    pd.DataFrame(records,columns="split min_p_for_v2_energy cost_upper_at_min_p max_p_for_uniform_cost gain_at_max_p min_p_for_v2_service energy_cost_overlap".split()).to_csv(OUT/"mix_feasibility.csv",index=False)


if __name__=="__main__":
    calculate()
