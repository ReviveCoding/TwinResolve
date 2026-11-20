"""Repeat a historical shadow replay with crossed horizon and demand allocation."""
import numpy as np
import pandas as pd
import experiment as ex
from people_data import hashnum, nrel

ARMS = {
    "neutral_4": (4,4,False), "neutral_6": (6,6,False),
    "tariff_4_4": (4,4,True), "tariff_4_6": (4,6,True),
    "tariff_6_4": (6,4,True), "tariff_6_6": (6,6,True),
}


def run():
    ex.init()
    pool = nrel()
    pool = pool[pool.energy_charged.notna() & (pool.energy_charged > 0)].copy()
    pool["date"] = pool.start_date_time.dt.date.astype(str)
    records = []
    for day, group in pool[pool.cut=="test"].groupby("date"):
        group = group.sort_values(["start_date_time", "station"])
        if len(group)>8:
            rng = np.random.default_rng(hashnum("NREL-day|"+day))
            group = group.iloc[np.sort(rng.choice(len(group),8,replace=False))]
        if len(group)<2:
            continue
        prev = pool[pool.end_date_time<group.start_date_time.min()].sort_values("end_date_time").tail(56)
        recent = np.random.default_rng(hashnum("NREL-support|"+day)).permutation(len(prev))[:6]
        prev = prev.iloc[recent]
        ratio_time = np.log(prev.dwell/prev.reported)
        ratio_energy = np.log(np.maximum(.1,prev.energy_charged)/prev.kwh_requested).clip(-1.2,.8)
        ht = .517*(.55*np.median(ratio_time)+.45*np.quantile(ratio_time,.2))
        hd = .517*(.55*np.median(ratio_energy)+.45*np.quantile(ratio_energy,.8))
        theta = [ht,hd,0,0,0]
        forecast = group.reported.to_numpy()/5
        requested = group.kwh_requested.to_numpy()
        midnight = pd.Timestamp(day)
        arrival = np.floor((group.start_date_time-midnight).dt.total_seconds()/300).astype(int).to_numpy()
        departure = np.maximum(arrival+1,np.ceil((group.end_date_time-midnight).dt.total_seconds()/300).astype(int).to_numpy())
        phase = np.array([hashnum("phase|"+str(x))%3 for x in group.station])
        for target, need in [("reported",requested),("historically_delivered",group.energy_charged.to_numpy())]:
            for lag in [0,2]:
                size = len(group)
                xs = np.column_stack([arrival,departure,forecast,need,requested,np.full(size,32),
                                      np.full(size,28),np.full(size,.80),np.full(size,lag),np.full(size,.4),phase])
                for arm,(h,q,tariff) in ARMS.items():
                    ex.simulate.lib = ex.LIBS[h,q]
                    out = ex.simulate.score(xs, np.array([ex.params(theta,tariff)]), midnight.weekday())[0]
                    assert out[4] == 0
                    records.append([day,group.group.iloc[0],size,target,lag*5,arm,*out[:6]])
    table = pd.DataFrame(records,columns=["day","week","n","target","lag_minutes","arm",*ex.METRICS[:6]])
    # An exact date-by-date control check detects changes in admission, calendar or input timing.
    old = pd.read_csv(ex.BASE/"results/field_replay_days.csv")
    old["lag_minutes"] = old.lag*5
    old["arm"] = old.method.map({"uniform_H":"neutral_4", "locked_tariff_stage5":"tariff_4_4"})
    keys = ["day","week","n","target","lag_minutes","arm"]
    match = table[table.arm.isin(["neutral_4","tariff_4_4"])].merge(old.dropna(subset=["arm"]),on=keys,validate="1:1")
    assert len(match)==191*2*2*2
    for col in ["unmet","cost","met","peak","solves"]:
        np.testing.assert_allclose(match[col+"_x"],match[col+"_y"],rtol=0,atol=1e-9)
    assert table.groupby("day").n.first().sum()==1310
    table.to_csv(ex.OUT/"replay_days.csv",index=False)
    print("field replay",len(table),"day × target × lag × arm rows; 1,528 earlier control rows reproduced",flush=True)


if __name__=="__main__":
    run()
