import json
import pandas as pd
import field_dynamics as fd
import site_replay as sr
import kernel as k

def run():
    fd.init();a=sr.acn_sessions();a=a[~a.period_tag.str.startswith("2021")].copy()
    a.loc[a.period_tag.str.startswith("2020"),"cut"]="cal"
    base=json.loads((k.DATA/"policy_lock.json").read_text())
    schedules=["n4","n6","h4q4","h6q6","h4q5","h4q6","h4_price","h4_finish","h4_uptake","h6_price"]
    for name in base["families"].values():
        if "|" in name:schedules.append(name.split("|")[1])
    # Use only the same schedule candidates as in the prior field prediction set.
    allowed={"n4","n6","h4q4","h6q6","h4q5","h4q6","h4_price","h4_finish","h4_uptake","h6_price"}
    rules=list(dict.fromkeys(s for s in schedules if s in allowed))
    tab=[]
    for site,g in a.groupby("site"):
        tab.extend(sr.study(site,g,None,sr.lag_table(),rules))
    pd.DataFrame(tab,columns="site split day week n target lag information rule unmet cost service peak violations first_changed_n4".split()).to_csv(k.DATA/"acn_cal_days.csv.gz",index=False)

if __name__=="__main__":run()
