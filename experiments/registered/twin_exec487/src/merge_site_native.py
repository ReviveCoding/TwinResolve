from pathlib import Path
import os,pandas as pd
from result_tables import site_summary
R=Path(__file__).resolve().parents[1];O=R/'results'
def main():
 new=pd.read_csv(O/'site_native_qc.csv.gz');idx=['id','date','target']
 assert new.id.nunique()==6 and not new.duplicated(idx).any()
 old=pd.read_csv(O/'site_days.csv.gz');previous=old[old.id.isin(new.id)]
 assert set(map(tuple,previous[idx+['n']].to_numpy()))==set(map(tuple,new[idx+['n']].to_numpy()))
 port=O/'site_asaqc_port.csv.gz'
 if not port.exists():previous.to_csv(port,index=False)
 combined=pd.concat([old[~old.id.isin(new.id)],new],ignore_index=True);assert len(combined)==len(old)
 dest=O/'site_days_merged.csv.gz';combined.to_csv(dest,index=False);os.replace(dest,O/'site_days.csv.gz');site_summary()
if __name__=='__main__':main()
