"""Landmarked chronological driver prediction. Expose reported values only after the assigned receipt time."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import kernel as k
from people_data import nrel

def run():
    a=nrel()
    arrival=a.start_date_time
    hour=arrival.dt.hour.to_numpy()+arrival.dt.minute.to_numpy()/60
    clock=np.column_stack([np.sin(hour*np.pi/12),np.cos(hour*np.pi/12),arrival.dt.dayofweek>=5])
    history=np.column_stack([clock,a.past.eq("often"),a.past.eq("unknown")])
    train=a.cut.eq("train").to_numpy();cal=a.cut.eq("cal").to_numpy();test=a.cut.eq("test").to_numpy()
    labels=(a.dwell<=240).to_numpy();dwell=a.dwell.to_numpy();reported=a.reported.to_numpy();demand=a.kwh_requested.to_numpy()
    output={};tab=[];pairs=[]
    for delay in [0,15]:
        elapsed=(a.request_entry_time+pd.Timedelta(minutes=delay)-a.start_date_time).dt.total_seconds().to_numpy()/60
        for landmark in [0,15]:
            eligible=dwell>landmark
            tr=train&eligible;de=cal&eligible;te=test&eligible;seen=elapsed<=landmark
            feat=np.column_stack([history,seen,np.where(seen,np.log1p(reported),0.),np.where(seen,np.log1p(demand),0.)])
            design={"clock_logistic":clock,"history_logistic":history,"reported_logistic":feat,"boosted":feat}
            allprob={}
            for name,xx in design.items():
                model=(HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=9,min_samples_leaf=35,random_state=17,early_stopping=False)
                    if name=="boosted" else make_pipeline(StandardScaler(),LogisticRegression(max_iter=250)))
                model.fit(xx[tr],labels[tr]);pred=model.predict_proba(xx)[:,1];allprob[name]=pred
                p=pred[te];y=labels[te]
                tab.append([delay,landmark,name,te.sum(),seen[te].mean(),y.mean(),((p-y)**2).mean(),
                            -np.mean(y*np.log(np.clip(p,1e-8,1))+(1-y)*np.log(np.clip(1-p,1e-8,1)))])
            w=a.group[te].to_numpy();y=labels[te];base=allprob["clock_logistic"][te]
            for model in ["reported_logistic","boosted"]:
                delta=(base-y)**2-(allprob[model][te]-y)**2
                groups=pd.DataFrame({"week":w,"v":delta}).groupby("week").v.agg(["sum","size"])
                ix=np.random.default_rng(9514).integers(len(groups),size=(5000,len(groups)))
                boot=groups["sum"].to_numpy()[ix].sum(1)/groups["size"].to_numpy()[ix].sum(1)
                pairs.append([delay,landmark,model,len(groups),delta.mean(),*np.quantile(boot,[.025,.975])])
            reg=HistGradientBoostingRegressor(loss="absolute_error",max_iter=70,max_leaf_nodes=9,min_samples_leaf=35,random_state=17,early_stopping=False)
            reg.fit(feat[tr],dwell[tr]);pred=reg.predict(feat)
            ref=np.where(seen,reported,np.median(dwell[tr]));wt=min([0.,.25,.5,.75,1.],key=lambda s:np.abs((1-s)*ref[de]+s*pred[de]-dwell[de]).mean())
            blend=(1-wt)*ref+wt*pred
            # A received request supplies its own energy. With a missing request, only train-time medians are available.
            clock_energy=np.median(demand[tr]);ehat=np.where(seen,demand,clock_energy)
            output[f"{delay}_{landmark}"]=np.stack([np.maximum(blend,landmark+5),ehat,seen.astype(float),ref,np.full(len(a),wt)],axis=1)
    np.savez_compressed(k.ROOT/"build"/"human_predictions.npz",**output)
    pd.DataFrame(tab,columns="delay landmark model n available fraction_early brier logloss".split()).to_csv(k.DATA/"human_scores.csv",index=False)
    pd.DataFrame(pairs,columns="delay landmark model weeks gain_vs_clock lo hi".split()).to_csv(k.DATA/"human_paired.csv",index=False)

if __name__=="__main__":run()
