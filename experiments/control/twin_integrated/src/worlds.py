"""Prospective panels with the original generators and frozen correction policies."""
from run_config import *
import bankrun as br
import kernel as k
def main():
    k.init()
    models=br.load_models()
    br.P["namespace"]=CFG["namespace"]
    br.SPLITS.update(CFG["splits"])
    weights=np.array([.6198332248075243,.20568630160728132,.17448047358519436])
    for name,(code,panels,futures) in CFG["splits"].items():
        histories=[br.history((name,g)) for g in range(panels)]
        x,t,m=(np.stack([h[c] for h in histories]) for c in [1,2,3])
        routes,_=br.routes(name,x,t,models)
        fleets=[];pars=[];days=[];meta=[]
        for g in range(panels):
            for j in range(8):
                conf=m[g,j]
                for f in range(futures):
                    rng=np.random.default_rng([CFG["namespace"],code,g,j,1,f])
                    fleet=k.simulate.bank.fleet(rng,*conf,name=="stress")
                    dow=int(rng.integers(7))
                    ass=np.random.default_rng([CFG["namespace"],code,g,j,9,f])
                    seed=int(ass.integers(3)); mix=int(ass.choice(3,p=weights))
                    theta=routes[g,j,seed]
                    modes=["v2","menu","matched","uniform","noquery","blind","learnH","late","timely"]
                    pars.append(np.array([theta[br.MODES.index(v)] for v in modes]))
                    fleets.append(fleet);days.append(dow)
                    meta.append([g,j,f,seed,mix,*conf])
        np.savez_compressed(DATA/(name+"_worlds.npz"),fleets=fleets,theta=pars,dow=days,meta=meta)
        print(name,len(fleets),flush=True)
if __name__=="__main__":main()
