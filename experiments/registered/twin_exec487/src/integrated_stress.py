"""Evaluate the final integration in every registered stress environment with paired fleet cases."""
import os,numpy as np
import integrated as it, grouped_fleet as g, fleet_batch as f
from cohort import NS
def main():
 base=f.policy_info;orig=f.configure_data
 def setup(s,r,e):
    orig(s,r,e);z=it.coeff(r);coef=z['par']
    if e=='lateQuery':
        timely=np.random.default_rng([NS,s,r,782]).random(coef.shape[:2])>=.5
        coef=np.where(timely[...,None],coef,z['before'])
    f.params['integrated']=np.ascontiguousarray(coef,'d')
 def policy(a):
    if a=='FULLintegrated':
        t=list(base('FULL'));t[4]=31;t[6]='integrated';return tuple(t)
    return base(a)
 g.initialize=it.init;f.configure_data=setup;f.policy_info=policy
 for r,envs in [(1,['live4','live14','wake4']),(0,['phaseMissing','priceCapacity','lateQuery','earlyDemand','noise','missing','phase','capacity','price','smooth','wake4','live14','live4'])]:
    for e in envs:
        choice=os.environ.get('INTEGRATED_STRESS_SUBSET','')
        if choice and f'{r}:{e}' not in choice.split(','):continue
        g.run(3,r,e,['FULLintegrated'],int(os.environ.get('WORKERS',3)))
if __name__=='__main__':main()
