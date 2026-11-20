import graph_policy as gp,numpy as np,os
from pathlib import Path
import grouped_fleet as g,fleet_batch as f
def main():
 base=f.policy_info
 def info(a):
    if a=='FULLneural':
        p=list(base('FULL'));p[4]=31;return tuple(p)
    return base(a)
 f.policy_info=info;g.initialize=gp.init
 for r,es in ((1,['live4','live14','wake4']),(0,['live4','live14','wake4','smooth','price','capacity','phase','missing','noise','earlyDemand','lateQuery','priceCapacity','phaseMissing'])):
    for e in es:g.run(3,r,e,['FULLneural'],int(os.environ.get('WORKERS',3)))
if __name__=='__main__':main()
