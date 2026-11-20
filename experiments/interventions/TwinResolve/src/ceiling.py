"""Upward-rounded per-EV, phase and feeder flow bound, with physically relaxed lossless responses."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow
def bound_kwh(rows):
    n=len(rows);start=rows[:,0].astype(int).min();end=rows[:,1].astype(int).max();T=end-start
    x,y=np.nonzero((np.arange(start,end)[None,:]>=rows[:,0,None])&(np.arange(start,end)[None,:]<rows[:,1,None]))
    car=1;phase=car+n;slot=phase+3*T;sink=slot+T
    t=np.arange(T);v=np.arange(n);ph=np.arange(3*T)
    src=np.r_[np.zeros(n,int),car+x,phase+ph,slot+t]
    dst=np.r_[car+v,phase+3*y+rows[x,10].astype(int),slot+ph//3,np.full(T,sink)]
    scale=10000
    u=np.ceil(np.r_[rows[:,3],np.minimum(rows[x,5],rows[x,6])*208/12000,np.full(3*T,32*208/12000),np.full(T,64*208/12000)]*scale).astype(np.int64)
    graph=coo_matrix((u,(src,dst)),shape=(sink+1,sink+1)).tocsr()
    return maximum_flow(graph,0,sink).flow_value/scale
