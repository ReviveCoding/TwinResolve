import numpy as np,torch,json,ctypes as ct
from pathlib import Path
import graph_fit as gt,graph_policy as gp,native as nt
def run():
 q=ct.CDLL(str(nt.R/'src/gnn.so'));q.set_network.argtypes=[nt.fp];q.forward_net.argtypes=[nt.fp,ct.c_int,nt.fp];result=[]
 for r in (0,1):
    pars=np.asarray(np.load(nt.D/f'gnn_{r}.npy'),'d');q.set_network(pars);x=np.load(nt.D/f'graph_2_{r}.npz')['nodes'][:96].astype('f4')
    for k,kind in enumerate(gt.MODES):
        m=gt.Net(kind);w=torch.tensor(pars[k],dtype=torch.float32);i=0
        t=[m.l.weight_ih_l0,m.l.weight_hh_l0,m.l.bias_ih_l0,m.c.weight,m.c.bias,m.node.weight,m.node.bias,m.top.weight,m.top.bias,m.out.weight,m.out.bias]
        with torch.no_grad():
            m.l.bias_hh_l0.zero_()
            for v in t:v.copy_(w[i:i+v.numel()].reshape_as(v));i+=v.numel()
            y=m(torch.tensor(x)).numpy()
        assert i==428;out=np.empty((len(x),2))
        for j,v in enumerate(x):q.forward_net(v.astype('d'),k,out[j])
        e=np.max(abs(out-y));assert e<1e-5,(r,kind,e);result.append([r,kind,float(e)])
 (nt.O/'graph_native_checks.json').write_text(json.dumps(result))
if __name__=='__main__':run()
