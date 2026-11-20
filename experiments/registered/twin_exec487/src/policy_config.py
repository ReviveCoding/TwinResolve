"""Registered fleet policy settings shared by batch and CI replays."""

def policy_info(a):
 h=48;cad=3;mode=neural=rule=budget=0;par='mix';th=.075;mu=1.
 if a.startswith('cost_'):
    _,arm,v=a.split('_');pp=list(policy_info(arm));pp[8]=float(v);return tuple(pp)
 if a=='H0735':par='fixed'
 elif a.startswith('select38_'):par='old'+a[-1]
 elif a=='mix50':pass
 elif a in ('frozen1','frozen4'):rule=2;budget=int(a[-1])
 elif a in ('RR','EDF','LLF','sLLFgrid','QCfast'):mode=['RR','EDF','LLF','sLLFgrid','QCfast'].index(a)+1;cad=1;h=72;par='uncorr'
 elif a in ('P0M','P1M','P0T','P1T','FULL') or a.startswith(('A_','G_','Q_')):
    mode=6;h=72;cad=1;neural=int(a in ('P1M','P1T','FULL') or a.startswith('Q_') or a in ('G_lstmExact',));rule=12 if a.endswith('T') or a.startswith(('Q_','G_')) else 0;budget=4 if rule else 0;th=0.
    if a=='FULL':mode=7;rule=18;budget=4;par='query_joint_4'
    if a.startswith('Q_'):par='query_'+a[2:]
    if a.startswith('G_'):
        g=a[2:];rule={'set':12,'graph':18,'shuffle':19,'noPhase':20,'noFeeder':21,'tcnSet':11,'finiteDiff':17,'statExact':22,'lstmExact':23,'resetDebt':24,'independentRepair':25}[g];budget=4
    if a.startswith('A_'):
        z=a[2:];rp={'none':0,'directRate':11,'directHarm':11,'benefitOnly':14,'independentWorld':15,'pairedPenalty':16,'scalarFiniteDiff':17}
        if z in rp:rule=rp[z];budget=4 if rule else 0
        else:
            axis,sc,n=z.split('_');rule={('wall','direct'):10,('pht','direct'):11,('wall','pairedABC'):13,('pht','pairedABC'):12}[axis,sc];budget=int(n)
 elif a.startswith('prior_'):par='joint' if a.endswith('joint') else 'uniform';h=48
 return (mode,neural,h,cad,rule,budget,par,th,mu)
