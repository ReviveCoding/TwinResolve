// Interventions consume current connection flags, issued pilots and observed current only.
constexpr int NW=8, HIST=6, F=32, OPTIONS=4;
thread_local const double *ref4=nullptr,*refmix=nullptr;
thread_local double *trajectory=nullptr,*snap=nullptr,*moves=nullptr;
thread_local const int *decisions=nullptr;
thread_local int decision_count=0, limit=2, gap_slots=6, previous_decision=-1000, used=0, first_slot=0, sllf_mode=0;
thread_local bool capture=true;
thread_local double hp[NW][HIST]{},hi[NW][HIST]{},prev_pht[NW]{};
extern "C" void configure(const double *base,const double *mix,double *trace,double *ss,double *mm,
                         const int *act,int count,int maximum,int spacing,int mode,int enabled){
    ref4=base;refmix=mix;trajectory=trace;snap=ss;moves=mm;decisions=act;decision_count=count;
    limit=maximum;gap_slots=spacing;sllf_mode=mode;capture=enabled;used=0;
    previous_decision=-1000;std::fill(&hp[0][0],&hp[0][0]+NW*HIST,0.);
    std::fill(&hi[0][0],&hi[0][0]+NW*HIST,-1.);std::fill(prev_pht,prev_pht+NW,0.);
}
extern "C" int event_count(){return used;}
void emit_action(int t,int n,const double* rows,const double*u,const double* energy,int schedule[][3],
                 const Job* jobs,int nj){
    if(used>=limit||t-previous_decision<gap_slots||nj<2||t<first_slot+2)return;
    double d[NW]{},urgent[NW]{},feature[NW][F]{};
    int amp[NW]{},phase[NW]{},now[NW]{},phase_load[3]{},load=0;
    const int offset=(t-first_slot)*NW;
    for(int z=0;z<nj;z++){
        const Job &j=jobs[z];const int i=j.id;const double* r=rows+17*i;
        amp[i]=j.amp;phase[i]=j.phase;now[i]=schedule[i][0];
        load+=now[i];phase_load[phase[i]]+=now[i];
        double e4=ref4?ref4[offset+i]:energy[i],em=refmix?refmix[offset+i]:energy[i];
        d[i]=std::max(0.,e4-energy[i])+.6*std::max(0.,em-energy[i]);
        urgent[i]=double(j.units)/std::max(1,j.deadline*j.amp);
        double *f=feature[i];f[0]=1;f[1]=t-int(r[0]);f[2]=j.deadline;f[3]=j.units;
        f[4]=j.amp;f[5]=j.phase;f[6]=energy[i];f[7]=e4-energy[i];f[8]=em-energy[i];
        f[9]=schedule[i][0];f[10]=schedule[i][1];f[11]=schedule[i][2];f[12]=price(t);
        f[13]=r[4];f[14]=r[2];f[15]=prev_pht[i];
        for(int h=0;h<HIST;h++){f[16+2*h]=hp[i][h];f[17+2*h]=hi[i][h];}
        f[28]=u[2];f[29]=u[3];f[30]=t%288;f[31]=std::min(3.,double(t-int(r[0]))/3.);
    }
    struct Pair {int receiver,donor;double key1,key2;};std::vector<Pair> pairs;
    for(int i=0;i<n;i++)if(amp[i]>now[i])for(int j=0;j<n;j++)if(i!=j&&now[j]>0){
        if(phase[i]!=phase[j]&&phase_load[phase[i]]>=PhaseCap)continue;
        double risk=d[i]-d[j], du=urgent[i]-urgent[j];
        pairs.push_back({i,j,2*risk+du,2*du+.20*risk+.025*(feature[j][2]-feature[i][2])});
    }
    if(pairs.empty())return;
    int opt[OPTIONS][NW]{};
    auto first=std::max_element(pairs.begin(),pairs.end(),[](auto&a,auto&b){return a.key1<b.key1;});
    auto second=std::max_element(pairs.begin(),pairs.end(),[](auto&a,auto&b){return a.key2<b.key2;});
    if(pairs.size()>1&&first==second){
        double best=-1e100;
        for(auto it=pairs.begin();it!=pairs.end();++it)if(it!=first&&it->key2>best){best=it->key2;second=it;}
    }
    opt[1][first->receiver]++;opt[1][first->donor]--;
    opt[2][second->receiver]++;opt[2][second->donor]--;
    std::copy(opt[1],opt[1]+NW,opt[3]);
    bool group=false;
    for(const auto &p:pairs){
        if(p.receiver==first->receiver||p.donor==first->donor||p.receiver==first->donor||p.donor==first->receiver)continue;
        int projected[3];std::copy(phase_load,phase_load+3,projected);
        projected[phase[first->receiver]]++;projected[phase[first->donor]]--;
        projected[phase[p.receiver]]++;projected[phase[p.donor]]--;
        if(*std::max_element(projected,projected+3)>PhaseCap)continue;
        opt[3][p.receiver]++;opt[3][p.donor]--;group=true;break;
    }
    if(!group&&load<FeederCap){
        int best=-1;double v=-1e99;
        for(int i=0;i<n;i++)if(amp[i]>now[i]&&phase_load[phase[i]]<PhaseCap&&d[i]+urgent[i]>v){best=i;v=d[i]+urgent[i];}
        if(best>=0){std::fill(opt[3],opt[3]+NW,0);opt[3][best]=1;}
    }
    if(capture && used==decision_count){
        std::copy(&feature[0][0],&feature[0][0]+NW*F,snap);
        for(int q=0;q<OPTIONS;q++)for(int i=0;i<NW;i++)moves[q*NW+i]=opt[q][i];
    }
    int action=used<decision_count?decisions[used]:0;
    for(int i=0;i<n;i++)schedule[i][0]+=opt[action][i];
    previous_decision=t;used++;
}
void smooth_laxity(int t,int n,const double*rows,const double*u,const double*energy,double*result){
    double lax[NW]{},rate[NW]{},ceiling[NW]{},target=0,lo=1e9,up=-1e9;
    int ph[NW]{};
    for(int i=0;i<n;i++){
        const double*r=rows+17*i;ph[i]=int(r[10]);result[i]=0;
        if(t<int(r[0])||t>=int(r[1]))continue;
        const double left=std::max(1.,r[2]*std::exp(u[0])-(t-r[0]));
        double need=std::max(0.,r[4]*std::exp(u[1])-energy[i])/Quantum;
        rate[i]=r[5]/8.;ceiling[i]=std::min(rate[i],need);
        lax[i]=left-need/rate[i];lo=std::min(lo,lax[i]-2);up=std::max(up,lax[i]+2);target+=ceiling[i];
    }
    if(target<=1e-10)return;
    target=std::min(double(FeederCap),target);
    if(sllf_mode==2 && price(t)==36)target=std::min(target,5.);
    for(int z=0;z<36;z++){double mid=(lo+up)/2,sum=0;
       for(int i=0;i<n;i++)sum+=std::clamp(rate[i]*(mid-lax[i]+1),0.,ceiling[i]);
       if(sum>target)up=mid;else lo=mid;}
    for(int i=0;i<n;i++)result[i]=std::clamp(rate[i]*((up+lo)/2-lax[i]+1),0.,ceiling[i]);
    if(sllf_mode==2){
        int alloc[NW]{},phase_used[3]{};int budget=int(std::floor(target+1e-7));
        for(int a=0;a<budget;a++){int best=-1;double score=-1e9;
            for(int i=0;i<n;i++)if(alloc[i]+1<=std::ceil(ceiling[i]-1e-9)&&phase_used[ph[i]]<PhaseCap&&result[i]-alloc[i]>score){
                best=i;score=result[i]-alloc[i];}
            if(best<0||score<=0)break;alloc[best]++;phase_used[ph[best]]++;
        }for(int i=0;i<n;i++)result[i]=alloc[i];
    }
}
