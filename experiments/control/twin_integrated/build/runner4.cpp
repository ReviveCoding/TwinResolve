// Integer rolling-horizon charging dispatch and independent response dynamics.
// Identical-price/deadline intervals are aggregated; the first three slots are explicit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
using namespace std;
namespace {
constexpr int MaxEV=18, H=48, Phases=3, PhaseCap=4, FeederCap=8, MaxNodes=260, MaxEdges=8192;
constexpr double Quantum=208.0*8/12000.;
int price(int t){int h=(t%288)/12;return h>=16&&h<21?36:(h>=10&&h<15?9:18);}
struct Graph {
    int head[MaxNodes],level[MaxNodes],it[MaxNodes],q[MaxNodes],to[MaxEdges],next[MaxEdges],cap[MaxEdges],ne=0,n;
    Graph(int n_):n(n_){fill(head,head+n,-1);}
    int add(int s,int t,int c){
        int e=ne;to[ne]=t;cap[ne]=c;next[ne]=head[s];head[s]=ne++;
        to[ne]=s;cap[ne]=0;next[ne]=head[t];head[t]=ne++;return e;
    }
    bool breadth(int s,int t){
        fill(level,level+n,-1);int a=0,b=0;q[b++]=s;level[s]=0;
        while(a<b){int u=q[a++];for(int e=head[u];e>=0;e=next[e])if(cap[e]>0&&level[to[e]]<0){level[to[e]]=level[u]+1;q[b++]=to[e];}}
        return level[t]>=0;
    }
    int send(int u,int t,int a){
        if(u==t)return a;
        for(int &e=it[u];e>=0;e=next[e])if(cap[e]>0&&level[to[e]]==level[u]+1){
            int f=send(to[e],t,min(a,cap[e]));if(f){cap[e]-=f;cap[e^1]+=f;return f;}
        }return 0;
    }
    int push(int s,int t){int total=0;
        while(breadth(s,t)){copy(head,head+n,it);int f;while((f=send(s,t,100000)))total+=f;}
        return total;
    }
};
struct Job {int id,deadline,units,amp,phase;};
struct Outcome {int amount=0,cost=0; int steps[MaxEV][3]{};};
struct Group {int start,length,cost;};
Outcome flow(const Job*j,int n,const Group*g,int ng,int peak) {
    Outcome out;
    const int car=1, ph=car+n, gp=ph+ng*Phases, sink=gp+ng;
    Graph f(sink+1);int first[MaxEV][3];int finals[H];
    for(int i=0;i<n;i++) {
        fill(first[i],first[i]+3,-1);f.add(0,car+i,j[i].units);
        for(int k=ng-1;k>=0;k--)if(g[k].start<j[i].deadline){
            int e=f.add(car+i,ph+k*Phases+j[i].phase,g[k].length*j[i].amp);
            if(g[k].start<3)first[i][g[k].start]=e;
        }
    }
    for(int k=0;k<ng;k++){
        for(int p=0;p<Phases;p++)f.add(ph+k*Phases+p,gp+k,PhaseCap*g[k].length);
        finals[k]=f.add(gp+k,sink,0);
    }
    for(int c:{9,18,36}){
        bool used=false;for(int k=0;k<ng;k++)if(g[k].cost==c){f.cap[finals[k]]=peak*g[k].length;used=true;}
        if(used)out.amount+=f.push(0,sink);
    }
    for(int k=0;k<ng;k++)out.cost+=f.cap[finals[k]^1]*g[k].cost;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++)if(first[i][k]>=0)out.steps[j[i].id][k]=f.cap[first[i][k]^1];
    return out;
}
Outcome plan(const Job*j,int n,int t){
    bool cut[H+1]{};for(int v:{0,1,2,3,H})cut[v]=true;
    int maxd=0;for(int i=0;i<n;i++){cut[j[i].deadline]=true;maxd=max(maxd,j[i].deadline);}
    Group g[H];int ng=0;
    for(int a=0;a<maxd;){int b=a+1;while(b<maxd&&!cut[b]&&price(t+b)==price(t+a))b++;g[ng++]={a,b-a,price(t+a)};a=b;}
    Outcome best=flow(j,n,g,ng,FeederCap);
    int lo=max(1,(best.amount+maxd-1)/maxd),hi=FeederCap;
    while(lo<hi){int mid=(lo+hi)/2;Outcome y=flow(j,n,g,ng,mid);
        if(y.amount==best.amount&&y.cost==best.cost){hi=mid;best=y;}else lo=mid+1;
    }return best;
}
}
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

extern "C" void check_plan(const int* vals,int n,int t,int* dest){
    Job jobs[MaxEV];for(int i=0;i<n;i++)jobs[i]={i,vals[4*i],vals[4*i+1],vals[4*i+2],vals[4*i+3]};
    Outcome p=plan(jobs,n,t);dest[0]=p.amount;dest[1]=p.cost;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++)dest[2+3*i+k]=p.steps[i][k];
}
// Observation columns: arrival, true departure, forecast dwell, reference demand,
// forecast demand, nominal EVSE cap, true vehicle cap, taper, lag, initial SoC, phase.
extern "C" void replay_study(const double* rows,int n,const double* pars,int arms,const double* coef,double* output){
    int first=10000,last=0;for(int i=0;i<n;i++){first=min(first,int(rows[i*17]));last=max(last,int(rows[i*17+1]));}
    first_slot=first;
    for(int a=0;a<arms;a++){
        const double*u=pars+19*a;int behavior=(int)u[10],physical=(int)u[6],pulse=(int)u[7];double probeSum=0,pulseCmd=0;int probeN=0;double amps[MaxEV][3]{}; double energy[MaxEV]{},memory[MaxEV][4]{},cost=0,peak=0;
        double first_cmd[MaxEV]{}; int schedules[MaxEV][3]{},anchor=-10,viol=0,solves=0;
        for(int t=first;t<last;t++){
            bool event=false;for(int i=0;i<n;i++)event|=(t==int(rows[17*i])||t==int(rows[17*i+1]));
            if(trajectory)for(int v=0;v<n;v++)trajectory[(t-first)*NW+v]=energy[v];
            if(t-anchor>=3||event){
                anchor=t;Job js[MaxEV];int nj=0;
                for(int i=0;i<n;i++){
                    const double*r=rows+17*i;
                    if(t<int(r[0])||t>=int(r[1]))continue;
                    double dwell=r[2],demand=r[4];
                    if(behavior){dwell=.75*dwell+.25*clamp(r[11+2*(behavior-1)],3.,180.);
                                 demand=.75*demand+.25*clamp(r[12+2*(behavior-1)],2.,72.);}
                    double intensity=r[4]/max(.01,r[2]*r[5]*208./12000.);
                    bool enable=u[5]<0.5 || intensity>=.55;
                    double rem=max(0.,demand*exp(enable?u[1]:u[9])-energy[i]);if(rem<.025)continue;
                    int left=max(3,int(round(dwell*exp(enable?u[0]:u[8])))-(t-int(r[0])));
                    // Reserve time to energize an EV after a pilot change, priced by measured lag.
                    // The input is a case-local estimate, never the simulator's true lag.
                    const int price_now=price(t);
                    const double ratio=u[price_now==9?11:(price_now==18?12:13)];
                    if(enable && ratio!=1.)left=max(3,int(round(dwell*exp(u[0])*ratio))-(t-int(r[0])));
                    double lag=u[3];
                    double age=t-int(r[0]);
                    double stale=age<3 || memory[i][0]<8 ? 1.0 : .45;
                    left=max(3,left-int(round(lag*stale)));
                    int deadline=min(H,left);
                    double eff=clamp(.90*exp(u[2]),.28,1.0);
                    if(physical && age>=3 && memory[i][0]>=8 && memory[i][0]==memory[i][1]){
                        double last=amps[i][0],prev=amps[i][1],prev2=amps[i][2];
                        double prior=clamp(2*last-prev,0.,max(2.,1.1*max(last,max(prev,prev2))));
                        double f[]={1.,prev2/32,prev/32,last/32,age*5/300.,energy[i]/.208/50,prior/32};
                        double pred=physical==2?prior/32:0.;
                        for(int z=0;z<7;z++)pred+=f[z]*coef[(physical-1)*7+z];
                        eff=.7*eff+.3*clamp(32*pred/memory[i][0],.24,1.);
                    }
                    if(pulse==2 && i==0 && age>=6 && probeN)eff=.70*eff+.30*clamp(probeSum/probeN,.24,1.);
                    
                    double planned_hours=u[15];
                    int mode=int(u[17]);
                    if(mode!=0){
                        double demand_rate=rem/max(.10,left*r[5]*208./12000.*eff);
                        double urgency=clamp((demand_rate-.72)/.42,-1.,1.);
                        double current_price=price(t)==9?1.:(price(t)==36?-1.:0.);
                        double use=0.; int connected=0;
                        for(int k=0;k<n;k++) if(t>=int(rows[17*k])&&t<int(rows[17*k+1])){
                            use+=memory[k][0]; connected++;
                        }
                        double room=clamp((.70-use/(8.*FeederCap))/.45,-1.,1.);
                        if(connected>=6) room=max(-1.,room-.30);
                        double uptake=0.;
                        if(age>=3 && memory[i][0]>=8 && memory[i][0]==memory[i][1])
                            uptake=clamp((amps[i][0]/memory[i][0]-.70)/.30,-1.,1.);
                        double s=0.;
                        if(mode==1)s=urgency;
                        if(mode==2)s=current_price;
                        if(mode==3)s=room;
                        if(mode==4)s=.45*urgency+.35*current_price+.20*room;
                        if(mode==5)s=.40*urgency+.25*current_price+.20*room+.15*uptake;
                        planned_hours=clamp(planned_hours+u[16]*s,2.,8.);
                    }
                    if(u[18]>.5 && rem<=2.0 && rem>.025){
                        deadline=min(deadline,6);
                        planned_hours=max(planned_hours,double(left)/12.);
                    }
                    double duty=rem*min(1.,12.*planned_hours/left);

                    eff=clamp(eff/(1.+.075*lag*stale),.24,1.);
                    int units=min(4*deadline,int(ceil(duty/(eff*Quantum)-1e-8)));
                    if(units>0)js[nj++]={i,deadline,units,min(4,max(1,int(round(r[5]/8.)))),int(r[10])};
                }
                for(int i=0;i<n;i++)fill(schedules[i],schedules[i]+3,0);
                if(nj){
                    if(u[14]>0.5) {
                        auto priority=[&](int id) {
                            if(u[14]<1.5)return memory[id][0]>0?1.:0.;
                            return min(amps[id][0],amps[id][1]);
                        };
                        stable_sort(js,js+nj,[&](const Job& a,const Job& b){
                            return priority(a.id)<priority(b.id);
                        });
                    }
                    Outcome choice=plan(js,nj,t);solves++;for(int i=0;i<n;i++)copy(choice.steps[i],choice.steps[i]+3,schedules[i]);}
                if(!sllf_mode)emit_action(t,n,rows,u,energy,schedules,js,nj);
            }
            double total=0,pilSum=0,ph[3]{};int bump=0;double smooth[NW]{};if(sllf_mode)smooth_laxity(t,n,rows,u,energy,smooth);
            int age0=t-int(rows[0]); if(pulse && age0>=3 && age0<=5 && t<int(rows[1])){
                int load=0,line=0; for(int v=0;v<n;v++)if(t>=int(rows[17*v]) && t<int(rows[17*v+1])){
                    int cmd=schedules[v][t-anchor];load+=cmd;if(int(rows[17*v+10])==int(rows[10]))line+=cmd;}
                int current=schedules[0][t-anchor];if(load<FeederCap && line<PhaseCap && (current+1)*8<=rows[5]){
                    bump=1;pulseCmd+=Quantum;}
            }
            for(int i=0;i<n;i++){
                const double*r=rows+17*i;if(t<int(r[0])||t>=int(r[1]))continue;
                double commanded=8*(schedules[i][t-anchor]+(i==0?bump:0));if(t==int(r[0]))first_cmd[i]=commanded; if(sllf_mode)commanded=8*smooth[i];int phase=int(r[10]);ph[phase]+=commanded;pilSum+=commanded;
                for(int k=3;k>0;k--)memory[i][k]=memory[i][k-1];memory[i][0]=commanded;
                double allowed=commanded;
                
                int whole=min(3,max(0,int(r[8])));
                for(int k=1;k<=whole;k++)allowed=min(allowed,memory[i][k]);
                double fraction=clamp(r[8]-whole,0.,1.);
                if(fraction>0 && whole<3) allowed=(1.-fraction)*allowed+fraction*min(allowed,memory[i][whole+1]);
                double soc=r[9]+(1-r[9])*energy[i]/r[3];
                double curve=soc<=r[7]?1.:max(.10,pow(max(0.,(1-soc)/(1-r[7])),1.35));
                if(u[4]>.5) {
                    // An alternate smooth response and piecewise-linear taper is used only on stress days.
                    curve=soc<=r[7]?1.:max(.08,(1-soc)/(1-r[7]));
                    double rise=.45*memory[i][1]+.30*memory[i][2]+.25*memory[i][3];
                    if(r[8]>0)allowed=min(commanded,.55*allowed+.45*rise);
                }
                double actual=min(allowed,r[6]*curve);
                double e=min(max(0.,r[3]-energy[i]),actual*208./12000.);
                amps[i][2]=amps[i][1]; amps[i][1]=amps[i][0]; amps[i][0]=e*12000/208.; if(i==0 && bump){probeSum+=e*12000./208./commanded;probeN++;} for(int z=0;z<HIST-1;z++){hp[i][z]=hp[i][z+1];hi[i][z]=hi[i][z+1];}
                hp[i][HIST-1]=commanded;
                bool missing=u[4]>.5 && (t+3*i)%11<3;hi[i][HIST-1]=missing?-1.:amps[i][0];
                if(!missing)prev_pht[i]+=std::min(24.,std::abs(amps[i][0]-commanded)<.75?std::max(amps[i][0],.5*(32.+commanded)):amps[i][0])/24.;
                energy[i]+=e;cost+=e*price(t)*.01;total+=12*e;
            }
            if(pilSum>FeederCap*8+1e-6||*max_element(ph,ph+3)>PhaseCap*8+1e-6)viol++;
            peak=max(peak,total);
        }
        double gap=0,met=0;for(int i=0;i<n;i++){double x=max(0.,rows[17*i+3]-energy[i]);gap+=x;met+=(x<=.5);}
        double*o=output+(8+2*n)*a; for(int v=0;v<n;v++)o[8+n+v]=first_cmd[v];for(int v=0;v<n;v++)o[8+v]=energy[v];o[6]=pulseCmd;o[7]=probeN;o[0]=gap/n;o[1]=cost/n;o[2]=met/n;o[3]=peak;o[4]=viol;o[5]=solves;
    }
}
