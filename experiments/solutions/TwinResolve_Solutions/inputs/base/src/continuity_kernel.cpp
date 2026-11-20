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
extern "C" void check_plan(const int* vals,int n,int t,int* dest){
    Job jobs[MaxEV];for(int i=0;i<n;i++)jobs[i]={i,vals[4*i],vals[4*i+1],vals[4*i+2],vals[4*i+3]};
    Outcome p=plan(jobs,n,t);dest[0]=p.amount;dest[1]=p.cost;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++)dest[2+3*i+k]=p.steps[i][k];
}
// Observation columns: arrival, true departure, forecast dwell, reference demand,
// forecast demand, nominal EVSE cap, true vehicle cap, taper, lag, initial SoC, phase.
extern "C" void replay_study(const double* rows,int n,const double* pars,int arms,const double* coef,double* output){
    int first=10000,last=0;for(int i=0;i<n;i++){first=min(first,int(rows[i*17]));last=max(last,int(rows[i*17+1]));}
    for(int a=0;a<arms;a++){
        const double*u=pars+15*a;int behavior=(int)u[10],physical=(int)u[6],pulse=(int)u[7];double probeSum=0,pulseCmd=0;int probeN=0;double amps[MaxEV][3]{}; double energy[MaxEV]{},memory[MaxEV][4]{},cost=0,peak=0;
        int schedules[MaxEV][3]{},anchor=-10,viol=0,solves=0;
        for(int t=first;t<last;t++){
            bool event=false;for(int i=0;i<n;i++)event|=(t==int(rows[17*i])||t==int(rows[17*i+1]));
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
                    double duty=rem*min(1.0,double(H)/left);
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
            }
            double total=0;int pilSum=0,ph[3]{},bump=0;
            int age0=t-int(rows[0]); if(pulse && age0>=3 && age0<=5 && t<int(rows[1])){
                int load=0,line=0; for(int v=0;v<n;v++)if(t>=int(rows[17*v]) && t<int(rows[17*v+1])){
                    int cmd=schedules[v][t-anchor];load+=cmd;if(int(rows[17*v+10])==int(rows[10]))line+=cmd;}
                int current=schedules[0][t-anchor];if(load<FeederCap && line<PhaseCap && (current+1)*8<=rows[5]){
                    bump=1;pulseCmd+=Quantum;}
            }
            for(int i=0;i<n;i++){
                const double*r=rows+17*i;if(t<int(r[0])||t>=int(r[1]))continue;
                double commanded=8*(schedules[i][t-anchor]+(i==0?bump:0));int phase=int(r[10]);ph[phase]+=int(commanded);pilSum+=int(commanded);
                for(int k=3;k>0;k--)memory[i][k]=memory[i][k-1];memory[i][0]=commanded;
                double allowed=commanded;
                for(int k=1;k<=int(r[8]);k++)allowed=min(allowed,memory[i][k]);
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
                amps[i][2]=amps[i][1]; amps[i][1]=amps[i][0]; amps[i][0]=e*12000/208.; if(i==0 && bump){probeSum+=e*12000./208./commanded;probeN++;} energy[i]+=e;cost+=e*price(t)*.01;total+=12*e;
            }
            if(pilSum>FeederCap*8||*max_element(ph,ph+3)>PhaseCap*8)viol++;
            peak=max(peak,total);
        }
        double gap=0,met=0;for(int i=0;i<n;i++){double x=max(0.,rows[17*i+3]-energy[i]);gap+=x;met+=(x<=.5);}
        double*o=output+(8+n)*a;for(int v=0;v<n;v++)o[8+v]=energy[v];o[6]=pulseCmd;o[7]=probeN;o[0]=gap/n;o[1]=cost/n;o[2]=met/n;o[3]=peak;o[4]=viol;o[5]=solves;
    }
}
