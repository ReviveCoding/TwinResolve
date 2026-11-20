#include "trees.inc"
#include <cstdlib>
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
extern "C" void replay_sensitivity(const double* rows,int n,const double* pars,int arms,double* output,int start_at,int rule,int allowed_checks,double threshold,int* logs,int plant){
    int first=10000,last=0;for(int i=0;i<n;i++){first=min(first,int(rows[i*11]));last=max(last,int(rows[i*11+1]));}
    for(int a=0;a<arms;a++){
        const double*u=pars+5*a; double energy[MaxEV]{},memory[MaxEV][4]{},cost=0,peak=0;
        
        int schedules[MaxEV][3]{},anchor=-10,viol=0,solves=0;
        int checks=0,acts=0,blocks=0,executed=0,peak_debt=0,reclaimed=0; int debt[MaxEV]{},shifts[MaxEV][3]{};
        double pil[MaxEV][512]{},meter[MaxEV][512]{},exposure[MaxEV]{};
        int metadata[2]{};double features[67*4]{};

        for(int t=first;t<last;t++){
            bool event=false;for(int i=0;i<n;i++)event|=(t==int(rows[11*i])||t==int(rows[11*i+1]));
            if(t-anchor>=3||event){
                anchor=t;Job js[MaxEV];int nj=0;
                for(int i=0;i<n;i++){
                    const double*r=rows+11*i;
                    if(t<int(r[0])||t>=int(r[1]))continue;
                    double rem=max(0.,r[4]*exp(u[1])-energy[i]);if(rem<.025)continue;
                    int left=max(3,int(round(r[2]*exp(u[0])))-(t-int(r[0])));
                    // Reserve time to energize an EV after a pilot change, priced by measured lag.
                    // The input is a case-local estimate, never the simulator's true lag.
                    double lag=u[3];
                    double age=t-int(r[0]);
                    double stale=age<3 || memory[i][0]<8 ? 1.0 : .45;
                    left=max(3,left-int(round(lag*stale)));
                    int deadline=min(H,left);
                    double eff=clamp(.90*exp(u[2]),.28,1.0);
                    double duty=rem*min(1.0,double(H)/left);
                    eff=clamp(eff/(1.+.075*lag*stale),.24,1.);
                    int units=min(4*deadline,int(ceil(duty/(eff*Quantum)-1e-8)));
                    if(units>0)js[nj++]={i,deadline,units,min(4,max(1,int(round(r[5]/8.)))),int(r[10])};
                }
                for(int i=0;i<n;i++)fill(schedules[i],schedules[i]+3,0);
                if(nj){Outcome choice=plan(js,nj,t);solves++;for(int i=0;i<n;i++)copy(choice.steps[i],choice.steps[i]+3,schedules[i]);}
                for(int i=0;i<n;i++)fill(shifts[i],shifts[i]+3,0);
                if(checks<allowed_checks && t>=start_at && nj>=2){
                    struct Transfer{int from,to,mask; double priority;};
                    vector<Transfer> choices;
                    for(int ji=0;ji<nj;ji++) for(int ri=0;ri<nj;ri++){
                        const Job &don=js[ji], &rec=js[ri];
                        if(ji==ri || don.phase!=rec.phase || don.amp<1 || rec.amp<1) continue;
                        int mask=0,oldrec=0;
                        for(int k=0;k<3;k++)oldrec+=schedules[rec.id][k];
                        int room=max(0,rec.units-oldrec);
                        for(int k=0;k<3 && room;k++)if(k<rec.deadline && schedules[don.id][k]>0 && schedules[rec.id][k]<rec.amp){
                            mask|=1<<k;room--;
                        }
                        if(!mask)continue;
                        double pressure=double(rec.units)/(rec.amp*rec.deadline)-double(don.units)/(don.amp*don.deadline);
                        choices.push_back({ji,ri,mask,pressure});
                    }
                    stable_sort(choices.begin(),choices.end(),[](const auto &l,const auto &r){
                        return l.priority>r.priority;
                    });
                    if(!choices.empty()){
                        checks++;metadata[0]=min(4,(int)choices.size());metadata[1]=t;
                        for(int c=0;c<metadata[0];c++){
                            const auto &prop=choices[c];
                            auto put_features=[&](double* out){
                                int pos=0;
                                out[pos++]=t%288;out[pos++]=price(t);out[pos++]=nj;out[pos++]=prop.priority;out[pos++]=prop.mask;
                                for(int k=0;k<3;k++){
                                    int total=0,phase=0;
                                    for(int h=0;h<nj;h++){int b=schedules[js[h].id][k];total+=b;if(js[h].phase==js[prop.from].phase)phase+=b;}
                                    out[pos++]=total;out[pos++]=phase;
                                }
                                int zpos[2]={0,0}; int role=0;
                                for(int aidx:{prop.from,prop.to}){
                                    const Job& j=js[aidx];int i=j.id;const double* r=rows+11*i;
                                    int age=t-int(r[0]);
                                    out[pos++]=age;out[pos++]=r[2];out[pos++]=r[4];out[pos++]=r[5];out[pos++]=j.deadline;
                                    out[pos++]=j.units;out[pos++]=j.amp;out[pos++]=energy[i];out[pos++]=exposure[i];
                                    for(int k=0;k<3;k++)out[pos++]=schedules[i][k];
                                    for(int axis=0;axis<2;axis++){
                                        int f=35+16*axis+8*role;
                                        for(int span:{4,12}){
                                            double dem=0,actual=0,occupied=0,total=0,active=0;
                                            for(int u=t-1;u>=int(r[0]) && occupied<span-1e-8;u--){
                                                double p=pil[i][u],e=meter[i][u];
                                                double progress=axis==0?1.:p;
                                                if(progress<=0) continue;
                                                double frac=min(1.,(span-occupied)/progress);
                                                dem+=frac*p;actual+=frac*e;total+=frac;active+=frac*(p>0);occupied+=frac*progress;
                                            }
                                            out[f++]=(actual+1)/(dem+1);
                                            out[f++]=actual/max(1.,active);out[f++]=dem/max(1.,total);out[f++]=occupied/span;
                                        }
                                    }
                                    role++;
                                }
                            };
                            put_features(features+67*c);
                        }
                        
                        int selected=-1;double best=threshold;
                        for(int c=0;c<metadata[0];c++){
                            const auto &tr=choices[c];const double *ft=features+67*c;
                            double v=-1e10;
                            if(rule==1) v=direct_pred(ft);
                            if(rule==2 || rule==3 || rule==4) v=max(0.,gain_pred(ft))-max(0.,harm_pred(ft));
                            if(rule==7) v=max(0.,wallgain_pred(ft))-max(0.,wallharm_pred(ft));
                            if(rule==5){
                                const Job &don=js[tr.from],&rec=js[tr.to];
                                double td=double(don.units)/don.amp, trt=double(rec.units)/rec.amp;
                                double ld=don.deadline-td, lr=rec.deadline-trt;
                                if(lr<=ld && trt>=td && (lr<ld || trt>td)) v=1+ld-lr+trt-td;
                            }
                            if((rule==3||rule==4) && debt[js[tr.from].id]+__builtin_popcount((unsigned)tr.mask)>3){
                                if(v>threshold)blocks++;continue;
                            }
                            if(v>best){best=v;selected=c;}
                        }
                        if(selected>=0 && selected<metadata[0]){
                            acts++;

                            const auto &tr=choices[selected];
                            for(int k=0;k<3;k++) if(tr.mask&(1<<k)){
                                --schedules[js[tr.from].id][k];++schedules[js[tr.to].id][k];
                                shifts[js[tr.from].id][k]=1;shifts[js[tr.to].id][k]=-1;
                            }
                        }
                    }
                }

            }
            double total=0;int pilSum=0,ph[3]{};
            for(int i=0;i<n;i++){
                const double*r=rows+11*i;if(t<int(r[0])||t>=int(r[1]))continue;
                double commanded=8*schedules[i][t-anchor];int phase=int(r[10]);ph[phase]+=int(commanded);pilSum+=int(commanded);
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
                int lag=int(r[8]);
                if(plant>0 && lag>0){
                    bool in_service=commanded>0.;
                    for(int k=1;k<=lag;k++) in_service = in_service && memory[i][k]>0.;
                    if(in_service || plant==3){
                        double cap=r[6]*curve,previous=min(cap,memory[i][1]),ideal=min(cap,commanded);
                        double seconds=plant==2?14.:4.;
                        actual=ideal-(seconds/300.)*max(0.,ideal-previous);
                    }
                }

                double e=min(max(0.,r[3]-energy[i]),actual*208./12000.);
                
                if(t<0||t>=512) std::abort();
                int inc=shifts[i][t-anchor];
                if(inc>0){debt[i]++;executed++;}else if(inc<0 && rule!=4 && debt[i]>0){debt[i]--;reclaimed++;}
                peak_debt=max(peak_debt,debt[i]);
                if((rule==3||rule==4) && debt[i]>3)std::abort();
                pil[i][t]=commanded/8.;meter[i][t]=e/Quantum;exposure[i]+=commanded/8.;
                energy[i]+=e;cost+=e*price(t)*.01;total+=12*e;
            }
            if(pilSum>FeederCap*8||*max_element(ph,ph+3)>PhaseCap*8)viol++;
            peak=max(peak,total);
        }
        double gap=0,met=0;for(int i=0;i<n;i++){double x=max(0.,rows[11*i+3]-energy[i]);gap+=x;met+=(x<=.5);}
        logs[0]=checks;logs[1]=acts;logs[2]=blocks;logs[3]=executed;logs[4]=peak_debt;logs[5]=reclaimed;double*o=output+(6+n)*a;for(int j=0;j<n;j++)o[6+j]=max(0.,rows[11*j+3]-energy[j]);o[0]=gap/n;o[1]=cost/n;o[2]=met/n;o[3]=peak;o[4]=viol;o[5]=solves;
    }
}
