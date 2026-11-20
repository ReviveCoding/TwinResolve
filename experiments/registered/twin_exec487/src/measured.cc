#include <chrono>
#include <vector>
static thread_local std::vector<double> tick_latency;
#include "trees.inc"
#include <cstring>
#include <cstdint>
#include <cstdlib>
// Integer rolling-horizon charging dispatch and independent response dynamics.
// Identical-price/deadline intervals are aggregated; the first three slots are explicit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include <unordered_map>
#include <string>
using namespace std;
namespace {
thread_local int mode=0, scenario=0, law=0, neural=0, scoretype=0, horizon=48,FeederCap=8, cadence=3,forcepick=-1;
thread_local double costw=1.;
thread_local unsigned long long seed0=0;
double demand_draws[32][3]{},table[2][5][5][5]{},weights[16][90]{},center_x[90]{},scale_x[90]{};
double graph_rec[4][8][20]{};
 double NN[6][428]{};double avg_margin[5][5][5]{};
 double sigmoid0(double v){return 1/(1+std::exp(-v));}
 double graph_score(const double nodes[8][20],int kind,double *out){
   double hidd[8][6]{},flat[24]{},hidden[8]{};
   const double*w=NN[std::min(5,kind)];
   int active[8]{},p[8]{},don=0,rec=0,na=0;
   for(int ev=0;ev<8;ev++){
       const double *x=nodes[ev];if(x[0]<.5)continue;active[na++]=ev;p[ev]=int(x[1]);if(x[2]>.5)don=ev;if(x[3]>.5)rec=ev;
       double hv[4]{},cv[4]{},all[8]{};
       if(kind==5){
           for(int z=0;z<4;z++){double t=w[152+z];for(int c=0;c<3;c++)for(int k=0;k<2;k++){int u=k+2;double val=c==0?x[8+2*u]:c==1?x[9+2*u]:x[16+u];t+=w[128+z*6+c*2+k]*val;}hv[z]=std::tanh(t);}
       }else for(int k=0;k<4;k++){
           double in[3]={x[8+2*k],x[9+2*k],x[16+k]},gate[16];
           for(int z=0;z<16;z++){double t=w[112+z];for(int c=0;c<3;c++)t+=w[z*3+c]*in[c];for(int c=0;c<4;c++)t+=w[48+z*4+c]*hv[c];gate[z]=t;}
           for(int z=0;z<4;z++){cv[z]=sigmoid0(gate[4+z])*cv[z]+sigmoid0(gate[z])*std::tanh(gate[8+z]);hv[z]=sigmoid0(gate[12+z])*std::tanh(cv[z]);}
       }
       for(int z=0;z<4;z++){all[z]=hv[z];all[4+z]=x[4+z];}
       for(int z=0;z<6;z++){double t=w[204+z];for(int c=0;c<8;c++)t+=w[156+z*8+c]*all[c];hidd[ev][z]=std::tanh(t);}
   }
   if(kind==2&&na>0){int v=p[active[0]];for(int i=0;i+1<na;i++)p[active[i]]=p[active[i+1]];p[active[na-1]]=v;}
   for(int z=0;z<6;z++){flat[z]=hidd[don][z];flat[6+z]=hidd[rec][z];
       for(int k=0;k<na;k++){int ev=active[k];if(kind!=0&&kind!=3&&kind!=5&&p[ev]==p[rec])flat[12+z]+=hidd[ev][z]/4.;if(kind!=4)flat[18+z]+=hidd[ev][z]/8.;}}
   for(int z=0;z<8;z++){double t=w[402+z];for(int c=0;c<24;c++)t+=w[210+24*z+c]*flat[c];hidden[z]=std::tanh(t);}
   for(int z=0;z<2;z++){double t=w[426+z]-2;for(int k=0;k<8;k++)t+=w[410+z*8+k]*hidden[k];out[z]=std::log1p(std::exp(t));}
   return out[0]-out[1];
 }
 double first_features[4][79]{}; int first_count=0; double seconds_slot=0;
constexpr int MaxEV=18, H=72, Phases=3, PhaseCap=4, MaxNodes=360, MaxEdges=8192;
constexpr double Quantum=208.0*8/12000.;
int price(int t){int h=(t%288)/12;return h>=16&&h<21?((scenario==8||scenario==14)?72:36):(h>=10&&h<15?9:18);}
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
double uniform_key(int i,int t,int ch){
    unsigned long long z=seed0+0x9e3779b97f4a7c15ULL*(1+i)+0xbf58476d1ce4e5b9ULL*(1+t)+0x94d049bb133111ebULL*(1+ch);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL;
    return ((z^(z>>31))>>11)*0x1.0p-53;
}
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
    for(int c:{9,18,36,72}){
        bool used=false;for(int k=0;k<ng;k++)if(g[k].cost==c){f.cap[finals[k]]=peak*g[k].length;used=true;}
        if(used)out.amount+=f.push(0,sink);
    }
    for(int k=0;k<ng;k++)out.cost+=f.cap[finals[k]^1]*g[k].cost;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++)if(first[i][k]>=0)out.steps[j[i].id][k]=f.cap[first[i][k]^1];
    return out;
}
Outcome plan_uncached(const Job*j,int n,int t){
    if(mode>=1&&mode<=5){
        Outcome a;
        for(int k=0;k<3;k++){
            double target[MaxEV]{};int units[MaxEV]{}, order[MaxEV],ph[3]{},total=0;
            double lax[MaxEV];
            for(int i=0;i<n;i++){order[i]=i;lax[i]=j[i].deadline-double(j[i].units)/j[i].amp;
                target[i]=min(j[i].amp,j[i].units);}
            if(mode==4){
                double lo=-256,hi=256;
                for(int it=0;it<28;it++){double L=(lo+hi)/2,v=0;for(int i=0;i<n;i++)v+=clamp(j[i].amp*(L-lax[i]+1),0.,target[i]);
                    if(v<FeederCap)lo=L;else hi=L;}
                for(int i=0;i<n;i++)target[i]=clamp(j[i].amp*(hi-lax[i]+1),0.,target[i]);}
            if(mode==2||mode==3)stable_sort(order,order+n,[&](int a,int b){return mode==2?j[a].deadline<j[b].deadline:lax[a]<lax[b];});
            if(mode==1)stable_sort(order,order+n,[&](int a,int b){return j[a].id<j[b].id;});
            if(mode==1||mode==4||mode==5){
                while(total<FeederCap){
                    int best=-1;double pri=-1e6;
                    for(int h=0;h<n;h++){int i=order[h];if(units[i]>=j[i].amp||units[i]>=j[i].units||ph[j[i].phase]>=PhaseCap)continue;
                        double v=mode==1?-units[i]:mode==4?2*(target[i]-units[i])-1:1.-.001*units[i]-.00001*j[i].deadline;
                        if(mode==4&&v<=0)continue;
                        if(v>pri){pri=v;best=i;}}
                    if(best<0)break;units[best]++;ph[j[best].phase]++;total++;
                }
            } else for(int h=0;h<n;h++){
                int i=order[h],x=min({j[i].units,j[i].amp,PhaseCap-ph[j[i].phase],FeederCap-total});
                units[i]=x;ph[j[i].phase]+=x;total+=x;}
            for(int i=0;i<n;i++)a.steps[j[i].id][k]=units[i];
        }return a;
    }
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
static thread_local std::unordered_map<std::string,Outcome> memo;
static thread_local bool caching=false;
extern "C" void clear_cache(){caching=true;memo.clear();}
static Outcome plan(const Job*j,int n,int t){
    if(!caching)return plan_uncached(j,n,t);
    int head[4]={t%288,FeederCap,(scenario==8||scenario==14),mode>=1&&mode<=5?mode:0};
    std::string key(reinterpret_cast<char*>(head),sizeof(head));key.append(reinterpret_cast<const char*>(j),n*sizeof(Job));
    auto prior=memo.find(key); if(prior!=memo.end())return prior->second;
    auto val=plan_uncached(j,n,t);memo.emplace(std::move(key),val);return val;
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
        const double*u=pars+5*a; double energy[MaxEV]{},observed[MaxEV]{},lastmeter[MaxEV]{},lastend[MaxEV]{},memory[MaxEV][4]{},cost=0,peak=0;
        
        int schedules[MaxEV][3]{},anchor=-10,viol=0,solves=0;
        int checks=0,acts=0,blocks=0,executed=0,peak_debt=0,reclaimed=0; int debt[MaxEV]{},shifts[MaxEV][3]{};
        double pil[MaxEV][512]{},meter[MaxEV][512]{},exposure[MaxEV]{};
        int metadata[2]{};double features[67*4]{};

        for(int t=first;t<last;t++){
            bool event=false;for(int i=0;i<n;i++)event|=(t==int(rows[11*i])||t==int(rows[11*i+1]));
            auto tick_start=std::chrono::steady_clock::now();bool replanning=t-anchor>=cadence||event; if(replanning){
                anchor=t;Job js[MaxEV];int nj=0;
                for(int i=0;i<n;i++){
                    const double*r=rows+11*i;
                    if(t<int(r[0])||t>=int(r[1]))continue;
                    double rem=max(0.,r[4]*exp(u[1])-observed[i]);if(rem<.025)continue;
                    int left=max(1,int(round(r[2]*exp(u[0])))-(t-int(r[0])));
                    if(mode==0)left=max(3,left);
                    // Reserve time to energize an EV after a pilot change, priced by measured lag.
                    // The input is a case-local estimate, never the simulator's true lag.
                    double lag=u[3];
                    double age=t-int(r[0]);
                    double stale=age<3 || memory[i][0]<8 ? 1.0 : .45;
                    left=max(3,left-int(round(lag*stale)));
                    int deadline=min(horizon,left);
                    double eff=clamp(.90*exp(u[2]),.28,1.0);
                    double duty=rem*min(1.0,double(horizon)/left);
                    eff=clamp(eff/(1.+.075*lag*stale),.24,1.);
                    if(mode>=6){
                        int now=clamp(int(round(memory[i][0]/8)),0,4);
                        int measured=clamp(int(round(lastmeter[i]/8)),0,4);
                        int high=clamp(int(round(r[5]/8)),1,4);
                        double pred=table[neural?1:0][now][measured][high];
                        double meter_eff=(pred>0?pred/(8*high):.9);
                        double support=observed[i]>0 ? .45:.20;
                        if(mode==7){double direction=high>=now?1.:0.;double mar=.25*avg_margin[now][measured][high];
                            meter_eff=clamp(meter_eff-mar/(8*high),.10,1.10);}
                        eff=clamp((1-support)*eff+support*meter_eff,.16,1.);
                        if(mode>=6&&mode<=8){
                            // Moment reduction of 32 jointly sampled training-fleet demand, dwell and uptake factors.
                            double burden=0.;
                            for(int z=0;z<32;z++){
                                auto &v=demand_draws[z];double service=max(.05,eff*clamp(v[2],.55,1.2));
                                double available=clamp(left*v[1],1.,double(horizon));
                                double target=max(0.,r[4]*exp(u[1])*v[0]-observed[i]);
                                double shortfall=max(0.,target-service*available*Quantum*high);
                                burden+=(target+.15*shortfall)*min(1.,double(horizon)/max(1.,left*v[1]))/service;
                            }
                            duty=burden*eff/32.;
                            if(costw!=1||price(t)!=18)duty*=clamp(1.-.10*costw*(price(t)/18.-1.),.65,1.12);
                        }
                    }
                    int units=min(4*deadline,int(ceil(duty/(eff*Quantum)-1e-8)));
                    if(units>0)js[nj++]={i,deadline,units,min(4,max(1,int(round(r[5]/8.)))),int(r[10])};
                }
                for(int i=0;i<n;i++)fill(schedules[i],schedules[i]+3,0);
                if(nj){Outcome choice=plan(js,nj,t);solves++;for(int i=0;i<n;i++)copy(choice.steps[i],choice.steps[i]+3,schedules[i]);}
                for(int i=0;i<n;i++)fill(shifts[i],shifts[i]+3,0);
                if(checks<allowed_checks && t>=start_at && nj>=2 && (mode<6 || (t-start_at)%3==0)){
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
                    if(choices.empty()&&mode>=6)checks++; if(!choices.empty()){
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
                        double fext[4][79]{};
                        for(int c=0;c<metadata[0];c++){
                            auto &tr=choices[c];int ph=js[tr.from].phase;std::copy(features+67*c,features+67*(c+1),fext[c]);
                            int permcount[3]{},cnt[3]{};double sum[3]{},un[3]{};
                            for(int jj=0;jj<nj;jj++){auto &v=js[jj];cnt[v.phase]++;permcount[int(rows[11*v.id+10]+(v.id%3))%3]++;
                                sum[v.phase]+=v.units/double(max(1,v.deadline));un[v.phase]+=v.amp;}
                            double *g=fext[c]+67;g[0]=cnt[ph];g[1]=sum[ph];g[2]=un[ph];g[3]=nj;g[4]=sum[0]+sum[1]+sum[2];g[5]=un[0]+un[1]+un[2];g[6]=debt[js[tr.from].id];g[7]=debt[js[tr.to].id];g[8]=permcount[ph]; g[9]=cnt[(ph+1)%3];g[10]=sum[(ph+1)%3];g[11]=cnt[(ph+2)%3];
                        }
                        if((rule>=30&&rule<=39)||(forcepick>=-1&&rule==99&&checks==1)){first_count=metadata[0];std::memcpy(first_features,fext,sizeof(fext));
                            std::memset(graph_rec,0,sizeof(graph_rec));
                            for(int z=0;z<metadata[0];z++){
                              const auto &c=choices[z];auto &batch=graph_rec[z];
                              for(int jj=0;jj<nj;jj++){
                                auto &v=js[jj];int id=v.id;if(id>=8)continue;double *p=batch[id];
                                p[0]=1;p[1]=v.phase;p[2]=(id==js[c.from].id);p[3]=(id==js[c.to].id);
                                p[4]=v.deadline/72.;p[5]=v.units/100.;p[6]=v.amp/4.;p[7]=debt[id]/4.;
                                int start=int(rows[11*id]);for(int h=0;h<4;h++){
                                  int ix=t-4+h;if(ix>=start){p[8+2*h]=pil[id][ix]/4.;p[9+2*h]=meter[id][ix]/4.;}}
                                double exposure=0.,supply=0.;int k=0;
                                for(int ix=t-1;ix>=start&&k<4;ix--){if(pil[id][ix]>0){batch[id][19-k]=meter[id][ix]/std::max(.2,pil[id][ix]);k++;}}
                              }
                            }
    }
                        
                        for(int c=0;c<metadata[0];c++){
                            const auto &tr=choices[c];const double *ft=features+67*c;
                            double v=-1e10;
                            if(rule==1) v=direct_pred(ft);
                            if(rule==2 || rule==3 || rule==4) v=max(0.,gain_pred(ft))-max(0.,harm_pred(ft));
                            if(rule==7) v=max(0.,wallgain_pred(ft))-max(0.,wallharm_pred(ft));
                            if(rule>=10&&rule<=25){
                                const double *f=fext[c]; auto linear=[&](int row){double y=weights[row][79];
                                    for(int j=0;j<79;j++)y+=weights[row][j]*(f[j]-center_x[j])/scale_x[j];return y;};
                                double jointB=max(0.,linear(2)),jointH=max(0.,linear(3));
                                if(rule==10)v=linear(0);
                                if(rule==11)v=linear(1);
                                if(rule==12)v=jointB-jointH;
                                if(rule==13)v=max(0.,linear(4))-max(0.,linear(5));
                                if(rule==14)v=jointB;
                                if(rule==15)v=jointB-max(0.,linear(6));
                                if(rule==16)v=jointB-1.5*jointH;
                                if(rule==17)v=linear(7);
                                if(rule==18)v=max(0.,linear(8))-max(0.,linear(9));
                                if(rule==19)v=max(0.,linear(10))-max(0.,linear(11));
                                if(rule==20)v=max(0.,linear(12))-max(0.,linear(13));
                                if(rule==21)v=max(0.,linear(14))-max(0.,linear(15));
                                if(rule>=22){const auto &a=js[tr.from],&b=js[tr.to];int k=__builtin_popcount((unsigned)tr.mask);
                                    double room=0;for(int h=0;h<nj;h++)if(js[h].phase==a.phase)room+=double(js[h].units)/js[h].deadline;
                                    double cpu=max(0.,(PhaseCap-room)*max(1,a.deadline));
                                    double outstanding=rule==24?0.:debt[a.id];
                                    if(rule!=25 && outstanding+k>cpu+.5)continue;
                                    v=jointB-jointH-.02*max(0.,outstanding+k-cpu);}
                            }
                            if(rule>=30&&rule<40){double bh[2];v=graph_score(graph_rec[c],std::min(5,rule-30),bh);} 
 if(rule==99)v=(checks==1&&c==forcepick)?100:-1e10;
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
            if(replanning){tick_latency.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-tick_start).count());}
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

                if(scenario==7){
                    double goal=min(commanded,r[6]*curve),tau=goal>=lastend[i]?14.:4.;
                    double val=goal+(lastend[i]-goal)*tau/300.*(1-exp(-300./tau));
                    lastend[i]=goal+(lastend[i]-goal)*exp(-300./tau);
                    actual=clamp(val,0.,commanded);
                }
                double e=min(max(0.,r[3]-energy[i]),actual*208./12000.);
                double sensed=e;
                if(scenario==12){
                    double u1=max(1e-12,uniform_key(i,t,1)),u2=uniform_key(i,t,2);
                    sensed=max(0.,e+sqrt(-2*log(u1))*cos(6.283185307*u2)*208./12000.);
                }
                if(scenario==11||scenario==15){
                    double last=lastmeter[i]*208./12000.;
                    if(uniform_key(i,t,3)<.25)sensed=last;
                    else if(t-int(r[0])==int(uniform_key(i,0,4)*20))sensed=.8*e+.2*last;
                }
                observed[i]+=sensed;lastmeter[i]=sensed*12000./208.;
                
                if(t<0||t>=512) std::abort();
                int inc=shifts[i][t-anchor];
                if(inc>0){debt[i]++;executed++;}else if(inc<0 && rule!=4 && debt[i]>0){debt[i]--;reclaimed++;}
                peak_debt=max(peak_debt,debt[i]);
                if((rule==3||rule==4) && debt[i]>3)std::abort();
                pil[i][t]=commanded/8.;meter[i][t]=sensed/Quantum;exposure[i]+=commanded/8.;
                energy[i]+=e;cost+=e*price(t)*.01;total+=12*e;
            }
            if(pilSum>FeederCap*8||*max_element(ph,ph+3)>PhaseCap*8)viol++;
            peak=max(peak,total);
        }
        double gap=0,met=0;for(int i=0;i<n;i++){double x=max(0.,rows[11*i+3]-energy[i]);gap+=x;met+=(x<=.5);}
        logs[0]=checks;logs[1]=acts;logs[2]=blocks;logs[3]=executed;logs[4]=peak_debt;logs[5]=reclaimed;double*o=output+(6+n)*a;for(int j=0;j<n;j++)o[6+j]=max(0.,rows[11*j+3]-energy[j]);o[0]=gap/n;o[1]=cost/n;o[2]=met/n;o[3]=peak;o[4]=viol;o[5]=solves;
    }
}

extern "C" void configure(int m,int e,int p,int h,int cd,double cost,unsigned long long seed,int force){
    mode=m;scenario=e;neural=p;horizon=h;cadence=cd;FeederCap=(e==9||e==14)?6:8;costw=cost;seed0=seed;forcepick=force;first_count=0;
}
extern "C" void load_tables(const double*n,const double*d,const double*w,const double*m,const double*sd){
    std::memcpy(table,n,sizeof(table));std::memcpy(demand_draws,d,sizeof(demand_draws));std::memcpy(weights,w,sizeof(weights));std::memcpy(center_x,m,sizeof(center_x));std::memcpy(scale_x,sd,sizeof(scale_x));
}
extern "C" int get_features(double*f){std::memcpy(f,first_features,sizeof(first_features));return first_count;}

extern "C" void get_nodes(double*p){std::memcpy(p,graph_rec,sizeof(graph_rec));}
extern "C" void set_network(const double *p){std::memcpy(NN,p,sizeof(NN));}
extern "C" void forward_net(const double*p,int k,double*out){graph_score(reinterpret_cast<const double(*)[20]>(p),k,out);}
extern "C" void set_five_min_margin(const double*p){std::memcpy(avg_margin,p,sizeof(avg_margin));}
extern "C" int pop_latency(double *dest,int n){int m=std::min(n,int(tick_latency.size()));std::copy(tick_latency.begin(),tick_latency.begin()+m,dest);tick_latency.clear();return m;}
