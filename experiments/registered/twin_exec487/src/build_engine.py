"""Generate a reproducible controller from the frozen integer dispatch. PUE denotes a command quantum."""
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parents[1];src=R/'archive/src'
s=(src/'plant.cpp').read_text().replace('#include "trees.inc"','#include "trees.inc"\n#include <cstring>\n#include <cstdint>')
def rep(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
rep('constexpr int MaxEV=18, H=48, Phases=3, PhaseCap=4, FeederCap=8, MaxNodes=260','''thread_local int mode=0, scenario=0, law=0, neural=0, scoretype=0, horizon=48,FeederCap=8, cadence=3,forcepick=-1;
thread_local double costw=1.;
thread_local unsigned long long seed0=0;
double demand_draws[32][3]{},table[2][5][5][5]{},weights[16][90]{},center_x[90]{},scale_x[90]{};
double first_features[4][79]{}; int first_count=0; double seconds_slot=0;
constexpr int MaxEV=18, H=72, Phases=3, PhaseCap=4, MaxNodes=360''')
rep('int price(int t){','int price(int t){')
rep('return h>=16&&h<21?36:', 'return h>=16&&h<21?((scenario==8||scenario==14)?72:36):')
rep('for(int c:{9,18,36})','for(int c:{9,18,36,72})')
rep('struct Job {','''double uniform_key(int i,int t,int ch){
    unsigned long long z=seed0+0x9e3779b97f4a7c15ULL*(1+i)+0xbf58476d1ce4e5b9ULL*(1+t)+0x94d049bb133111ebULL*(1+ch);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL;
    return ((z^(z>>31))>>11)*0x1.0p-53;
}
struct Job {''')
rep('Outcome plan(const Job*j,int n,int t){','''Outcome plan(const Job*j,int n,int t){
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
    }''')
rep('if(t-anchor>=3||event)','if(t-anchor>=cadence||event)')
rep('double energy[MaxEV]{},memory','double energy[MaxEV]{},observed[MaxEV]{},lastmeter[MaxEV]{},lastend[MaxEV]{},memory')
rep('int left=max(3,int(round(r[2]*exp(u[0])))-(t-int(r[0])));','''int left=max(1,int(round(r[2]*exp(u[0])))-(t-int(r[0])));
                    if(mode==0)left=max(3,left);''')
rep('r[4]*exp(u[1])-energy[i]', 'r[4]*exp(u[1])-observed[i]')
rep('int deadline=min(H,left);','int deadline=min(horizon,left);')
rep('double duty=rem*min(1.0,double(H)/left);','double duty=rem*min(1.0,double(horizon)/left);')
rep('int units=min(4*deadline,','''if(mode>=6){
                        int now=clamp(int(round(memory[i][0]/8)),0,4);
                        int measured=clamp(int(round(lastmeter[i]/8)),0,4);
                        int high=clamp(int(round(r[5]/8)),1,4);
                        double pred=table[neural?1:0][now][measured][high];
                        double meter_eff=(pred>0?pred/(8*high):.9);
                        double support=observed[i]>0 ? .45:.20;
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
                    int units=min(4*deadline,''')
rep('int selected=-1;double best=threshold;', '''int selected=-1;double best=threshold;
                        double fext[4][79]{};
                        for(int c=0;c<metadata[0];c++){
                            auto &tr=choices[c];int ph=js[tr.from].phase;std::copy(features+67*c,features+67*(c+1),fext[c]);
                            int permcount[3]{},cnt[3]{};double sum[3]{},un[3]{};
                            for(int jj=0;jj<nj;jj++){auto &v=js[jj];cnt[v.phase]++;permcount[int(rows[11*v.id+10]+(v.id%3))%3]++;
                                sum[v.phase]+=v.units/double(max(1,v.deadline));un[v.phase]+=v.amp;}
                            double *g=fext[c]+67;g[0]=cnt[ph];g[1]=sum[ph];g[2]=un[ph];g[3]=nj;g[4]=sum[0]+sum[1]+sum[2];g[5]=un[0]+un[1]+un[2];g[6]=debt[js[tr.from].id];g[7]=debt[js[tr.to].id];g[8]=permcount[ph]; g[9]=cnt[(ph+1)%3];g[10]=sum[(ph+1)%3];g[11]=cnt[(ph+2)%3];
                        }
                        if(forcepick>=-1&&rule==99&&checks==1){first_count=metadata[0];std::memcpy(first_features,fext,sizeof(fext));}
                        ''')
rep('if(rule==5){','''if(rule>=10&&rule<=25){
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
                            if(rule==99)v=(checks==1&&c==forcepick)?100:-1e10;
                            if(rule==5){''')
rep('double e=min(max(0.,r[3]-energy[i]),actual*208./12000.);','''if(scenario==7){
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
                observed[i]+=sensed;lastmeter[i]=sensed*12000./208.;''')
rep('meter[i][t]=e/Quantum;', 'meter[i][t]=sensed/Quantum;')
rep('double support=observed[i]>0 ? .45:.20;','''double support=observed[i]>0 ? .45:.20;
                        if(mode==7){double direction=high>=now?1.:0.;double mar=weights[0][80+int(direction)];
                            meter_eff=clamp(meter_eff-mar/(8*high),.10,1.10);}''')
rep('if(checks<allowed_checks && t>=start_at && nj>=2)', 'if(checks<allowed_checks && t>=start_at && nj>=2 && (mode<6 || (t-start_at)%3==0))')
rep('if(!choices.empty()){','if(choices.empty()&&mode>=6)checks++; if(!choices.empty()){')
rep('Outcome plan(const Job*j,int n,int t){','Outcome plan_uncached(const Job*j,int n,int t){')
rep('#include <vector>','#include <vector>\n#include <unordered_map>\n#include <string>')
rep('extern "C" void check_plan(','''static thread_local std::unordered_map<std::string,Outcome> memo;
static thread_local bool caching=false;
extern "C" void clear_cache(){caching=true;memo.clear();}
static Outcome plan(const Job*j,int n,int t){
    if(!caching)return plan_uncached(j,n,t);
    int head[4]={t%288,FeederCap,(scenario==8||scenario==14),mode>=1&&mode<=5?mode:0};
    std::string key(reinterpret_cast<char*>(head),sizeof(head));key.append(reinterpret_cast<const char*>(j),n*sizeof(Job));
    auto prior=memo.find(key); if(prior!=memo.end())return prior->second;
    auto val=plan_uncached(j,n,t);memo.emplace(std::move(key),val);return val;
}
extern "C" void check_plan(''')
s+=r"""
extern "C" void configure(int m,int e,int p,int h,int cd,double cost,unsigned long long seed,int force){
    mode=m;scenario=e;neural=p;horizon=h;cadence=cd;FeederCap=(e==9||e==14)?6:8;costw=cost;seed0=seed;forcepick=force;first_count=0;
}
extern "C" void load_tables(const double*n,const double*d,const double*w,const double*m,const double*sd){
    std::memcpy(table,n,sizeof(table));std::memcpy(demand_draws,d,sizeof(demand_draws));std::memcpy(weights,w,sizeof(weights));std::memcpy(center_x,m,sizeof(center_x));std::memcpy(scale_x,sd,sizeof(scale_x));
}
extern "C" int get_features(double*f){std::memcpy(f,first_features,sizeof(first_features));return first_count;}
"""
out=R/'src'/'dispatch.cpp';out.write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-I',str(src),str(out),'-o',str(R/'src/dispatch.tmp.so')],check=True)
(R/'src/dispatch.tmp.so').replace(R/'src/dispatch.so')
