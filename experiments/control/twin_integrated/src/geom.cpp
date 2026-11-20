#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
using namespace std;
constexpr int N=8,K=4;
extern "C" void geometry(const float*ss,const signed char*del,int count,float*labels,short*cutout,short*debtout){
    for(int n=0;n<count;n++){
        const float*s=ss+n*N*32;const signed char*deltas=del+n*4*N;
        int debt[N]{},cap[K][N]{},pc[K][3]{},fc[K]{},ph[N]{},deadline[N]{};
        for(int k=0;k<K;k++){fc[k]=8;for(int p=0;p<3;p++)pc[k][p]=4;}
        for(int i=0;i<N;i++){
            const float*f=s+i*32;if(f[0]<.5)continue;
            int t=deadline[i]=int(f[2]);ph[i]=int(f[5]);int nominal=int(f[4]);
            double measured=f[27],pilot=f[26];
            int accepted=(measured>=0 && pilot>0 && measured+1.25<pilot)?
              min(nominal,max(1,int(ceil((measured+1.)/8.)))):nominal;
            int urgent=max(0,int(f[3])-max(0,t-K)*nominal);
            debt[i]=min(40,max(urgent,int(ceil(max(0.f,max(f[7],f[8]))/(208.*8/12000.)-1e-7))));
            for(int k=0;k<K;k++){
                int booked=k<2?int(f[10+k]):0;
                booked=min(booked,accepted);
                cap[k][i]=k+1<t?max(0,accepted-booked):0;
                fc[k]-=booked;pc[k][ph[i]]-=booked;
            }
        }
        int sums[256]{},available[256]{},phasecap[256][K][3]{},base[256]{};
        for(int m=1;m<256;m++){
            int i=__builtin_ctz((unsigned)m),rest=m&(m-1);sums[m]=sums[rest]+debt[i];
            for(int k=0;k<K;k++){
                int transfer=0;
                for(int p=0;p<3;p++){phasecap[m][k][p]=phasecap[rest][k][p]+(ph[i]==p?cap[k][i]:0);
                    transfer+=min(max(0,pc[k][p]),phasecap[m][k][p]);}
                available[m]+=min(max(0,fc[k]),transfer);
            }base[m]=sums[m]-available[m];
        }
        int H=*max_element(base,base+256),both=255,either=0;float*dest=labels+n*36;
        dest[0]=H;
        for(int m=0;m<256;m++){if(base[m]==H){both&=m;either|=m;}cutout[n*256+m]=base[m];}
        for(int i=0;i<N;i++){
            dest[1+i]=debt[i]>0&&((both>>i)&1);
            dest[9+i]=((either>>i)&1) && s[32*i]>.5;debtout[n*N+i]=debt[i];
        }
        int indmin=0;for(int i=0;i<N;i++)indmin+=max(0,base[1<<i]);dest[33]=indmin;dest[34]=H-indmin;
        for(int a=0;a<4;a++){
            int nd[N],sdelta[256]{},exact=0;
            for(int i=0;i<N;i++)nd[i]=max(0,debt[i]-deltas[a*N+i]);
            for(int m=1;m<256;m++){
                int i=__builtin_ctz((unsigned)m);sdelta[m]=sdelta[m&(m-1)]+nd[i]-debt[i];exact=max(exact,base[m]+sdelta[m]);
            }
            dest[17+a]=exact;
            int remainder[N];copy(nd,nd+N,remainder);int order[N];iota(order,order+N,0);
            stable_sort(order,order+N,[&](int i,int j){return deadline[i]<deadline[j];});
            for(int k=0;k<K;k++){int used[3]{},total=0;
                for(int z=0;z<N;z++){int i=order[z],p=ph[i];
                    int v=max(0,min({remainder[i],cap[k][i],pc[k][p]-used[p],fc[k]-total}));
                    remainder[i]-=v;used[p]+=v;total+=v;}}
            dest[21+a]=accumulate(remainder,remainder+N,0);
            dest[25+a]=max(0,max(base[both]+sdelta[both],base[either]+sdelta[either]));
            double raw=0;for(int i=0;i<N;i++)raw+=max(0,int(deltas[a*N+i]))*dest[1+i]-max(0,-int(deltas[a*N+i]))*dest[9+i];
            dest[29+a]=raw;
        }
        dest[35]=int(s[0]); // reserved for format version checks
    }
}
