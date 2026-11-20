// Apply only issued schedules and the current EVSE connection state.
// All scores use reported demand/dwell, metered energy, and past pilot commands.
thread_local int cheap_extra=0, standard_extra=0, peak_limit=8, standard_limit=8;
extern "C" void set_limits(int cheap,int standard,int peak,int mid){
    cheap_extra=cheap;standard_extra=standard;peak_limit=peak;standard_limit=mid;
}
void expanded(int t,int n,const double* rows,const double* u,const double* energy,
              const int schedules[][3],int offset,double* result) {
    int phase[NW]{}, nominal[NW]{}, alloc[NW]{}, per_phase[3]{}, total=0;
    double rem[NW]{},priority[NW]{};
    for(int i=0;i<n;i++){
        const double* r=rows+17*i;
        if(t<int(r[0])||t>=int(r[1]))continue;
        phase[i]=int(r[10]); nominal[i]=int(r[5]/8);
        rem[i]=std::max(0.,r[4]*std::exp(u[1])-energy[i]);
        double left=std::max(1.,r[2]*std::exp(u[0])-(t-int(r[0])));
        double urgency=rem[i]/(left*Quantum*std::max(1,nominal[i]));
        priority[i]=2*std::min(urgency,2.)+.35*(hp[i][HIST-1]>=8);
        alloc[i]=schedules[i][offset];total+=alloc[i];per_phase[phase[i]]+=alloc[i];
    }
    int permitted[NW]{};
    for(int i=0;i<n;i++){
        permitted[i]=nominal[i];
        // Require two consecutive stable pilots and observed currents before releasing unused capacity.
        const int a=HIST-1,b=HIST-2;
        if(hp[i][a]>=16 && hp[i][b]==hp[i][a] && hi[i][a]>=0 && hi[i][b]>=0
           && std::abs(hi[i][a]-hi[i][b])<=2 && hp[i][a]-std::max(hi[i][a],hi[i][b])>=8){
            permitted[i]=std::min(nominal[i],std::max(1,(int)std::ceil((std::max(hi[i][a],hi[i][b])+2.)/8.)));
        }
    }
    const int tariff=price(t);
    if(tariff==9 || tariff==18){
        for(int i=0;i<n;i++)if(alloc[i]>permitted[i]){
            int give=alloc[i]-permitted[i];alloc[i]-=give;per_phase[phase[i]]-=give;total-=give;
        }
    }
    int ceiling=tariff==36?peak_limit:FeederCap;
    while(total>ceiling){
        int ix=-1;double lowest=1e20;
        for(int i=0;i<n;i++)if(alloc[i]>0){
            double rank=priority[i]-.35*alloc[i]/std::max(1,nominal[i]);
            if(rank<lowest){ix=i;lowest=rank;}
        }
        if(ix<0)break;
        --alloc[ix];--per_phase[phase[ix]];--total;
    }
    int extra=tariff==9?cheap_extra:(tariff==18?standard_extra:0);
    for(int step=0;step<extra && total<ceiling;step++){
        int ix=-1;double highest=-1e20;
        for(int i=0;i<n;i++){
            if(alloc[i]>=permitted[i]||per_phase[phase[i]]>=PhaseCap||rem[i]<=alloc[i]*Quantum)continue;
            double rank=priority[i]-.35*alloc[i]/std::max(1,nominal[i]);
            if(rank>highest){ix=i;highest=rank;}
        }
        if(ix<0)break;
        ++alloc[ix];++per_phase[phase[ix]];++total;
    }
    for(int i=0;i<n;i++)result[i]=alloc[i];
}
