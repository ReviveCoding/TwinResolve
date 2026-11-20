#include <algorithm>
#include <array>
extern "C" void evalsets(const double* v,const int* sets,int n,int draws,double* output){
 const int units[]={0,1,1,2};
 for(int k=0;k<n;k++){double total=0;for(int s=0;s<draws;s++){double d[9]={},f[9];
 for(int j=0;j<8;j++){int view=sets[8*k+j];const double* val=v+(((s*8+j)*3+view)*4);
 for(int b=0;b<=8;b++){double best=d[b]+val[0];for(int a=1;a<4;a++)if(b>=units[a])best=std::max(best,d[b-units[a]]+val[a]);f[b]=best;}
 std::copy(f,f+9,d);}total+=d[8];}output[k]=total/draws;}}
