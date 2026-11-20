#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using namespace std;
using clock_type=chrono::steady_clock;
double seconds(clock_type::time_point t){return chrono::duration<double>(clock_type::now()-t).count();}
vector<llama_token> tokenize(const llama_vocab*v,const string&s){vector<llama_token>t(s.size()+4);int n=llama_tokenize(v,s.data(),s.size(),t.data(),t.size(),false,true);if(n<1)std::abort();t.resize(n);return t;}
void add(llama_batch& b,llama_token tok,int pos,int seq,bool last){auto i=b.n_tokens++;b.token[i]=tok;b.pos[i]=pos;b.n_seq_id[i]=1;b.seq_id[i][0]=seq;b.logits[i]=last;}
int main(int argc,char**argv){
 if(argc!=3)return 2;llama_backend_init();auto m=llama_model_default_params();m.n_gpu_layers=0;m.load_mode=LLAMA_LOAD_MODE_MMAP;m.use_extra_bufts=false;
 auto mdl=llama_model_load_from_file(argv[1],m);if(!mdl)return 3;auto p=llama_context_default_params();p.n_ctx=768;p.n_seq_max=5;p.kv_unified=true;p.n_threads=4;p.n_threads_batch=4;p.n_batch=512;p.n_ubatch=128;
 auto ctx=llama_init_from_model(mdl,p);if(!ctx)return 4;auto mem=llama_get_memory(ctx);auto voc=llama_model_get_vocab(mdl);auto b=llama_batch_init(512,0,1);
 vector<array<int,4>> arms;for(int r=0;r<2;r++)for(int shared:{0,1})for(int hot:{0,1})for(int con:{1,4})arms.push_back({r,shared,hot,con});
 mt19937 rng(51013);shuffle(arms.begin(),arms.end(),rng);ofstream out(argv[2]);out<<"rep,shared,hot,con,request,prompt_tokens,cached_tokens,warmup_s,group_seconds,ttft_s,choice,correct,logit_difference\n";out.precision(10);
 array<string,4> tags={"Cedar","Birch","Olive","Maple"};array<string,4> states={"A 2 B 9","A 8 B 3","A 4 B 6","A 9 B 5"};int step=0;
 for(auto arm:arms){
  int rep=arm[0],shared=arm[1],hot=arm[2],con=arm[3];vector<vector<llama_token>> inputs;
  for(int i=0;i<4;i++){string tag=shared?"Shared":tags[i];string msg="<|im_start|>user\n"+tag+" record. Choose the EV departing sooner using only the two reported minutes. Output A or B only. Minutes: "+states[i]+". /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";inputs.push_back(tokenize(voc,msg));}
  int common=0;while(common+1<int(inputs[0].size())&&all_of(inputs.begin()+1,inputs.end(),[&](const auto& t){return common<int(t.size())&&t[common]==inputs[0][common];}))common++;
  if(!hot)common=0;llama_memory_clear(mem,true);double warm=0;
  if(common){auto start=clock_type::now();b.n_tokens=0;for(int j=0;j<common;j++)add(b,inputs[0][j],j,0,j+1==common);if(llama_decode(ctx,b))return 5;llama_synchronize(ctx);warm=seconds(start);}
  auto start=clock_type::now();vector<double> lat(4),delta(4);
  for(int i=0;i<4;i+=con){auto batch_start=clock_type::now();b.n_tokens=0;array<int,4> last{};
   for(int s=i;s<i+con;s++){
    if(common)llama_memory_seq_cp(mem,0,s+1,0,-1);
    auto &t=inputs[s];for(int j=common;j<int(t.size());j++)add(b,t[j],j,s+1,j+1==int(t.size()));last[s]=b.n_tokens-1;}
   if(llama_decode(ctx,b))return 6;llama_synchronize(ctx);
   double t=seconds(batch_start);
   for(int s=i;s<i+con;s++){auto l=llama_get_logits_ith(ctx,last[s]);if(!l)return 7;delta[s]=l[32]-l[33];lat[s]=t;}
  }
  double wall=seconds(start);
  for(int i=0;i<4;i++){int choice=delta[i]>=0?0:1;out<<rep<<','<<shared<<','<<hot<<','<<con<<','<<i<<','<<inputs[i].size()<<','<<common<<','<<warm<<','<<wall<<','<<lat[i]<<','<<choice<<','<<(choice==i%2)<<','<<delta[i]<<'\n';}
  out.flush();fprintf(stderr,"bench block %d/16\n",++step);
 }
 llama_batch_free(b);llama_free(ctx);llama_model_free(mdl);llama_backend_free();
}
