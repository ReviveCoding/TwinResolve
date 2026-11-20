#include "llama.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
void add(llama_batch& b,llama_token token,int pos,int seq,bool logits){
 int row=b.n_tokens++;b.token[row]=token;b.pos[row]=pos;b.n_seq_id[row]=1;b.seq_id[row][0]=seq;b.logits[row]=logits;
}
int main(int argc,char** argv){
 if(argc!=3)return 2;string root=argv[2];constexpr int batch_size=4, limit=64;
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.use_extra_bufts=false;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
 auto mdl=llama_model_load_from_file(argv[1],mp);if(!mdl)return 3;
 auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_seq_max=batch_size;cp.n_batch=768;cp.n_ubatch=96;cp.n_threads=4;cp.n_threads_batch=4;
 auto ctx=llama_init_from_model(mdl,cp);if(!ctx)return 4;auto voc=llama_model_get_vocab(mdl);
 auto b=llama_batch_init(768,0,1);int nv=llama_vocab_n_tokens(voc);int finished=0;
 {ifstream f(root+"/timing.csv");string line;while(getline(f,line))if(!line.empty() && isdigit(line[0]))finished++;}
 if(finished%4)return 8;
 ofstream log(root+"/timing.csv",ios::app);if(!finished)log<<"index,prompt_tokens,generated_tokens,batch_seconds\n";log.precision(10);
 for(int first=finished;first<24;first+=batch_size){
  int n=min(batch_size,24-first);llama_memory_clear(llama_get_memory(ctx),true);b.n_tokens=0;vector<int> pos(n,0),last(n),origin(n),length(n,0);vector<string> replies(n);vector<bool> done(n,false);
  for(int s=0;s<n;s++){ifstream f(root+"/"+to_string(first+s)+".txt");stringstream st;st<<f.rdbuf();auto msg=st.str();vector<llama_token> toks(msg.size()+2);int nt=llama_tokenize(voc,msg.data(),msg.size(),toks.data(),toks.size(),false,true);if(nt<1||nt+limit>=256)return 5;origin[s]=nt;
   for(int i=0;i<nt;i++)add(b,toks[i],pos[s]++,s,i==nt-1);last[s]=b.n_tokens-1;}
  auto start=chrono::steady_clock::now();
  for(int step=0;step<limit;step++){
   if(llama_decode(ctx,b)!=0)return 6;llama_synchronize(ctx);vector<int> next(n,-1);
   for(int s=0;s<n;s++)if(!done[s]){auto p=llama_get_logits_ith(ctx,last[s]);if(!p)return 7;llama_token tok=max_element(p,p+nv)-p;
    if(llama_vocab_is_eog(voc,tok)){done[s]=true;continue;}
    char buf[4096];int len=llama_token_to_piece(voc,tok,buf,sizeof(buf),0,false);if(len<0)return 9;
    replies[s].append(buf,len);length[s]++;next[s]=tok;}
   b.n_tokens=0;for(int s=0;s<n;s++)if(!done[s]){add(b,next[s],pos[s]++,s,true);last[s]=b.n_tokens-1;}
   if(b.n_tokens==0)break;
  }
  double seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
  for(int s=0;s<n;s++){ofstream o(root+"/"+to_string(first+s)+".out",ios::binary);o<<replies[s];log<<first+s<<','<<origin[s]<<','<<length[s]<<','<<seconds<<'\n';}log.flush();
 }
 llama_batch_free(b);llama_free(ctx);llama_model_free(mdl);llama_backend_free();
}
