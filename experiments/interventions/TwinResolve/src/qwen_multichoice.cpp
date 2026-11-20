#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
void add(llama_batch& b,llama_token t,int pos,int seq,bool out){
 int i=b.n_tokens++;b.token[i]=t;b.pos[i]=pos;b.n_seq_id[i]=1;b.seq_id[i][0]=seq;b.logits[i]=out;
}
int main(int argc,char**argv){
 if(argc!=3)return 2;string root=argv[2];llama_backend_init();auto p=llama_model_default_params();p.n_gpu_layers=0;p.use_extra_bufts=false;p.load_mode=LLAMA_LOAD_MODE_MMAP;
 auto model=llama_model_load_from_file(argv[1],p);if(!model)return 3;auto c=llama_context_default_params();c.n_ctx=768;c.n_seq_max=4;c.n_batch=512;c.n_ubatch=96;c.n_threads=4;c.n_threads_batch=4;c.embeddings=true;c.pooling_type=LLAMA_POOLING_TYPE_NONE;
 auto ctx=llama_init_from_model(model,c);if(!ctx)return 4;auto voc=llama_model_get_vocab(model);auto batch=llama_batch_init(512,0,1);
 const int nv=llama_vocab_n_tokens(voc),dim=llama_model_n_embd(model);
 int finished=0;{ifstream f(root+"/qwen_forward.csv");string line;while(getline(f,line))if(!line.empty()&&isdigit(line[0]))finished++;}
 if(finished%4)return 5;ofstream csv(root+"/qwen_forward.csv",ios::app),H(root+"/qwen_hidden.bin",ios::app|ios::binary);if(!finished)csv<<"index,tokens,logit_A,logit_B,logsumexp_others,wall_s,dim\n";csv.precision(10);
 for(int first=finished;first<32;first+=4){auto start=chrono::steady_clock::now();llama_memory_clear(llama_get_memory(ctx),true);vector<vector<llama_token>>T;batch.n_tokens=0;
  for(int j=0;j<4;j++){ifstream f(root+"/"+to_string(first+j)+".txt");stringstream st;st<<f.rdbuf();auto s=st.str();vector<llama_token>t(s.size()+16);int n=llama_tokenize(voc,s.data(),s.size(),t.data(),t.size(),false,true);if(n<=0||n>=192)return 6;t.resize(n);for(int k=0;k<n-1;k++)add(batch,t[k],k,j,false);T.push_back(t);}
  llama_set_embeddings(ctx,false);if(llama_decode(ctx,batch))return 7;batch.n_tokens=0;
  for(int j=0;j<4;j++)add(batch,T[j].back(),T[j].size()-1,j,true);
  llama_set_embeddings(ctx,true);if(llama_decode(ctx,batch))return 8;llama_synchronize(ctx);
  for(int j=0;j<4;j++){auto logits=llama_get_logits_ith(ctx,j);auto hidden=llama_get_embeddings_ith(ctx,j);if(!logits||!hidden)return 9;
   float m=*max_element(logits,logits+nv);double sum=0;for(int k=0;k<nv;k++)if(k!=32&&k!=33)sum+=exp(double(logits[k]-m));
   csv<<first+j<<','<<T[j].size()<<','<<logits[32]<<','<<logits[33]<<','<<m+log(sum)<<','<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<','<<dim<<'\n';H.write((char*)hidden,dim*sizeof(float));}
  H.flush();csv.flush();
 }
 llama_batch_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
