#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
vector<llama_token> tokens(const llama_vocab*v,const string&s,bool special){vector<llama_token>b(s.size()+16);int n=llama_tokenize(v,s.data(),s.size(),b.data(),b.size(),false,special);if(n<1)throw runtime_error("tokenizer");b.resize(n);return b;}
int main(int argc,char**argv){
 if(argc!=5)return 2;
 string directory=argv[2];int n=stoi(argv[3]);string root=argv[4];llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.use_extra_bufts=false;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
 auto model=llama_model_load_from_file(argv[1],mp);if(!model)return 3;
 auto cp=llama_context_default_params();cp.n_ctx=256;cp.n_batch=256;cp.n_ubatch=16;cp.n_threads=2;cp.n_threads_batch=2;cp.embeddings=true;cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
 auto ctx=llama_init_from_model(model,cp);if(!ctx)return 4;auto voc=llama_model_get_vocab(model);auto ta=tokens(voc,"A",false),tb=tokens(voc,"B",false);if(ta.size()!=1||tb.size()!=1)return 6;
 ofstream H(root+"/qwen_hidden.bin",ios::binary),O(root+"/qwen_forward.csv");O<<"index,tokens,logit_A,logit_B,logsumexp_others,wall_s,dim,reused_tokens\n";O.precision(10);
 vector<llama_token> previous;
 for(int i=0;i<n;i++){ifstream f(directory+"/"+to_string(i)+".txt");stringstream s;s<<f.rdbuf();auto tok=tokens(voc,s.str(),true);auto begin=chrono::steady_clock::now();size_t common=0;
 while(common+1<tok.size() && common<previous.size() && previous[common]==tok[common])++common;
 if(common==0 || !llama_memory_seq_rm(llama_get_memory(ctx),0,common,-1)){llama_memory_clear(llama_get_memory(ctx),true);common=0;}
 llama_set_embeddings(ctx,false);int rest=int(tok.size()-common)-1;
 if(rest){auto first=llama_batch_get_one(tok.data()+common,rest);if(llama_decode(ctx,first))return 7;}
 llama_set_embeddings(ctx,true);auto last=llama_batch_get_one(tok.data()+tok.size()-1,1);if(llama_decode(ctx,last))return 7;
 previous=tok;llama_synchronize(ctx);
 auto L=llama_get_logits_ith(ctx,-1);auto h=llama_get_embeddings_ith(ctx,-1);if(!L||!h){cerr<<"missing final outputs";return 8;}
 int nv=llama_vocab_n_tokens(voc),dim=llama_model_n_embd(model);float m=*max_element(L,L+nv);double Z=0;for(int j=0;j<nv;j++)if(j!=ta[0]&&j!=tb[0])Z+=exp(double(L[j]-m));
 O<<i<<','<<tok.size()<<','<<L[ta[0]]<<','<<L[tb[0]]<<','<<m+log(Z)<<','<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<','<<dim<<','<<common<<'\n';O.flush();H.write(reinterpret_cast<const char*>(h),dim*sizeof(float));H.flush();
 }
 llama_free(ctx);llama_model_free(model);llama_backend_free();
}
