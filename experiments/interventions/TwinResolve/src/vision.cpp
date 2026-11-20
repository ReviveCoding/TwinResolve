#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <chrono>
using namespace std;
int main(int n,char**v){
 if(n!=4)return 2;string root=v[3];llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.use_extra_bufts=false;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
 auto model=llama_model_load_from_file(v[1],mp);if(!model)return 3;auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=256;cp.n_ubatch=32;cp.n_threads=3;cp.n_threads_batch=3;auto ctx=llama_init_from_model(model,cp);if(!ctx)return 4;
 auto m=mtmd_context_params_default();m.use_gpu=false;m.n_threads=3;m.warmup=false;m.image_min_tokens=16;m.image_max_tokens=64;auto vision=mtmd_init_from_file(v[2],model,m);if(!vision)return 5;
 auto voc=llama_model_get_vocab(model);llama_token ta,tb;if(llama_tokenize(voc,"A",1,&ta,1,false,false)!=1||llama_tokenize(voc,"B",1,&tb,1,false,false)!=1)return 6;
 int finished=0;{ifstream existing(root+"/scores.csv");string line;while(getline(existing,line))if(!line.empty() && line[0]>='0' && line[0]<='9')finished++;}
 ofstream output(root+"/scores.csv",ios::app);if(!finished)output<<"task,route,logit_A,logit_B,seconds,tokens\n";output.precision(10);
 for(int i=0;i<48;i++)for(int pass=0;pass<2;pass++){
 if(2*i+pass<finished)continue;
 string route=(pass+i)%2?"ui":"api"; auto start=chrono::steady_clock::now();string prefix=root+"/"+to_string(i);ifstream f(prefix+"_"+route+".txt");stringstream st;st<<f.rdbuf();string msg=st.str();mtmd_bitmap *bm=nullptr;
 if(route=="ui"){auto loc=msg.find("<__MEDIA__>");msg.replace(loc,11,mtmd_get_marker(vision));auto wrapper=mtmd_helper_bitmap_init_from_file(vision,(prefix+".png").c_str(),false,mtmd_helper_init_opt_default());bm=wrapper.bitmap;if(!bm)return 7;}
 auto cs=mtmd_input_chunks_init();mtmd_input_text txt{msg.c_str(),msg.size(),false,true};const mtmd_bitmap* ptr=bm;
 if(mtmd_tokenize(vision,cs,&txt,bm?&ptr:nullptr,bm?1:0))return 8;llama_memory_clear(llama_get_memory(ctx),true);llama_pos pos=0;
 if(mtmd_helper_eval_chunks(vision,ctx,cs,0,0,256,true,&pos))return 9;llama_synchronize(ctx);auto l=llama_get_logits_ith(ctx,-1);if(!l)return 10;
 output<<i<<','<<route<<','<<l[ta]<<','<<l[tb]<<','<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<','<<pos<<'\n';output.flush();mtmd_input_chunks_free(cs);if(bm)mtmd_bitmap_free(bm);
 }mtmd_free(vision);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
