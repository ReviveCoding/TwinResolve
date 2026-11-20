#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
struct Row { string id; vector<llama_token> t; };
int common(const vector<llama_token>&a,const vector<llama_token>&b){
    int n=0; while(n<int(min(a.size(),b.size())) && a[n]==b[n]) ++n; return n;
}
void add(llama_batch & b,llama_token token,int pos,int seq,bool need){
    const int i=b.n_tokens++; b.token[i]=token; b.pos[i]=pos; b.n_seq_id[i]=1; b.seq_id[i][0]=seq; b.logits[i]=need;
}
int main(int argc,char **argv){
    if(argc!=5) throw runtime_error("use model engine-dir prompt-tsv output-dir");
    ggml_backend_load_all_from_path(argv[2]); llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    auto m=llama_model_load_from_file(argv[1],mp); if(!m) return 2;
    auto cp=llama_context_default_params(); cp.n_ctx=2048;cp.n_batch=512;cp.n_ubatch=512;cp.n_seq_max=9;cp.kv_unified=true;cp.n_threads=3;cp.n_threads_batch=4;cp.embeddings=true;cp.pooling_type=LLAMA_POOLING_TYPE_LAST;
    auto ctx=llama_init_from_model(m,cp);if(!ctx)return 3;
    auto memory=llama_get_memory(ctx);auto vocab=llama_model_get_vocab(m);
    auto tok=[&](string s,bool special){
        vector<llama_token> res(512);int n=llama_tokenize(vocab,s.c_str(),s.size(),res.data(),res.size(),special,false);if(n<=0)throw runtime_error("tokenize");res.resize(n);return res;
    };
    auto dir=filesystem::path(argv[4]);filesystem::create_directories(dir);
    ofstream idfile(dir/"ids.txt"); for(char c: string("ABCD")){const auto t=tok(string(1,c),false);if(t.size()!=1)return 4;idfile<<t[0]<<" ";}idfile.close();
    vector<Row> rows;ifstream file(argv[3]);string line;
    while(getline(file,line)){int i=line.find('\t');if(i<0)continue;string id=line.substr(0,i);if(!filesystem::exists(dir/(id+".bin")))rows.push_back({id,tok(line.substr(i+1),true)});}
    sort(rows.begin(),rows.end(),[](auto&a,auto&b){return a.t<b.t;});
    auto batch=llama_batch_init(512,0,1);vector<llama_token> prev;int work_tokens=0;
    const int width=8,d=llama_model_n_embd_out(m);
    for(int g=0;g<int(rows.size());g+=width){
        int k=min(width,int(rows.size())-g);int prefix=int(rows[g].t.size())-1;
        for(int j=1;j<k;++j)prefix=min({prefix,common(rows[g].t,rows[g+j].t),int(rows[g+j].t.size())-1});
        vector<llama_token> cur(rows[g].t.begin(),rows[g].t.begin()+prefix);
        int keep=common(prev,cur);if(!llama_memory_seq_rm(memory,0,keep,-1))throw runtime_error("prune");
        batch.n_tokens=0;for(int i=keep;i<prefix;++i)add(batch,cur[i],i,0,true);
        if(batch.n_tokens && llama_decode(ctx,batch)) throw runtime_error("prefix decode");work_tokens+=batch.n_tokens;
        batch.n_tokens=0;
        for(int j=0;j<k;++j){
            llama_memory_seq_cp(memory,0,j+1,0,prefix);
            for(int i=prefix;i<int(rows[g+j].t.size());++i)add(batch,rows[g+j].t[i],i,j+1,true);
        }
        if(llama_decode(ctx,batch))throw runtime_error("suffix decode");work_tokens+=batch.n_tokens;
        for(int j=0;j<k;++j){
            float *v=llama_get_embeddings_seq(ctx,j+1);if(!v)throw runtime_error("no pooled output");
            auto path=dir/(rows[g+j].id+".bin");ofstream o(path.string()+".tmp",ios::binary);int n=rows[g+j].t.size()+1;
            o.write((char*)&n,sizeof(n));o.write((char*)v,d*sizeof(float));o.close();filesystem::rename(path.string()+".tmp",path);
            if(!llama_memory_seq_rm(memory,j+1,0,-1))throw runtime_error("reset branch");
        }prev=cur;cout<<"saved "<<g+k<<"/"<<rows.size()<<" evaluated tokens "<<work_tokens<<endl;
    }
    llama_batch_free(batch);llama_free(ctx);llama_model_free(m);llama_backend_free();
}
