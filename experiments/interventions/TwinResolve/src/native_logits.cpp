#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
extern "C" {
void ggml_cpu_init();
void quantize_row_q8_K(const float*, void*, int64_t);
void ggml_vec_dot_q6_K_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
}
int main(int argc,char** argv){
 if(argc!=8)return 2;ggml_cpu_init();
 const size_t dim=std::stoull(argv[2]),base=std::stoull(argv[3]),stride=std::stoull(argv[4]),n=std::stoull(argv[5]);
 const size_t nrows=std::stoull(argv[6]);
 std::ifstream H(argv[1],std::ios::binary),W(argv[7],std::ios::binary);
 std::vector<float> input(dim);std::vector<uint8_t> packed((dim/256)*292),weights(stride*nrows);
 if(!H||!W)return 3;
 W.seekg(base);W.read((char*)weights.data(),weights.size());
 if(!W)return 4;
 for(size_t i=0;i<n;i++){
  if(!H.read((char*)input.data(),sizeof(float)*dim))return 5;
  quantize_row_q8_K(input.data(),packed.data(),dim);
  for(size_t j=0;j<nrows;j++){
   float s;ggml_vec_dot_q6_K_q8_K(dim,&s,0,weights.data()+stride*j,0,packed.data(),0,1);
   if(std::fwrite(&s,sizeof(float),1,stdout)!=1)return 6;
  }
 }
 return 0;
}
