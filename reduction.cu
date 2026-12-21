#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <cmath>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ std::cerr << "CUDA error: " << cudaGetErrorString(e) << " at line " << __LINE__ << '\n'; return 1; } } while(0)

__global__ void reduce_global(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    unsigned int tid=threadIdx.x;
    unsigned int i=blockIdx.x*(blockDim.x*2)+threadIdx.x;
    float sum=0.0f;
    if(i<n) sum=in[i];
    if(i+blockDim.x<n) sum+=in[i+blockDim.x];
    s[tid]=sum;
    __syncthreads();
    for(unsigned int stride=blockDim.x/2; stride>0; stride>>=1){
        if(tid<stride) s[tid]+=s[tid+stride];
        __syncthreads();
    }
    if(tid==0) partial[blockIdx.x]=s[0];
}

__global__ void reduce_warp(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    unsigned int tid=threadIdx.x;
    unsigned int i=blockIdx.x*(blockDim.x*2)+tid;
    float v=(i<n?in[i]:0.0f)+(i+blockDim.x<n?in[i+blockDim.x]:0.0f);
    s[tid]=v;
    __syncthreads();
    for(unsigned int stride=blockDim.x/2; stride>32; stride>>=1){
        if(tid<stride) s[tid]+=s[tid+stride];
        __syncthreads();
    }
    if(tid<32){
        float x=s[tid];
        for(int offset=16; offset>0; offset>>=1) x+=__shfl_down_sync(0xffffffff, x, offset);
        if(tid==0) partial[blockIdx.x]=x;
    }
}

float run_reduction(const float* d_in, int n, bool warp, float& ms) {
    const int threads=256;
    int blocks=(n+threads*2-1)/(threads*2);
    float *d_a=nullptr,*d_b=nullptr;
    cudaMalloc(&d_a, blocks*sizeof(float));
    cudaMalloc(&d_b, blocks*sizeof(float));
    cudaEvent_t start,stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    const float* current=d_in;
    int count=n;
    float* output=d_a;
    while(count>1){
        int grid=(count+threads*2-1)/(threads*2);
        if(warp) reduce_warp<<<grid,threads,threads*sizeof(float)>>>(current,output,count);
        else reduce_global<<<grid,threads,threads*sizeof(float)>>>(current,output,count);
        cudaDeviceSynchronize();
        count=grid; current=output; output=(output==d_a?d_b:d_a);
    }
    cudaEventRecord(stop); cudaEventSynchronize(stop); cudaEventElapsedTime(&ms,start,stop);
    float result=0; cudaMemcpy(&result,current,sizeof(float),cudaMemcpyDeviceToHost);
    cudaEventDestroy(start); cudaEventDestroy(stop); cudaFree(d_a); cudaFree(d_b);
    return result;
}

int main(int argc,char** argv){
    int n=(argc>1?std::atoi(argv[1]):1<<22);
    if(n<1){std::cerr<<"N must be positive\n";return 1;}
    int device=0; cudaDeviceProp prop{};
    CHECK(cudaGetDevice(&device)); CHECK(cudaGetDeviceProperties(&prop,device));
    std::vector<float> h(n,1.0f);
    float *d=nullptr; CHECK(cudaMalloc(&d,n*sizeof(float)));
    CHECK(cudaMemcpy(d,h.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    float t1=0,t2=0;
    float a=run_reduction(d,n,false,t1);
    float b=run_reduction(d,n,true,t2);
    double expected=static_cast<double>(n);
    std::cout<<"GPU: "<<prop.name<<"\nElements: "<<n<<"\n";
    std::cout<<"Shared-memory reduction: "<<a<<" ("<<t1<<" ms)\n";
    std::cout<<"Warp-shuffle reduction:  "<<b<<" ("<<t2<<" ms)\n";
    std::cout<<"Expected: "<<expected<<"\n";
    std::cout<<"Validation: "<<((std::fabs(a-expected)<1e-3*n && std::fabs(b-expected)<1e-3*n)?"PASS":"CHECK")<<"\n";
    cudaFree(d);
    return 0;
}
