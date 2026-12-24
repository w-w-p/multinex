// Single-worker TensorRT 8.5 backend for the Lijing V26.2 Lab engine ABI.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdio>
using namespace nvinfer1;
using U8 = unsigned char;
constexpr int pixels=1920*1080;
constexpr int bytes=2*pixels;
struct Logger final: ILogger {
    void log(Severity s,const char *m) noexcept override {
        if (s<=Severity::kERROR) std::fprintf(stderr,"TensorRT: %s\n",m);
    }
} logger;
static thread_local std::string error;
static void check(cudaError_t code){
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Block {
    void* ptr=nullptr;
    Block()=default;
    Block(const Block&)=delete;
    ~Block(){ if(ptr) cudaFree(ptr); }
    void alloc(size_t n){check(cudaMalloc(&ptr,n));}
    template<class T> T *as(){return static_cast<T*>(ptr);}
};
struct Stream {
    cudaStream_t s{};
    Stream(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(s);}
};
__host__ __device__ inline float clip(float x,float m=255.f){return fminf(m,fmaxf(0.f,x));}
__device__ inline float ramp(float x){x=clip(x,1);return x*x*(3-2*x);}
__host__ __device__ inline float yval(float3 c){return .299f*c.x+.587f*c.y+.114f*c.z;}
__host__ __device__ inline float3 rgb(const U8 *p,int x,int y){
    const U8* row=p+y*3840;
    int k=x>>1;
    int j=(x&1)? k+(k<959):k-(k>0);
    float u=(3*row[k*4+1]+row[j*4+1])*.25f-128;
    float v=(3*row[k*4+3]+row[j*4+3])*.25f-128;
    float a=row[2*x];
    return make_float3(clip(a+1.402f*v),clip(a-.344136f*u-.714136f*v),clip(a+1.772f*u));
}
template<int S>
__host__ __device__ inline float3 readRGB(const U8 *p,int x,int y){
    if(S==1) return rgb(p,x,y);
    float3 a=make_float3(0,0,0);
    for(int j=0;j<S;j++) for(int i=0;i<S;i++){
        auto c=rgb(p,x*S+i,y*S+j);
        a.x+=c.x; a.y+=c.y; a.z+=c.z;
    }
    return make_float3(a.x/(S*S),a.y/(S*S),a.z/(S*S));
}
struct Light {float3 gain;float median;};
template<int S> Light measure(const U8* p){
    float s[3]={};
    std::vector<float> y;
    y.reserve(32400);
    for(int j=0;j<1080/S;j+=8)for(int i=0;i<1920/S;i+=8){
        auto c=readRGB<S>(p,i,j);
        y.push_back(yval(c));
        s[0]+=fminf(c.x,86);s[1]+=fminf(c.y,86);s[2]+=fminf(c.z,86);
    }
    for(float& v:s) v=std::max(.48f,std::min(1.65f,22.f/std::max(1.f,v/y.size())));
    auto mid=y.begin()+y.size()/2;
    std::nth_element(y.begin(),mid,y.end());
    float med=y.size()%2 ? *mid : .5f*(*mid+*std::max_element(y.begin(),mid));
    return {make_float3(s[0],s[1],s[2]),med};
}
template<int S> __global__ void pack(const U8* raw,float* input,int plane,float3 gain){
    int i=blockIdx.x*blockDim.x+threadIdx.x, f=blockIdx.y;
    if(i>=plane)return;
    int w=1920/S;
    auto c=readRGB<S>(raw+bytes*f,i%w,min(i/w,1080/S-1));
    input[(3*f)*plane+i]=c.x*gain.x/255;
    input[(3*f+1)*plane+i]=c.y*gain.y/255;
    input[(3*f+2)*plane+i]=c.z*gain.z/255;
}
__device__ inline float3 triplet(const float* p,int i,int n,float3 g){
    return make_float3(clip(p[i]*255/g.x),clip(p[i+n]*255/g.y),clip(p[i+n*2]*255/g.z));
}
__device__ inline float3 rawtriplet(const float* p,int i,int n,Light l){
    return triplet(p+n*12,i,n,l.gain);
}
__device__ inline float3 net(const float* p,int i,int n){
    return triplet(p,i,n,make_float3(1,1,1));
}
__device__ inline int reflect(int j,int n){return j<0?-j:(j>=n?2*n-2-j:j);}
__constant__ float4 gauss[13];
__constant__ float g9[9];
__device__ inline float4 add(float4 a,float4 b,float4 w){
    return make_float4(a.x+w.x*b.x,a.y+w.y*b.y,a.z+w.z*b.z,a.w+w.w*b.w);
}
__global__ void source(const float* x,const float* merge,Light l,float4* dst,int n,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    float3 c=triplet(merge,i,n,l.gain);
    float y=yval(c);
    dst[i]=make_float4(c.x-y,c.z-y,y,yval(rawtriplet(x,i,n,l)));
}
template<bool vertical,int radius,int mode>
__global__ void smooth(const float4* in,float4* out,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    float4 a=make_float4(0,0,0,0);
    #pragma unroll
    for(int k=-radius;k<=radius;k++){
        int j=vertical?reflect(y+k,h)*w+x:y*w+reflect(x+k,w);
        float4 t;
        if(mode==0)t=gauss[k+6];
        if(mode==1)t=make_float4(abs(k)<=4?g9[k+4]:0,abs(k)<=1?1.f/3:0,1.f/17,0);
        if(mode==2)t=make_float4(1.f/17,0,0,0);
        if(mode==3)t=make_float4(1.f/7,0,0,0);
        a=add(a,in[j],t);
    }
    out[i]=a;
}
__global__ void chromaMean(const float4* a,float3* avg,int w,int h){
    __shared__ float2 s[256];
    int t=threadIdx.x;
    float2 b=make_float2(0,0);
    int cols=w/8,N=cols*(h/8);
    for(int j=t;j<N;j+=256){
        float4 c=a[(j/cols*w+j%cols)*8];
        b.x+=c.x;b.y+=c.y;
    }
    s[t]=b;
    __syncthreads();
    for(int k=128;k;k/=2){
        if(t<k){s[t].x+=s[t+k].x;s[t].y+=s[t+k].y;}
        __syncthreads();
    }
    if(!t){
        float a0=s[0].x/N,b0=s[0].y/N;
        *avg=make_float3(a0,-(.299f*a0+.114f*b0)/.587f,b0);
    }
}
__device__ inline float bias(float x){return .65f*fminf(6.f,fmaxf(-6.f,x));}
__global__ void tone(const float* pred,const float* merge,const float* x,const float4* s,
                     const float3* avg,float4* out,float4* bands,Light l,int n,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    auto p=net(pred,i,n);
    float y=yval(triplet(merge,i,n,l.gain));
    auto v=s[i]; float z=.55f*v.z+.45f*y;
    float m=z+.52f*z*(255-z)/(z+42);
    float amount=.7f*ramp((l.median-25)/17);
    float sat=1+45/(z+35);
    float green=-(.299f*v.x+.114f*v.y)/.587f;
    p.x+=(m+(v.x-bias(avg->x))*sat-p.x)*amount;
    p.y+=(m+(green-bias(avg->y))*sat-p.y)*amount;
    p.z+=(m+(v.y-bias(avg->z))*sat-p.z)*amount;
    float light=fmaxf(v.w,.86f*yval(rawtriplet(x,i,n,l)));
    out[i]=make_float4(p.x,p.y,p.z,fmaxf(ramp((light-106)/96),ramp((l.median-57)/25)));
    bands[i]=make_float4(yval(p),y,y,0);
}
__global__ void evidence(const float4* local,const float4* coarse,float4* response,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    auto c=local[i];
    response[i]=make_float4((c.x-coarse[i].x)*(c.y-c.z),0,0,0);
}
__device__ inline uchar3 bgr(float3 c){
    return make_uchar3((U8)(clip(c.z)+.5f),(U8)(clip(c.y)+.5f),(U8)(clip(c.x)+.5f));
}
__global__ void compose(const float* x,const float* pred,Light l,const float4* toned,
                        const float4* local,const float4* response,uchar3* result,
                        int w,int n,int size,bool direct){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    auto c=rawtriplet(x,i,n,l);
    float3 p;
    if(direct)p=net(pred,i,n);
    else if(l.median>=82)p=c;
    else{
        auto a=toned[i];
        float diff=yval(make_float3(a.x,a.y,a.z))-local[i].x;
        float inc=ramp((response[i].x-.7f)/9)*fminf(8.f,fmaxf(-8.f,.53f*diff));
        p=make_float3((a.x+inc)*(1-a.w)+c.x*a.w,(a.y+inc)*(1-a.w)+c.y*a.w,(a.z+inc)*(1-a.w)+c.z*a.w);
    }
    int j=i+(i/w)*w;
    result[j]=bgr(c); result[j+w]=bgr(p);
}
static void initFilters(){
    float4 gaussian[13]={};
    float weights[9]={};
    auto gen=[](int r,float sigma,auto set){
        float sum=0;
        for(int i=-r;i<=r;i++)sum+=expf(-i*i/(2*sigma*sigma));
        for(int i=-r;i<=r;i++)set(i,expf(-i*i/(2*sigma*sigma))/sum);
    };
    gen(5,2,[&](int k,float v){gaussian[k+6].x=gaussian[k+6].y=v;});
    gen(2,.85,[&](int k,float v){gaussian[k+6].z=v;});
    gen(6,2,[&](int k,float v){gaussian[k+6].w=v;});
    gen(4,1.45,[&](int k,float v){weights[k+4]=v;});
    check(cudaMemcpyToSymbol(gauss,gaussian,sizeof(gaussian)));
    check(cudaMemcpyToSymbol(g9,weights,sizeof(weights)));
}

struct Session {
    std::unique_ptr<IRuntime> rt;
    std::unique_ptr<ICudaEngine> eng;
    std::unique_ptr<IExecutionContext> ctx;
    Stream stream;
    Block io[4],raw,a,b,c,d,e,average,result;
    void* bindings[4];
    int w,h,n,size;
    explicit Session(const char* path,int width):w(width),h(w*9/16),n(w*((h+31)/32*32)),size(w*h){
        if(w!=640&&w!=1920)throw std::runtime_error("Unknown width");
        std::ifstream in(path,std::ios::binary);
        if(!in)throw std::runtime_error("Missing engine");
        std::vector<char> model((std::istreambuf_iterator<char>(in)),{});
        rt.reset(createInferRuntime(logger));
        if(!rt)throw std::runtime_error("Runtime init");
        eng.reset(rt->deserializeCudaEngine(model.data(),model.size()));
        if(!eng||eng->getNbBindings()!=4)throw std::runtime_error("Invalid TensorRT engine");
        const char *names[]={"frames","output","merged","support"};
        int channels[]={15,3,3,1};
        for(int i=0;i<4;i++){
            int j=eng->getBindingIndex(names[i]);
            if(j<0||eng->getBindingDataType(j)!=DataType::kFLOAT||eng->bindingIsInput(j)!=(i==0))
                throw std::runtime_error("Unexpected bindings");
            auto s=eng->getBindingDimensions(j);
            if(s.nbDims!=4||s.d[0]!=1||s.d[1]!=channels[i]||s.d[2]!=n/w||s.d[3]!=w)
                throw std::runtime_error("Unexpected tensor size");
            io[i].alloc(n*channels[i]*sizeof(float));
            bindings[j]=io[i].ptr;
        }
        ctx.reset(eng->createExecutionContext());
        if(!ctx) throw std::runtime_error("Context init");
        raw.alloc(5*bytes);result.alloc(6*size);average.alloc(sizeof(float3));
        for(auto block:{&a,&b,&c,&d,&e})block->alloc(size*sizeof(float4));
        initFilters();
    }
    template<int radius,int mode> void filter(float4* input,float4* tmp,float4* output){
        int blocks=(size+255)/256;
        smooth<false,radius,mode><<<blocks,256,0,stream.s>>>(input,tmp,w,h);
        smooth<true,radius,mode><<<blocks,256,0,stream.s>>>(tmp,output,w,h);
    }
    float run(const U8* const* frames,U8* pair,bool direct){
        cudaStream_t s=stream.s;
        for(int k=0;k<5;k++)
            check(cudaMemcpyAsync(raw.as<U8>()+k*bytes,frames[k],bytes,cudaMemcpyHostToDevice,s));
        float* x=io[0].as<float>();
        auto l=w==640?measure<3>(frames[4]):measure<1>(frames[4]);
        dim3 grid((n+255)/256,5);
        if(w==640)pack<3><<<grid,256,0,s>>>(raw.as<U8>(),x,n,l.gain);
        else pack<1><<<grid,256,0,s>>>(raw.as<U8>(),x,n,l.gain);
        check(cudaGetLastError());
        if(!ctx->enqueueV2(bindings,s,nullptr))throw std::runtime_error("TensorRT enqueue failed");
        auto pred=io[1].as<float>(),merged=io[2].as<float>();
        auto A=a.as<float4>(),B=b.as<float4>(),C=c.as<float4>(),D=d.as<float4>(),E=e.as<float4>();
        int grid1=(size+255)/256;
        if(!direct&&l.median<82){
            source<<<grid1,256,0,s>>>(x,merged,l,A,n,size);
            filter<6,0>(A,B,A);
            chromaMean<<<1,256,0,s>>>(A,average.as<float3>(),w,h);
            tone<<<grid1,256,0,s>>>(pred,merged,x,A,average.as<float3>(),D,C,l,n,size);
            filter<8,1>(C,B,C);
            filter<8,2>(C,B,A);
            evidence<<<grid1,256,0,s>>>(C,A,E,size);
            filter<3,3>(E,B,E);
        }
        compose<<<grid1,256,0,s>>>(x,pred,l,D,C,E,result.as<uchar3>(),w,n,size,direct);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(pair,result.ptr,6*size,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        return l.median;
    }
};
extern "C" const char* live_error(){return error.c_str();}
extern "C" void* live_open(const char* path,int width){
    try{return new Session(path,width);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
extern "C" void live_close(Session* p){delete p;}
extern "C" float live_run(Session* p,const U8* const* frames,U8* pair,int direct){
    try{return p->run(frames,pair,direct!=0);}
    catch(const std::exception& e){error=e.what();return -1;}
}
