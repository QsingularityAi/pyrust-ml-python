#pragma once
#include "array_ops.h"

// One invocation per row supplies feature broadcasting to verified kernels.
static void array_rows(const float*x,const float*y,const float*z,float*out,
                       unsigned n,unsigned d,unsigned op) {
    unsigned parts=partitions((size_t)n*d,n);
    void (^run)(size_t)=^(size_t shard){
        for(size_t i=n*shard/parts;i<n*(shard+1)/parts;i++){
            const float *row=x+i*d;
            float *dest=out+i*d;
            switch(op) {
                case 0: body_add(d,row,y,dest);break;
                case 1: body_sub(d,row,y,dest);break;
                case 2: body_mul(d,row,y,dest);break;
                case 3: body_div(d,row,y,dest);break;
                default: body_normalize(d,row,y,z,dest);
            }
        }
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
}

// Preserve the stage boundaries and f32 rounding of a fitted ML pipeline.
// The working set stays in two fixed-size thread-local tiles.
static inline __attribute__((always_inline)) int chain_tile(
    const float*x,const double*params,const float*components,double*out,
    unsigned n,unsigned d,unsigned k,unsigned mode) {
    float s[1024],p[1024];
    const double *scale=params+d,*center=scale+d,*w=center+d;
    const unsigned batch=1024/(d>k?d:k);
    const float limit=sqrt(3e38/d)/2;
    for(unsigned i=0;i<n;i+=batch) {
        unsigned rows=n-i<batch?n-i:batch;
        const float *v=x+i*d;
        if(mode&1) {
            if(!standardize(v,params,scale,s,rows,d,limit)) return 0;
            v=s;
        }
        if(mode&2) {
            if(!projection(v,components,center,p,rows,d,k,limit)) return 0;
            v=p;
        }
        if(!linear_predict(v,w,w[k],out+i,rows,k)) return 0;
    }
    return 1;
}

static int chain_rows(const float*x,const double*params,const float*c,double*out,
                      unsigned n,unsigned d,unsigned k,unsigned mode) {
    unsigned parts=partitions((size_t)n*d*k,n);
    int status[12], *ok=status;
    void (^run)(size_t)=^(size_t shard){
        size_t l=n*shard/parts,h=n*(shard+1)/parts;
        #define RUN(D) chain_tile(x+l*d,params,c,out+l,h-l,D,k,mode)
        switch(d){
            case 4: ok[shard]=RUN(4);break;
            case 8: ok[shard]=RUN(8);break;
            case 16: ok[shard]=RUN(16);break;
            case 32: ok[shard]=RUN(32);break;
            case 64: ok[shard]=RUN(64);break;
            case 128: ok[shard]=RUN(128);break;
            case 256: ok[shard]=RUN(256);break;
            default: ok[shard]=RUN(d);
        }
        #undef RUN
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    for(unsigned j=0;j<parts;j++) if(!ok[j]) return 0;
    return 1;
}
