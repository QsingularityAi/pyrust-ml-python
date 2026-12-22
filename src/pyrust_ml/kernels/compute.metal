#include <metal_stdlib>
using namespace metal;
struct Params { uint n,d,m,k,block,mode,a,b; };
#define KERNEL(name,Y,Z,O) kernel void name(constant Params &p [[buffer(0)]], \
    device const float *x [[buffer(1)]], device const Y *y [[buffer(2)]], \
    device const Z *z [[buffer(3)]], device O *out [[buffer(4)]], \
    uint i [[thread_position_in_grid]])

// Keep the CPU's four accumulators, reduction order and scalar tail.
inline float squared(device const float *a,device const float *b,uint d) {
    float4 s=0;
    uint j=0;
    for (; j+4<=d; j+=4) {
        float4 t=float4(a[j],a[j+1],a[j+2],a[j+3])-float4(b[j],b[j+1],b[j+2],b[j+3]);
        s=fma(t,t,s);
    }
    float r=(s.x+s.y)+(s.z+s.w);
    for (; j<d; j++) {float t=a[j]-b[j]; r=fma(t,t,r);}
    return r;
}
// Vector loads are aligned only when the entire row is a multiple of four.
template<uint WIDTH>
inline float vector_distance(device const float4 *a, device const float4 *b) {
    float4 total=0;
    for(uint j=0;j<WIDTH;j++){
        float4 delta=a[j]-b[j];
        total=fma(delta,delta,total);
    }
    return (total.x+total.y)+(total.z+total.w);
}
// Reuse one row across a panel of eight centers, preserving reduction order.
template<uint D>
inline uint closest8(device const float4 *row, constant float4 *centers) {
    float4 values[D];
    for(uint j=0;j<D;j++) values[j]=row[j];
    float best=INFINITY;
    uint id=0;
    for(uint c=0;c<8;c++) {
        float4 sum=0;
        for(uint j=0;j<D;j++) {
            float4 delta=values[j]-centers[c*D+j];
            sum=fma(delta,delta,sum);
        }
        float distance=(sum.x+sum.y)+(sum.z+sum.w);
        if(distance<best){best=distance;id=c;}
    }
    return id;
}

// The small center panel is uniform across every thread in a dispatch.
kernel void nearest8(constant Params &p [[buffer(0)]],
                     device const float4 *x [[buffer(1)]],
                     constant float4 *centers [[buffer(2)]],
                     device uint *out [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    out[i]=p.d==8?closest8<2>(x+i*2,centers):closest8<4>(x+i*4,centers);
}

KERNEL(nearest, float, uint, uint) {
    float best=INFINITY; uint id=0;
    for(uint c=0;c<p.m;c++) {
        device const float *a=x+i*p.d,*b=y+c*p.d;
        float v;
        if(p.d==16) v=vector_distance<4>((device const float4*)a,(device const float4*)b);
        else if(p.d==8) v=vector_distance<2>((device const float4*)a,(device const float4*)b);
        else v=squared(a,b,p.d);
        if(v<best){best=v; id=c;}
    }
    if(p.mode) out[i]=id;
    else ((device uint2*)out)[i]=uint2(id,as_type<uint>(best));
}
KERNEL(graph, float, uint, uint) {
    uint row=i/p.m,start=(i%p.m)*32,mask=0;
    for(uint j=start;j<min(p.n,start+32);j++)
        if(squared(x+row*p.d,x+j*p.d,p.d)<=y[0]) mask|=1u<<(j-start);
    out[i]=mask;
}
KERNEL(pairwise, uint, uint, float) {
    out[i]=squared(x+(i/p.n)*p.d,x+(i%p.n)*p.d,p.d);
}
KERNEL(transpose_rows, uint, uint, float) {
    out[i]=x[(i%p.n)*p.d+i/p.n];
}
// Each lane ranks a stripe. Adjacent lanes read adjacent training values.
KERNEL(rank_stripe, float, uint, uint2) {
    uint row=i/p.block,lane=i%p.block;
    float best[16]; uint idx[16];
    for(uint t=0;t<p.k;t++){best[t]=INFINITY;idx[t]=0xffffffffu;}
    for(uint c=lane;c<p.m;c+=p.block){
        float4 s=0; uint j=0;
        if(p.d==8 || p.d==16){
            for(;j<p.d;j+=4){
                float4 a=((device const float4*)x)[(row*p.d+j)/4];
                float4 b=float4(y[j*p.m+c],y[(j+1)*p.m+c],y[(j+2)*p.m+c],y[(j+3)*p.m+c]);
                float4 delta=a-b;
                s+=delta*delta;
            }
        }
        for(;j+4<=p.d;j+=4){
            for(uint h=0;h<4;h++){
                float a=x[row*p.d+j+h]-y[(j+h)*p.m+c]; s[h]+=a*a;
            }
        }
        float v=(s.x+s.y)+(s.z+s.w);
        for(;j<p.d;j++){float a=x[row*p.d+j]-y[j*p.m+c];v+=a*a;}
        if(v>=best[p.k-1]) continue;
        uint h=p.k-1;
        while(h && v<best[h-1]){best[h]=best[h-1];idx[h]=idx[h-1];h--;}
        best[h]=v;idx[h]=c;
    }
    for(uint t=0;t<p.k;t++) out[i*p.k+t]=uint2(as_type<uint>(best[t]),idx[t]);
}
KERNEL(binning, float, uint, uchar) {
    uint a=0,b=127,offset=(i%p.d)*127;
    while(a<b){uint j=(a+b)/2;if(x[i]<=y[offset+j]) b=j;else a=j+1;}
    out[i]=uchar(a);
}
// Return leaf indices so host-side aggregation keeps the original doubles.
KERNEL(traverse, float4, uint, uint) {
    uint t=i/p.n,h=z[t],end=z[t+1];
    for(uint level=0;level<=32 && h<end;level++){
        float4 node=y[h];
        if(node.x==-1){out[i]=h;return;}
        if(!(node.x>=0 && node.x<p.d))break;
        float next=x[(i%p.n)*p.d+uint(node.x)]>node.y ? node.w : node.z;
        if(!(next>=1 && next<end-z[t]))break;
        h=z[t]+uint(next);
    }
    out[i]=0xffffffffu;
}

// Two-float arithmetic for centered statistics and solver margins.
// Keep roundoff from the high product with an explicit fused residual.
inline float2 plus2(float2 a,float2 b) {
    float h=a.x+b.x,v=h-a.x;
    float e=((a.x-(h-v))+(b.x-v))+(a.y+b.y);
    float r=h+e;
    return float2(r,e-(r-h));
}
inline float2 mul2(float2 a,float2 b) {
    float h=a.x*b.x;
    float e=fma(a.x,b.x,-h)+(a.x*b.y+a.y*b.x);
    return plus2(float2(h,0),float2(e,0));
}
inline float2 diff2(float a,float2 b) {return plus2(float2(a,0),-b);}

// Modes: covariance, diagonal scatter, grouped sum.
KERNEL(partials, float2, uint, float2) {
    uint group=i/p.m,h=i%p.m,j=h%p.d,c=h/p.d;
    float2 sum=0;
    for(uint r=group*p.block;r<min(p.n,(group+1)*p.block);r++){
        if(p.mode>=2 && z[r]!=c) continue;
        float v=x[r*p.d+j];
        if(p.mode==2){sum=plus2(sum,float2(v,0));continue;}
        float2 a=diff2(v,y[j]);
        float2 b=p.mode==0?diff2(x[r*p.d+c],y[c]):a;
        sum=plus2(sum,mul2(a,b));
    }
    out[i]=sum;
}
// Fixed-width rows allow unrolling without reordering the high/low sums.
template<uint D>
inline float2 affine_row(device const float* row,device const float2* weights,
                         float2 value,uint width) {
    for(uint j=0;j<(D?D:width);j++)
        value=plus2(value,mul2(float2(row[j],0),weights[j]));
    return value;
}
KERNEL(affine, float2, float2, float2) {
    uint c=i%p.m,r=i/p.m;
    #define AFFINE(D) affine_row<D>(x+r*p.d,y+c*p.d,z[c],p.d)
    switch(p.d){
        case 8: out[i]=AFFINE(8); break;
        case 16: out[i]=AFFINE(16); break;
        default: out[i]=AFFINE(0);
    }
    #undef AFFINE
}
// Skip the score readback and float64 conversion when only labels are needed.
KERNEL(binary_label, float2, float2, uchar) {
    float2 v;
    #define MARGIN(D) affine_row<D>(x+i*p.d,y,z[0],p.d)
    switch(p.d){
        case 8: v=MARGIN(8);break;
        case 16: v=MARGIN(16);break;
        default: v=MARGIN(0);
    }
    #undef MARGIN
    out[i]=all(isfinite(v)) ? uchar(v.x > -v.y) : uchar(2);
}
KERNEL(gaussian, float2, float2, float2) {
    uint c=i%p.m,r=i/p.m;
    float2 v=z[c];
    for(uint j=0;j<p.d;j++){
        uint h=c*p.d+j;
        float2 a=diff2(x[r*p.d+j],y[h]);
        v=plus2(v,-mul2(mul2(a,a),y[h+p.m*p.d]));
    }
    out[i]=v;
}
KERNEL(normalize, float2, float2, float) {
    uint j=i%p.d;
    out[i]=mul2(diff2(x[i],y[j]),z[j]).x;
}
KERNEL(project, float2, float, float) {
    uint r=i/p.m,c=i%p.m,j=0;
    float4 sums=0;
    for(;j+4<=p.d;j+=4)
        for(uint h=0;h<4;h++)
            sums[h]+=diff2(x[r*p.d+j+h],y[j+h]).x*z[c*p.d+j+h];
    float v=(sums.x+sums.y)+(sums.z+sums.w);
    for(;j<p.d;j++)v+=diff2(x[r*p.d+j],y[j]).x*z[c*p.d+j];
    out[i]=v;
}

// Large-k path. Bound the temporary distance slab on the host.
KERNEL(distance_slab, float, uint, float) {
    out[i]=squared(x+(i/p.m)*p.d,y+(i%p.m)*p.d,p.d);
}

// One aligned four-by-four tile per thread, including vector stores.
KERNEL(transpose_tile, uint, uint, float4) {
    uint rows=p.n/4,r=i%rows,j=i/rows, stride=p.d/4;
    device const float4 *a=((device const float4*)x)+4*r*stride+j;
    float4x4 tile=transpose(float4x4(a[0],a[stride],a[2*stride],a[3*stride]));
    for(uint c=0;c<4;c++) out[(4*j+c)*rows+r]=tile[c];
}

// Adjacent lanes store adjacent rows. Load four columns per lane.
KERNEL(transpose4, uint, uint, float) {
    uint r=i%p.n,j=4*(i/p.n);
    float4 row=((device const float4*)x)[r*(p.d/4)+j/4];
    for (uint h=0;h<4;h++) out[(j+h)*p.n+r]=row[h];
}

// One thread per sample, with packed fitted float32 parameters. Keep close
// decisions for the CPU's double precision tiebreaker.
template<uint D,uint K>
inline uint best_class(device const float *row, device const float *y, uint width, uint classes) {
    const uint d=D?D:width, k=K?K:classes;
    float best=-INFINITY,second=-INFINITY;
    uint id=0;
    for(uint c=0;c<k;c++){
        float2 s=float2(y[c],0);
        for(uint j=0;j<d;j++) {
            uint h=k+c*d+j;
            float2 a=diff2(row[j],float2(y[h],0));
            s=plus2(s,-mul2(mul2(a,a),float2(y[h+k*d],0)));
        }
        if(!isfinite(s.x))return 0xffffffffu;
        if(s.x>best){second=best;best=s.x;id=c;}
        else second=max(second,s.x);
    }
    float bound=2.e-6f*(1.f+abs(best)+abs(y[id]));
    return (k>1 && best-second<=bound)?0xffffffffu:id;
}

KERNEL(winner, float, uint, uint) {
    device const float *row=x+i*p.d;
    if(p.m==2 && p.d==8) out[i]=best_class<8,2>(row,y,p.d,p.m);
    else if(p.m==2 && p.d==16) out[i]=best_class<16,2>(row,y,p.d,p.m);
    else out[i]=best_class<0,0>(row,y,p.d,p.m);
}

// Each group covers four products for one column and a contiguous tile
// of rows. Only the lower triangle is consumed by the CPU solvers.
KERNEL(scatter4, float2, uint, float2) {
    uint block=i/p.m, h=i%p.m, j=(h%(p.d/4))*4, c=h/(p.d/4);
    if(j>c){
        for(uint a=0;a<4;a++)out[i*4+a]=0;
        return;
    }
    float2 t[4]={};
    for(uint r=block*p.block;r<min((block+1)*p.block,p.n);r++){
        float2 b=diff2(x[r*p.d+c],y[c]);
        float4 f=((device const float4*)x)[(r*p.d+j)/4];
        for(uint a=0;a<4;a++)t[a]=plus2(t[a],mul2(b,diff2(f[a],y[j+a])));
    }
    for(uint a=0;a<4;a++)out[i*4+a]=t[a];
}

// Compact designs can reuse every row's lower triangle across Newton steps.
KERNEL(products, uint2, uint, float2) {
    uint r=i/p.m;
    uint2 cols=y[i%p.m];
    float a=x[r*p.d+cols.x], b=x[r*p.d+cols.y], h=a*b;
    out[i]=float2(h,fma(a,b,-h));
}

// Compute local Gaussian statistics about a nearby point instead of zero.
// The final merge uses double precision and the between-block correction.
KERNEL(group_moments, uint, uint, float4) {
    uint group=i/p.m,h=i%p.m,j=h%p.d,c=h/p.d;
    float2 s=0,v=0;
    float anchor=0;
    uint count=0;
    for(uint r=group*p.block;r<min(p.n,(group+1)*p.block);r++){
        if(z[r]!=c) continue;
        float f=x[r*p.d+j];
        if(!count) anchor=f;
        count++;
        float2 a=diff2(f,float2(anchor,0));
        s=plus2(s,a);
        v=plus2(v,mul2(a,a));
    }
    out[i*2]=float4(s,v);
    out[i*2+1]=float4(anchor,float(count),0,0);
}

// Well-scaled columns: preserve product and addition roundoff separately,
// then apply the mean correction in double precision on the host.
KERNEL(cross4, uint, uint, float2) {
    uint block=i/p.m,h=i%p.m,j=h%(p.d/4),c=p.mode?j*4:h/(p.d/4);
    float4 sum=0,low=0;
    if(j*4<=c){
        for(uint r=block*p.block;r<min((block+1)*p.block,p.n);r++){
            float4 a=((device const float4*)x)[r*(p.d/4)+j];
            float4 b=p.mode?a:float4(x[r*p.d+c]);
            float4 prod=a*b, t=sum+prod, u=t-sum;
            low+=((sum-(t-u))+(prod-u))+fma(a,b,-prod);
            sum=t;
        }
    }
    for(uint h=0;h<4;h++)out[i*4+h]=float2(sum[h],low[h]);
}

// Reuse the centered row across both principal components without changing
// the CPU's four-lane summation order.
template<uint D>
inline float2 project_two(device const float4 *x,device const float2 *y,
                          device const float4 *z,uint width) {
    uint d=D?D:width;
    float4 a=0,b=0;
    for(uint j=0;j<d;j+=4) {
        float4 row=x[j/4];
        float4 v;
        for(uint t=0;t<4;t++)v[t]=diff2(row[t],y[j+t]).x;
        a+=v*z[j/4];
        b+=v*z[(d+j)/4];
    }
    return float2((a.x+a.y)+(a.z+a.w),(b.x+b.y)+(b.z+b.w));
}
KERNEL(project_pair, float2, float, float2) {
    device const float4 *row=(device const float4*)(x+i*p.d);
    device const float4 *weights=(device const float4*)z;
    switch(p.d) {
        case 8: out[i]=project_two<8>(row,y,weights,p.d);break;
        case 16: out[i]=project_two<16>(row,y,weights,p.d);break;
        default: out[i]=project_two<0>(row,y,weights,p.d);
    }
}
KERNEL(normalize4, float2, float2, float4) {
    uint j=(4*i)%p.d;
    float4 row=((device const float4*)x)[i], result;
    for(uint h=0;h<4;h++)
        result[h]=mul2(diff2(row[h],y[j+h]),z[j+h]).x;
    out[i]=result;
}

// Row broadcasting for the PyRust array frontend.
KERNEL(array_binary, float, float, float) {
    uint j=i%p.m;
    switch(p.mode) {
        case 0: out[i]=x[i]+y[j]; break;
        case 1: out[i]=x[i]-y[j]; break;
        case 2: out[i]=x[i]*y[j]; break;
        case 3: out[i]=x[i]/y[j]; break;
        default: out[i]=(x[i]-y[j])/z[j]; break;
    }
}

// One command covers optional scaling, optional PCA and a linear score.
// Coefficients are immutable high/low pairs. Keep the projection's f32 order.
template<uint D>
inline float2 score_chain(device const float *x,device const float2 *y,
                         device const float *z,uint width,uint k,uint mode) {
    uint d=D?D:width;
    float2 score=y[3*d+k];
    for(uint c=0;c<k;c++){
        float value;
        if(mode&2) {
            float4 sum=0;
            uint j=0;
            for(;j+4<=d;j+=4) {
                for(uint h=0;h<4;h++) {
                    uint t=j+h;
                    float v=(mode&1)?mul2(diff2(x[t],y[t]),y[d+t]).x:x[t];
                    sum[h]+=diff2(v,y[2*d+t]).x*z[c*d+t];
                }
            }
            value=(sum.x+sum.y)+(sum.z+sum.w);
            for(;j<d;j++){
                float v=(mode&1)?mul2(diff2(x[j],y[j]),y[d+j]).x:x[j];
                value+=diff2(v,y[2*d+j]).x*z[c*d+j];
            }
        } else value=(mode&1)?mul2(diff2(x[c],y[c]),y[d+c]).x:x[c];
        score=plus2(score,mul2(float2(value,0),y[3*d+c]));
    }
    return score;
}
KERNEL(array_chain, float2, float, float2) {
    device const float* row=x+i*p.d;
    #define SCORE(D) score_chain<D>(row,y,z,p.d,p.k,p.mode)
    switch(p.d){
        case 4: out[i]=SCORE(4);break;
        case 8: out[i]=SCORE(8);break;
        case 16: out[i]=SCORE(16);break;
        case 32: out[i]=SCORE(32);break;
        default: out[i]=SCORE(0);
    }
    #undef SCORE
}

// Two neighboring covariance rows share a vector load. Keep the same
// compensated products and SIMD reduction tree for each individual row.
inline void accumulate_product(float4 a, float4 b, thread float4 &sum, thread float4 &low) {
    float4 prod=a*b,t=sum+prod,u=t-sum;
    low+=((sum-(t-u))+(prod-u))+fma(a,b,-prod);
    sum=t;
}
inline void reduce_product(thread float4 &sum, thread float4 &low) {
    for(uint off=16;off;off/=2){
        float4 v=simd_shuffle_down(sum,off), t=sum+v,u=t-sum;
        low+=simd_shuffle_down(low,off)+((sum-(t-u))+(v-u));
        sum=t;
    }
}
KERNEL(cross_vec, uint, uint, float2) {
    uint item=i/32, lane=i%32, block=item/p.m,h=item%p.m;
    uint c=2*(h/(p.d/4)),j=h%(p.d/4);
    float4 sum=0,low=0,sum1=0,low1=0;
    if(4*j<=c){
        for(uint r=block*p.block+lane;r<min((block+1)*p.block,p.n);r+=32){
            float4 a=((device const float4*)x)[r*(p.d/4)+j];
            float2 b=((device const float2*)x)[(r*p.d+c)/2];
            accumulate_product(a,float4(b.x),sum,low);
            accumulate_product(a,float4(b.y),sum1,low1);
        }
        reduce_product(sum,low);
        reduce_product(sum1,low1);
    }
    if(lane==0){
        uint base=(block*p.d+c)*p.d+4*j;
        for(uint b=0;b<4;b++){
            out[base+b]=float2(sum[b],low[b]);
            out[base+p.d+b]=float2(sum1[b],low1[b]);
        }
    }
}

// Pair the two classes in one pass over the IDs. The final feature slot
// contains the integer class counts, exactly representable per block.
KERNEL(binary_centers, uint, uint, float2) {
    uint row=(i/(p.d+1))*p.block,j=i%(p.d+1);
    float2 a=0,b=0;
    for(uint r=row;r<min(row+p.block,p.n);r++) {
        float v=j==p.d?1.f:x[r*p.d+j];
        if(z[r]==0)a=plus2(a,float2(v,0));
        else b=plus2(b,float2(v,0));
    }
    out[2*i]=a;
    out[2*i+1]=b;
}
