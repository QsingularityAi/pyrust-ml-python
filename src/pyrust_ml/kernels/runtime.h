#pragma once
#include <stdint.h>
#include <float.h>
#include <stdlib.h>
#include <dispatch/dispatch.h>

// Lowerings of the two element kernels used by the distance and score loops.
static inline void kernel_body(size_t n,const float*x,const float*y,float*out) {
    for(size_t i=0;i<n;i++){float a=x[i]-y[i];out[i]=a*a;}
}
static inline void product_body(size_t n,const float*x,const float*y,float*out) {
    for(size_t i=0;i<n;i++) out[i]=x[i]*y[i];
}
#include "nearest.c"
#include "math.c"

static inline unsigned partitions(size_t work, unsigned n) {
    return n<128 || work<131072 ? 1 : 12;
}
static int transform_rows(const float*x,const double*mean,const double*scale,
                          const float*w,float*out,unsigned n,unsigned d,unsigned k) {
    unsigned parts=partitions((size_t)n*d,n);
    int status[12];
    int *ok=status;
    float limit=sqrt(3e38/d)/2;
    void (^run)(size_t)=^(size_t b) {
        size_t l=n*b/parts,h=n*(b+1)/parts;
        ok[b]=scale ? standardize(x+l*d,mean,scale,out+l*d,h-l,d,limit)
                    : projection(x+l*d,w,mean,out+l*k,h-l,d,k,limit);
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    for(unsigned b=0;b<parts;b++) if(!ok[b]) return 0;
    return 1;
}

// Merge centered partial sums using the between-shard mean correction.
static int covariance(const float*x,double*out,unsigned n,unsigned d) {
    const size_t stride=d+(size_t)d*d;
    const float limit=sqrt(3e38/d)/2;
    if(n<2048 || (size_t)n*d*d<1000000 || d>512) return moments(x,out,n,d,limit);
    double *local=calloc(12*stride,sizeof(double));
    if(!local) return -1;
    int status[12],*ok=status;
    dispatch_apply(12,DISPATCH_APPLY_AUTO,^(size_t b){
        size_t l=n*b/12,h=n*(b+1)/12;
        ok[b]=moments(x+l*d,local+b*stride,h-l,d,limit);
    });
    memset(out,0,stride*sizeof(double));
    for(size_t b=0;b<12;b++) {
        if(!ok[b]) { free(local); return 0; }
        size_t rows=n*(b+1)/12-n*b/12;
        for(unsigned j=0;j<d;j++) out[j]+=local[b*stride+j]*rows;
    }
    for(unsigned j=0;j<d;j++) out[j]/=n;
    for(size_t b=0;b<12;b++) {
        size_t rows=n*(b+1)/12-n*b/12;
        const double *p=local+b*stride;
        for(unsigned j=0;j<d;j++) {
            double delta=(p[j]-out[j])*rows;
            for(unsigned t=0;t<=j;t++) out[d+j*d+t]+=p[d+j*d+t]+delta*(p[t]-out[t]);
        }
    }
    free(local);
    return 1;
}

static int neighbors(const float*x,const float*train,unsigned*out,unsigned n,
                     unsigned m,unsigned d,unsigned k) {
    unsigned parts=partitions((size_t)n*m*d,n);
    float *scratch=malloc((size_t)parts*k*sizeof(float));
    if(!scratch) return 0;
    void (^run)(size_t)=^(size_t b){
        size_t l=n*b/parts,h=n*(b+1)/parts;
        knn(x+l*d,train,out+l*k,scratch+b*k,h-l,m,d,k);
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    free(scratch);
    return 1;
}

static void assign_rows(const float*x,const float*c,unsigned*ids,float*dist,
                        unsigned n,unsigned d,unsigned k) {
    unsigned parts=partitions((size_t)n*d*k,n);
    void (^run)(size_t)=^(size_t b){
        for(size_t i=n*b/parts;i<n*(b+1)/parts;i++) {
            float best=FLT_MAX;
            unsigned idx=0;
            for(unsigned t=0;t<k;t++) {
                float s=distance2(x+i*d,c+t*d,d);
                if(s<best) { best=s; idx=t; }
            }
            ids[i]=idx;dist[i]=best;
        }
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
}
// Binary GaussianNB. Keep one class per NEON lane and four independent
// row accumulators. Each score uses the scalar feature order and doubles.
static inline __attribute__((always_inline)) size_t bayes_binary(
        const float *x,const float *p,unsigned *out,size_t n,unsigned d) {
    const float64x2_t prior=vcvt_f64_f32(vld1_f32(p));
    const float *mean=p+2,*precision=mean+2*d;
    size_t i=0;
    for(;i+4<=n;i+=4,x+=4*d) {
        float64x2_t score[4]={prior,prior,prior,prior};
        for(unsigned j=0;j<d;j++) {
            float64x2_t mu={mean[j],mean[d+j]};
            float64x2_t factor={precision[j],precision[d+j]};
            #pragma clang loop unroll(full)
            for(unsigned r=0;r<4;r++) {
                float64x2_t a=vdupq_n_f64(x[r*d+j])-mu;
                score[r]-=a*a*factor;
            }
        }
        // Equal scores retain the first class, just like the scalar path.
        for(unsigned r=0;r<4;r++) out[i+r]=score[r][1]>score[r][0];
    }
    return i;
}

static void classify(const float*x,const float*p,unsigned*out,unsigned n,unsigned d,unsigned k) {
        size_t kd=(size_t)k*d;
        size_t start=0;
        if(k==2) {
            if(d==8) start=bayes_binary(x,p,out,n,8);
            else if(d==16) start=bayes_binary(x,p,out,n,16);
            else start=bayes_binary(x,p,out,n,d);
        }
        for(size_t i=start;i<n;i++) {
            double best=-INFINITY;
            out[i]=0;
            for(unsigned c=0;c<k;c++) {
                double s=p[c];
                for(unsigned j=0;j<d;j++) {
                    size_t h=k+c*d+j;
                    double a=(double)x[i*d+j]-p[h];
                    s-=a*a*p[h+kd];
                }
                if(s>best) {best=s;out[i]=c;}
            }
        }
}
static void dbscan(const float*x,unsigned*bits,unsigned*stack,unsigned char*core,
                   int*out,unsigned n,unsigned d,unsigned k,float m) {
        const size_t words=(n+31)/32;
        if(!x) { /* Metal has filled the bitmap. */ }
        else if(n<256) radius_graph(x,bits,n,d,m);
        else dispatch_apply(32,DISPATCH_APPLY_AUTO,^(size_t b){
            unsigned lo=n*b/32,hi=n*(b+1)/32;
            radius_rows(x+lo*d,x,bits+lo*words,hi-lo,n,d,m);
        });
        for(size_t i=0;i<n;i++) {
            unsigned count=0;
            for(size_t j=0;j<words && count<k;j++) count+=__builtin_popcount(bits[i*words+j]);
            core[i]=count>=k;
            out[i]=-1;
        }
        // Expand directly from the graph in ascending bit order. Assign each
        // point before pushing so even dense neighborhoods fit an n-item stack.
        int label=0;
        for(unsigned i=0;i<n;i++) if(out[i]<0 && core[i]) {
            unsigned top=1;
            stack[0]=i;
            out[i]=label;
            while(top) {
                const unsigned *row=bits+stack[--top]*words;
                for(unsigned j=0;j<words;j++) {
                    for(unsigned mask=row[j];mask;mask&=mask-1) {
                        unsigned id=j*32+__builtin_ctz(mask);
                        if(out[id]<0) {
                            out[id]=label;
                            if(core[id]) stack[top++]=id;
                        }
                    }
                }
            }
            label++;
        }
}

// Weighted scatter for a damped Newton step. The last column is the bias.
// Only the lower triangle is used. Each shard owns its reduction buffer.
// Keep a widened row in registers for common dense designs. Preserving
// the sample order and separate products keeps the generic rounding.
static inline __attribute__((always_inline)) void newton_row(
    const float *r,double *g,double *h,double grad,double weight,unsigned d) {
    double row[17];
    #pragma clang loop unroll(full)
    for(unsigned j=0;j<d;j++) row[j]=r[j];
    row[d]=1.0;
    #pragma clang loop unroll(full)
    for(unsigned j=0;j<=d;j++) {
        double a=row[j];
        g[j]+=grad*a;
        double factor=weight*a;
        double *dst=h+j*(d+1);
        unsigned count=j<d?j+1:d;
        unsigned col=0;
        for(;col+2<=count;col+=2) {
            float64x2_t v=vld1q_f64(dst+col);
            vst1q_f64(dst+col,v+vmulq_n_f64(vld1q_f64(row+col),factor));
        }
        if(col<count) dst[col]+=factor*row[col];
    }
    h[d*(d+1)+d]+=weight;
}

static double objective(const float*x,const double*y,const double*w,const double*logits,const float*products,double*buffer,
                        unsigned n,unsigned d,int hinge,int derivatives) {
    const size_t q=d+1,stride=q*q+q+1;
    const unsigned parts=partitions(derivatives?(size_t)n*d*d:(size_t)n*d,n);
    void (^run)(size_t)=^(size_t b){
        double *g=buffer+b*stride,*h=g+q,loss=0;
        if(derivatives) memset(g,0,(stride-1)*sizeof(double));
        for(size_t i=n*b/parts;i<n*(b+1)/parts;i++){
            const float *r=x+i*d;
            double z=logits?logits[i]:w[d];
            if(!logits) for(unsigned j=0;j<d;j++) z+=r[j]*w[j];
            double margin=y[i]*z,grad,weight;
            if(hinge) {
                if(margin>=1) continue;
                loss+=(1-margin)*(1-margin);
                grad=2*(margin-1)*y[i]; weight=2;
            } else {
                double t=exp(-fabs(margin));
                loss+=log1p(t)+fmax(0,-margin);
                double p=(margin<0?1:t)/(1+t);
                grad=-p*y[i]; weight=t/((1+t)*(1+t));
            }
            if(!derivatives) continue;
            if(!products && d==16) {
                newton_row(r,g,h,grad,weight,16);
                continue;
            }
            if(!products && d==8) {
                newton_row(r,g,h,grad,weight,8);
                continue;
            }
            for(unsigned j=0;j<=d;j++){
                double a=j==d?1:r[j];
                g[j]+=grad*a;
                if(products && j<d) {
                    const float *values=products+i*d*q+j*(j+1);
                    for(unsigned k=0;k<=j;k++)
                        h[j*q+k]+=weight*((double)values[2*k]+values[2*k+1]);
                } else {
                    for(unsigned k=0;k<=j && k<d;k++) h[j*q+k]+=weight*a*r[k];
                }
            }
            h[d*q+d]+=weight;
        }
        g[stride-1]=loss;
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    for(unsigned b=1;b<parts;b++)
        for(size_t j=derivatives?0:stride-1;j<stride;j++) buffer[j]+=buffer[b*stride+j];
    return buffer[stride-1];
}

static int linear_predict(const float*x,const double*w,double bias,double*out,unsigned n,unsigned d) {
    unsigned parts=n>=4096?8:1;
    int flags[8],*ok=flags;
    float limit=sqrt(3e38/d)/2;
    void (^run)(size_t)=^(size_t b){
        unsigned l=n*b/parts,h=n*(b+1)/parts;
        ok[b]=valid(x+l*d,(h-l)*d,limit);
        for(size_t i=l;i<h;i++) {
            const float *r=x+i*d;
            float64x2_t a=vdupq_n_f64(0),c=a;
            unsigned j=0;
            for(;j+4<=d;j+=4) {
                float32x4_t v=vld1q_f32(r+j);
                a+=vcvt_f64_f32(vget_low_f32(v))*vld1q_f64(w+j);
                c+=vcvt_f64_f32(vget_high_f32(v))*vld1q_f64(w+j+2);
            }
            double sum=vaddvq_f64(a+c);
            for(;j<d;j++) sum+=r[j]*w[j];
            out[i]=sum+bias;
        }
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    for(unsigned b=0;b<parts;b++) if(!ok[b]) return 0;
    return 1;
}

// Each subtree follows forward offsets. Validate the layout once per call
// instead of converting and bounds-checking every index in the hot loop.
static int predict_tree(const float*x,const double*nodes,double*out,
                        unsigned n,unsigned d,size_t count) {
    if(!count) return 0;
    for(size_t h=0;h<count;h++) {
        const double *p=nodes+4*h;
        if(p[0]==-1) continue;
        if(!(p[0]>=0 && p[0]<d && p[0]==floor(p[0]))) return 0;
        for(int j=2;j<4;j++)
            if(!(p[j]>h && p[j]<count && p[j]==floor(p[j]))) return 0;
    }
    const unsigned parts=n>=4096?8:1;
    void (^run)(size_t)=^(size_t b) {
        for(size_t i=n*b/parts;i<n*(b+1)/parts;i++) {
            const float *row=x+i*d;
            const double *p=nodes;
            while(p[0]>=0)
                p=nodes+4*(size_t)p[2+(row[(unsigned)p[0]]>p[1])];
            out[i]=p[1];
        }
    };
    if(parts==1) run(0); else dispatch_apply(parts,DISPATCH_APPLY_AUTO,run);
    return 1;
}

int metal_means(const float*x,double*mean,unsigned n,unsigned d,float limit) {
    if(n<4096 || d>256 || n*d<131072) return column_means(x,mean,n,d,limit);
    double shards[8*256],*s=shards;
    int flags[8],*ok=flags;
    dispatch_apply(8,DISPATCH_APPLY_AUTO,^(size_t b){
        unsigned lo=b*n/8,hi=(b+1)*n/8;
        ok[b]=column_means(x+lo*d,s+b*d,hi-lo,d,limit);
    });
    memset(mean,0,d*sizeof(double));
    for(size_t b=0;b<8;b++) {
        if(!ok[b]) return 0;
        unsigned count=(b+1)*n/8-b*n/8;
        for(unsigned j=0;j<d;j++) mean[j]+=s[b*d+j]*count;
    }
    for(unsigned j=0;j<d;j++) mean[j]/=n;
    return 1;
}

// Deinterleave high/low score pairs, widen before adding, and validate
// in the same pass. Finite float pairs cannot overflow a double.
static int unpack_scores(const float *src,double *dst,size_t n) {
    uint32x4_t bad=vdupq_n_u32(0);
    const float32x4_t limit=vdupq_n_f32(FLT_MAX);
    size_t i=0;
    for(;i+4<=n;i+=4){
        float32x4x2_t pair=vld2q_f32(src+2*i);
        float32x4_t h=pair.val[0],l=pair.val[1];
        uint32x4_t ok=vandq_u32(vcleq_f32(vabsq_f32(h),limit),vcleq_f32(vabsq_f32(l),limit));
        bad=vorrq_u32(bad,vmvnq_u32(ok));
        vst1q_f64(dst+i,vcvt_f64_f32(vget_low_f32(h))+vcvt_f64_f32(vget_low_f32(l)));
        vst1q_f64(dst+i+2,vcvt_f64_f32(vget_high_f32(h))+vcvt_f64_f32(vget_high_f32(l)));
    }
    for(;i<n;i++){
        dst[i]=(double)src[2*i]+src[2*i+1];
        if(!isfinite(dst[i])) return 0;
    }
    return !vmaxvq_u32(bad);
}

// Match Metal's fused multiply-add and final reduction order when computing
// inertia for an already assigned center. Other CPU estimators use distance2.
static inline float metal_distance2(const float *a,const float *b,unsigned d) {
    float32x4_t sum=vdupq_n_f32(0);
    unsigned j=0;
    for(;j+4<=d;j+=4) {
        float32x4_t delta=vsubq_f32(vld1q_f32(a+j),vld1q_f32(b+j));
        sum=vfmaq_f32(sum,delta,delta);
    }
    float total=vaddvq_f32(sum);
    for(;j<d;j++){
        float delta=a[j]-b[j];
        total=fmaf(delta,delta,total);
    }
    return total;
}

// Certify that another Lloyd assignment cannot change any labels. With
// center separation S and radius R, other centers are at least S-R away.
// Use S > 3R (rather than 2R) for ample float rounding margin. A floor
// protects against float32 underflow and the caller bounds the dimension.
static int stable_partition(const float *x,const float *centers,const unsigned *ids,
                            float *out,unsigned n,unsigned d,unsigned k) {
    double separation2=DBL_MAX;
    for(unsigned a=0;a<k;a++) for(unsigned b=0;b<a;b++){
        double total=0;
        for(unsigned j=0;j<d;j++){
            double v=(double)centers[a*d+j]-centers[b*d+j];
            total+=v*v;
        }
        if(!(total>FLT_MIN*4096.0) || !isfinite(total)) return 0;
        if(total<separation2) separation2=total;
    }
    for(unsigned i=0;i<n;i++){
        unsigned label=ids[i];
        if(label>=k) return 0;
        float r2=metal_distance2(x+i*d,centers+label*d,d);
        if(!(9.0*r2<separation2)) return 0;
        out[i]=r2;
    }
    return 1;
}

// Sum each column in block order. Deinterleave four split products, widening
// both halves before the addition so cancellation matches scalar reduction.
static inline void merge_products(const float *src, double *dst, size_t blocks, size_t cols) {
    for(size_t b=0;b<blocks;b++,src+=2*cols) {
        size_t j=0;
        for(;j+4<=cols;j+=4) {
            float32x4x2_t p=vld2q_f32(src+2*j);
            float64x2_t a=vcvt_f64_f32(vget_low_f32(p.val[0]))+vcvt_f64_f32(vget_low_f32(p.val[1]));
            float64x2_t c=vcvt_high_f64_f32(p.val[0])+vcvt_high_f64_f32(p.val[1]);
            vst1q_f64(dst+j,vld1q_f64(dst+j)+a);
            vst1q_f64(dst+j+2,vld1q_f64(dst+j+2)+c);
        }
        for(;j<cols;j++) dst[j]+=(double)src[2*j]+src[2*j+1];
    }
}
