"""Checked NumPy buffer boundary. Every output owns its memory."""
import numpy as np
from libc.math cimport sqrt
from libc.stdint cimport uint32_t
cimport cython

cdef extern from "kernels/runtime.h" nogil:
    void merge_products(const float*,double*,size_t,size_t)
    int valid(const float*, unsigned, float)
    int scale_stats(const float*, double*, unsigned, unsigned, float)
    int covariance(const float*, double*, unsigned, unsigned)
    int transform_rows(const float*,const double*,const double*,const float*,float*,unsigned,unsigned,unsigned)
    void assign_rows(const float*,const float*,unsigned*,float*,unsigned,unsigned,unsigned)
    void update(const float*,float*,const unsigned*,unsigned,unsigned,unsigned,double*,unsigned*)
    int neighbors(const float*,const float*,unsigned*,unsigned,unsigned,unsigned,unsigned)
    void classify(const float*,const float*,unsigned*,unsigned,unsigned,unsigned)
    void dbscan(const float*,unsigned*,unsigned*,unsigned char*,int*,unsigned,unsigned,unsigned,float)
    void mst(const float*,const float*,unsigned*,float*,float*,unsigned*,unsigned,unsigned)
    void scores(const float*,const float*,float*,unsigned,unsigned,unsigned)

cdef void shape(const float[:,::1] x) except *:
    if x.shape[0]<1 or x.shape[1]<1 or x.shape[0]*x.shape[1]>2147483647:
        raise ValueError("Expected a nonempty matrix with fewer than 2**31 elements")

cdef void status(int ok) except *:
    if ok<0:
        raise MemoryError()
    if not ok:
        raise ValueError("Scale features to finite float32 values")

def check(const float[:,::1] x):
    shape(x)
    status(valid(&x[0,0],x.shape[0]*x.shape[1],sqrt(3e38/x.shape[1])/2))

def stats(const float[:,::1] x, bint cov):
    shape(x)
    cdef unsigned n=x.shape[0],d=x.shape[1]
    if cov and d>16384:
        raise ValueError("Covariance is limited to 16384 features")
    out=np.empty(d*(d+1) if cov else 3*d,dtype=np.float64)
    cdef double[::1] dest=out
    cdef int ok
    with nogil:
        if cov:
            ok=covariance(&x[0,0],&dest[0],n,d)
        else:
            ok=scale_stats(&x[0,0],&dest[0],n,d,sqrt(3e38/d)/2)
    status(ok)
    return out

def transform(const float[:,::1] x, const double[::1] mean,
              const double[::1] scale=None, const float[:,::1] weights=None, target=None):
    shape(x)
    cdef unsigned n=x.shape[0],d=x.shape[1],k=d
    cdef const double *s=NULL
    cdef const float *w=NULL
    if mean.shape[0]!=d:
        raise ValueError("Invalid mean")
    if scale is not None and scale.shape[0]==d:
        s=&scale[0]
    elif weights is not None and weights.shape[1]==d and 0<weights.shape[0]<=d:
        k=weights.shape[0]
        w=&weights[0,0]
    else:
        raise ValueError("Invalid scale or projection shape")
    out=np.empty((n,k),np.float32) if target is None else target
    if target is not None and (type(out) is not np.ndarray or out.shape!=(n,k) or not out.flags.aligned or np.may_share_memory(out,x) or np.may_share_memory(out,mean) or (scale is not None and np.may_share_memory(out,scale)) or (weights is not None and np.may_share_memory(out,weights))):
        raise ValueError("Invalid or overlapping output")
    cdef float[:,::1] z=out
    cdef int ok
    with nogil:
        ok=transform_rows(&x[0,0],&mean[0],s,w,&z[0,0],n,d,k)
    status(ok)
    return out

def assign(const float[:,::1] x,const float[:,::1] centers,fit=None):
    shape(x)
    shape(centers)
    if x.shape[1]!=centers.shape[1]:
        raise ValueError("Invalid centers")
    ids=np.empty(x.shape[0],np.uint32)
    dist=np.empty(x.shape[0],np.float32)
    cdef unsigned[::1] labels=ids
    cdef float[::1] values=dist
    with nogil:
        assign_rows(&x[0,0],&centers[0,0],&labels[0],&values[0],x.shape[0],x.shape[1],centers.shape[0])
    return ids,dist

def centers(const float[:,::1] x,const unsigned[::1] ids,unsigned k):
    shape(x)
    cdef unsigned d=x.shape[1],n=x.shape[0]
    if ids.shape[0]!=n or k==0 or k>n:
        raise ValueError("Invalid label dimensions")
    # Own the indices for the duration of the unchecked reduction.
    cdef unsigned[::1] safe=np.array(ids,dtype=np.uint32,copy=True)
    if np.max(safe)>=k:
        raise ValueError("Invalid class index")
    out=np.empty((k,d),np.float32)
    count=np.empty(k,np.uint32)
    cdef float[:,::1] c=out
    cdef double[:,::1] sums=np.empty((k,d),np.float64)
    cdef unsigned[::1] counts=count
    with nogil:
        update(&x[0,0],&c[0,0],&safe[0],n,d,k,&sums[0,0],&counts[0])
    return out,count

def topk(const float[:,::1] x, const float[:,::1] train,unsigned k):
    shape(x)
    shape(train)
    if x.shape[1]!=train.shape[1] or not 0<k<=train.shape[0] or x.shape[0]*k>2147483647:
        raise ValueError("Invalid neighbors or features")
    out=np.zeros((x.shape[0],k),np.uint32)
    cdef unsigned[:,::1] ids=out
    cdef int ok
    with nogil:
        ok=neighbors(&x[0,0],&train[0,0],&ids[0,0],x.shape[0],train.shape[0],x.shape[1],k)
    if not ok:
        raise MemoryError()
    return out

def bayes(const float[:,::1] x, const float[::1] params,unsigned k):
    shape(x)
    if not k or params.shape[0]!=k*(1+2*x.shape[1]):
        raise ValueError("Invalid Gaussian statistics")
    out=np.empty(x.shape[0],np.uint32)
    cdef unsigned[::1] ids=out
    with nogil:
        classify(&x[0,0],&params[0],&ids[0],x.shape[0],x.shape[1],k)
    return out

def density(const float[:,::1] x, float eps, unsigned minimum, graph=None):
    shape(x)
    cdef unsigned n=x.shape[0]
    if n>16384 or minimum==0 or not eps>0:
        raise ValueError("DBSCAN requires positive parameters and at most 16384 rows")
    labels=np.empty(n,np.int32)
    core=np.empty(n,np.uint8)
    cdef int[::1] out=labels
    cdef unsigned char[::1] active=core
    cdef unsigned[::1] stack=np.empty(n,np.uint32)
    cdef unsigned[:,::1] bits=np.empty((n,(n+31)//32),np.uint32)
    cdef const float *src=&x[0,0]
    if graph is not None:
        if graph.shape!=(n,(n+31)//32): raise ValueError("Invalid radius graph")
        bits=np.array(graph,dtype=np.uint32,copy=True,order="C")
        if n%32:
            for i in range(n):
                if bits[i,(n-1)//32]>>(n%32): raise ValueError("Invalid radius mask")
        src=NULL
    with nogil:
        dbscan(src,&bits[0,0],&stack[0],&active[0],&out[0],n,x.shape[1],minimum,eps*eps)
    return labels,np.flatnonzero(core)

def spanning(const float[:,::1] x, const float[:,::1] matrix=None):
    shape(x)
    cdef unsigned n=x.shape[0]
    cdef const float *mat=NULL
    if matrix is not None:
        if matrix.shape[0]!=n or matrix.shape[1]!=n: raise ValueError("Expected square distance matrix")
        mat=&matrix[0,0]
    edges=np.zeros((n,2),np.uint32)
    distances=np.empty(n,np.float32)
    cdef unsigned[:,::1] e=edges
    cdef float[::1] dist=distances
    cdef float[::1] best=np.empty(n,np.float32)
    cdef unsigned[::1] src=np.zeros(n,np.uint32)
    with nogil:
        mst(&x[0,0],mat,&e[0,0],&dist[0],&best[0],&src[0],n,x.shape[1])
    return edges[:-1],distances[:-1]

cdef extern from "kernels/runtime.h" nogil:
    double objective(const float*,const double*,const double*,const double*,const float*,double*,unsigned,unsigned,int,int)

def loss(const float[:,::1] x,const double[::1] y,const double[::1] w,
         double[:,::1] buf,bint hinge,bint derivatives,const double[::1] logits=None,const float[:,:,::1] products=None):
    shape(x)
    cdef Py_ssize_t q=x.shape[1]+1
    if q>1025 or w.shape[0]!=q or y.shape[0]!=x.shape[0] or buf.shape[0]!=12 or buf.shape[1]!=q*q+q+1:
        raise ValueError("Invalid Newton workspace or more than 1024 features")
    cdef const float *prod=NULL
    if products is not None:
        if products.shape[0]!=x.shape[0] or products.shape[1]!=q*(q-1)//2 or products.shape[2]!=2:
            raise ValueError("Invalid Newton products")
        prod=&products[0,0,0]
    cdef const double *scores_ptr=NULL
    if logits is not None:
        if logits.shape[0]!=x.shape[0]: raise ValueError("Invalid logits")
        scores_ptr=&logits[0]
    cdef double value
    with nogil:
        value=objective(&x[0,0],&y[0],&w[0],scores_ptr,prod,&buf[0,0],x.shape[0],q-1,hinge,derivatives)
    return value

def grouped(const float[:,::1] x,const unsigned[::1] ids,unsigned k):
    shape(x)
    cdef Py_ssize_t n=x.shape[0],d=x.shape[1],i,j
    cdef unsigned c
    if ids.shape[0]!=n or not 0<k<=n or k*d>16777216:
        raise ValueError("Invalid Gaussian dimensions")
    m=np.zeros((k,d),np.float64)
    v=np.zeros_like(m)
    counts=np.zeros(k,np.float64)
    cdef double[:,::1] mean=m, var=v
    cdef double[::1] count=counts
    cdef double a
    with nogil:
        for i in range(n):
            c=ids[i]
            if c>=k:
                raise ValueError("Invalid class")
            count[c]+=1
            for j in range(d):
                a=x[i,j]-mean[c,j]
                mean[c,j]+=a/count[c]
                var[c,j]+=a*(x[i,j]-mean[c,j])
    return m,v,counts

def response(const float[:,::1] x,const double[::1] y,const double[::1] mean,double base):
    shape(x)
    cdef Py_ssize_t n=x.shape[0],d=x.shape[1],i,j
    if y.shape[0]!=n or mean.shape[0]!=d:
        raise ValueError("Invalid response dimensions")
    result=np.zeros(d)
    cdef double[::1] out=result
    with nogil:
        for i in range(n):
            for j in range(d):
                out[j]+=(y[i]-base)*(x[i,j]-mean[j])
    return result

def bin_features(const float[:,::1] x, const float[:,::1] cuts):
    shape(x)
    cdef Py_ssize_t i,j,b,lo,hi
    if cuts.shape[0]!=x.shape[1] or cuts.shape[1]!=127:
        raise ValueError("Invalid feature cuts")
    data=np.empty((x.shape[0],x.shape[1]),np.uint8)
    cdef unsigned char[:,::1] bins=data
    with nogil:
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                lo=0
                hi=127
                while lo<hi:
                    b=(lo+hi)//2
                    if x[i,j]<=cuts[j,b]:
                        hi=b
                    else:
                        lo=b+1
                bins[i,j]=lo
    return data

def split(const unsigned char[:,::1] bins, const double[::1] y,
          const long long[::1] ids, const long long[::1] features, int k):
    """Maximize reduction of squared error or Gini impurity over 128 bins."""
    cdef Py_ssize_t i,j,f,row,c,b,best_col=-1,cut=0,n=ids.shape[0]
    cdef Py_ssize_t count[128]
    cdef Py_ssize_t left
    cdef double gain,best=0,base=0,v
    if k<0 or k>4096:
        raise ValueError('At most 4096 classes')
    cdef int width=max(k,1)
    cdef double[:,::1] hist=np.empty((128,width))
    cdef double[::1] totals=np.zeros(width)
    cdef double[::1] partial=np.empty(width)
    with nogil:
        for i in range(n):
            v=y[ids[i]]
            if k:
                if not 0<=v<k:
                    raise ValueError("Invalid label")
                totals[<int>v]+=1
            else:
                totals[0]+=v
        for c in range(width):
            base+=totals[c]*totals[c]/n
        for f in range(features.shape[0]):
            j=features[f]
            for b in range(128):
                count[b]=0
                for c in range(width):
                    hist[b,c]=0
            for i in range(n):
                row=ids[i]
                b=bins[row,j]
                if b>=128:
                    raise ValueError("Invalid bin")
                count[b]+=1
                if k:
                    hist[b,<int>y[row]]+=1
                else:
                    hist[b,0]+=y[row]
            left=0
            for c in range(width):
                partial[c]=0
            for b in range(127):
                if not count[b]:
                    continue
                left+=count[b]
                if left==n:
                    break
                gain=-base
                for c in range(width):
                    partial[c]+=hist[b,c]
                    v=totals[c]-partial[c]
                    gain+=partial[c]*partial[c]/left + v*v/(n-left)
                if gain>best:
                    best=gain
                    best_col=j
                    cut=b
    return best_col,cut

cdef extern from "kernels/runtime.h" nogil:
    int predict_tree(const float*, const double*, double*, unsigned, unsigned, size_t)

def walk(const float[:,::1] x,const double[:,::1] nodes):
    shape(x)
    if nodes.shape[1]!=4 or not 0<nodes.shape[0]<=2147483647:
        raise ValueError("Invalid tree dimensions")
    values=np.empty(x.shape[0],np.float64)
    cdef double[::1] result=values
    # Keep the validated offsets private while the GIL is released.
    cdef double[:,::1] tree=np.array(nodes,dtype=float,copy=True,order='C')
    cdef int ok
    with nogil:
        ok=predict_tree(&x[0,0],&tree[0,0],&result[0],x.shape[0],x.shape[1],tree.shape[0])
    if not ok:
        raise ValueError("Invalid tree nodes")
    return values

cdef extern from "kernels/runtime.h" nogil:
    int linear_predict(const float*,const double*,double,double*,unsigned,unsigned)

def linear(const float[:,::1] x,const double[::1] weights,double bias,target=None):
    shape(x)
    if weights.shape[0]!=x.shape[1]:
        raise ValueError("Invalid weights")
    result=np.empty(x.shape[0]) if target is None else target
    if target is not None and (type(result) is not np.ndarray or result.shape!=(x.shape[0],) or not result.flags.aligned or np.may_share_memory(result,x) or np.may_share_memory(result,weights)):
        raise ValueError("Invalid or overlapping output")
    cdef double[::1] out=result
    cdef int ok
    with nogil:
        ok=linear_predict(&x[0,0],&weights[0],bias,&out[0],x.shape[0],x.shape[1])
    status(ok)
    return result

cdef long long root(long long[::1] parents,long long i) except -1:
    while i!=parents[i]:
        parents[i]=parents[parents[i]]
        i=parents[i]
    return i

def merge(const unsigned[:,::1] edges,Py_ssize_t clusters):
    cdef Py_ssize_t n=edges.shape[0]+1,i,j,a,b
    if not 1<=clusters<=n or edges.shape[1]!=2:
        raise ValueError("Invalid merge dimensions")
    parents=np.arange(2*n-1,dtype=np.int64)
    labels=np.empty(n,dtype=np.int64)
    tree=np.empty((n-1,2),dtype=np.int64)
    cdef long long[::1] p=parents,out=labels
    cdef long long[:,::1] children=tree
    for i in range(n):
        if i==n-clusters:
            for j in range(n):
                out[j]=root(p,j)
        if i<n-1:
            a=root(p,edges[i,0])
            b=root(p,edges[i,1])
            if a==b or a>=n+i or b>=n+i:
                raise ValueError("Invalid spanning tree")
            children[i,0]=a
            children[i,1]=b
            p[a]=p[b]=n+i
    return tree,np.unique(labels,return_inverse=True)[1]

def merge_stripes(const unsigned[:,:,:,::1] candidates, unsigned m):
    """Positive float distance bits sort as unsigned integers, ties by row."""
    cdef Py_ssize_t n=candidates.shape[0], lanes=candidates.shape[1], k=candidates.shape[2]
    if candidates.shape[3]!=2 or k<1 or k>16 or lanes<1 or not m:
        raise ValueError("Invalid candidate layout")
    out=np.empty((n,k),np.uint32)
    cdef unsigned[:,::1] ids=out
    cdef unsigned best[16]
    cdef unsigned dist,idx
    cdef Py_ssize_t row,lane,h,j
    with nogil:
        for row in range(n):
            for j in range(k):
                best[j]=<unsigned>-1
                ids[row,j]=m
            for lane in range(lanes):
                for j in range(k):
                    dist=candidates[row,lane,j,0]
                    idx=candidates[row,lane,j,1]
                    if idx>=m or dist>best[k-1] or (dist==best[k-1] and idx>=ids[row,k-1]): break
                    h=k-1
                    while h and (dist<best[h-1] or (dist==best[h-1] and idx<ids[row,h-1])):
                        best[h]=best[h-1]
                        ids[row,h]=ids[row,h-1]
                        h-=1
                    best[h]=dist
                    ids[row,h]=idx
            if ids[row,k-1]>=m: raise ValueError("Insufficient candidates")
    return out

from cpython.buffer cimport PyBuffer_FillInfo, PyObject_GetBuffer, PyBuffer_Release, PyBUF_SIMPLE, PyBUF_WRITABLE
from libc.math cimport isfinite

cdef extern from *:
    """
    void pm_profile(double *);
    int pm_init(const char *, char *);
    int pm_run(const char *, unsigned, const unsigned *, void **, size_t *, char *, void **, void *, int, double *, void **);
    void *pm_output(size_t, void **);
    void pm_recycle_output(void *);
    void pm_release(void *);
    """
    void pm_profile(double*)
    int pm_init(const char*,char*) nogil
    int pm_run(const char*, unsigned, const unsigned*, void**, size_t*, char*, void**, void*, int, double*, void**) nogil
    void *pm_output(size_t, void**) nogil
    void pm_recycle_output(void*) nogil
    void pm_release(void*) nogil

def init_metal(bytes source):
    cdef const char* shader=source
    cdef char msg[2048]
    cdef int ok
    with nogil:
        ok=pm_init(shader,msg)
    if not ok: return msg.decode()

cdef class FitBuffer:
    """Scoped copy of a single immutable training matrix."""
    cdef void *buffer
    cdef object owner
    cdef bint busy
    def __dealloc__(self):
        if self.buffer!=NULL:
            pm_release(self.buffer)

cdef class SharedResult:
    """Own a single Metal allocation for as long as NumPy holds the view."""
    cdef void *handle
    cdef void *data
    cdef Py_ssize_t length
    def __getbuffer__(self, Py_buffer *view, int flags):
        if self.handle==NULL:
            raise BufferError("No completed Metal result")
        PyBuffer_FillInfo(view,self,self.data,self.length,0,flags)
    def __dealloc__(self):
        if self.handle!=NULL:
            pm_recycle_output(self.handle)

def submit(bytes kernel, unsigned threads, unsigned n, unsigned d,
           unsigned m, unsigned k, unsigned block, unsigned mode, tuple arrays, FitBuffer fit=None, bint check=False, Py_ssize_t shared=0, double[::1] means=None,tuple bindings=()):
    """Pin arrays until the GPU signals completion and validation finishes."""
    cdef Py_buffer views[4]
    cdef void* ptrs[4]
    cdef size_t sizes[4]
    cdef unsigned params[8]
    cdef int count=0,ok
    cdef char msg[2048]
    cdef const char* name=kernel
    cdef void *bound[3]
    cdef SharedResult binding
    cdef void **resident=NULL
    bound[:]=[NULL,NULL,NULL]
    cdef void *output=NULL
    cdef SharedResult owner
    cdef double *avg=NULL
    if means is not None:
        if not d or means.shape[0]!=d:
            raise ValueError("Invalid mean dimensions")
        avg=&means[0]
    if shared:
        if not 0<shared<=536870912:
            raise ValueError("Invalid Metal result size")
        owner=SharedResult()
        owner.length=shared
        owner.handle=pm_output(shared,&owner.data)
        if owner.handle==NULL:
            return "Cannot allocate Metal output"
        output=owner.handle
        ptrs[3]=owner.data
        sizes[3]=shared
    if len(arrays)!=4: raise ValueError("Expected four buffers")
    params[:]=[n,d,m,k,block,mode,0,0]
    if fit is not None:
        if fit.busy or (fit.owner is not None and fit.owner is not arrays[0]):
            raise ValueError("Training buffer belongs to another fit")
        fit.busy=True
        fit.owner=arrays[0]
        resident=&fit.buffer
    try:
        for i in range(3 if shared else 4):
            PyObject_GetBuffer(arrays[i],&views[i],PyBUF_WRITABLE if i==3 else PyBUF_SIMPLE)
            count+=1
            ptrs[i]=views[i].buf
            sizes[i]=views[i].len
        # A NumPy view of a PyRust Array can pass through estimator validation
        # without losing its Metal lease. Only bind a complete contiguous view.
        # This also covers the fitted KNN matrix passed as the second
        # argument. A FitBuffer remains authoritative for iterative training.
        if not bindings:
            for i in range(3):
                if (i==0 and fit is not None) or type(arrays[i]) is not np.ndarray:
                    continue
                base=arrays[i].base
                if type(base) is np.ndarray:
                    base=base.base
                if type(base) is memoryview:
                    base=base.obj
                if isinstance(base,SharedResult):
                    binding=base
                    if binding.data==ptrs[i] and binding.length==sizes[i]:
                        bound[i]=binding.handle
        if bindings:
            if len(bindings)!=3: raise ValueError("Expected three optional bindings")
            for i in range(3):
                if bindings[i] is not None:
                    binding=bindings[i]
                    if binding.data!=ptrs[i] or binding.length!=sizes[i]:
                        raise ValueError("Invalid Metal storage view")
                    bound[i]=binding.handle
        with nogil:
            ok=pm_run(name,threads,params,ptrs,sizes,msg,resident,output,check,avg,bound)
        if ok<0: raise ValueError("Scale features to finite float32 values")
        if not ok: return msg.decode()
        if shared: return owner
    finally:
        if fit is not None: fit.busy=False
        for i in range(count):
            PyBuffer_Release(&views[i])

cdef extern from "kernels/runtime.h" nogil:
    int metal_means(const float*,double*,unsigned,unsigned,float)

def means(const float[:,::1] x):
    shape(x)
    cdef unsigned n=x.shape[0],d=x.shape[1]
    result=np.empty(d,np.float64)
    cdef double[::1] out=result
    cdef int ok
    with nogil:
        ok=metal_means(&x[0,0],&out[0],n,d,sqrt(3e38/d)/2)
    status(ok)
    return result

def pack_pairs(const double[::1] values):
    cdef Py_ssize_t i,n=values.shape[0]
    out=np.empty((n,2),np.float32)
    cdef float[:,::1] pairs=out
    cdef float hi
    for i in range(n):
        hi=<float>values[i]
        if not isfinite(hi): return None
        pairs[i,0]=hi
        pairs[i,1]=<float>(values[i]-hi)
    return out

@cython.boundscheck(False)
def reduce_pairs(const float[:,:,::1] pairs):
    """Merge split floats into double totals without temporary matrices."""
    cdef Py_ssize_t n=pairs.shape[0],d=pairs.shape[1]
    if pairs.shape[2]!=2: raise ValueError("Expected pairs")
    out=np.zeros(d,np.float64)
    cdef double[::1] totals=out
    if n and d:
        with nogil:
            merge_products(&pairs[0,0,0],&totals[0],n,d)
    return out

def gaussian_merge(const float[:,:,:,::1] parts):
    cdef Py_ssize_t n=parts.shape[0],k=parts.shape[1],d=parts.shape[2],i,c,j
    if parts.shape[3]!=8 or not d: raise ValueError("Invalid moment blocks")
    means=np.zeros((k,d))
    scatter=np.zeros_like(means)
    counts=np.zeros(k)
    cdef double[:,::1] mu=means,ss=scatter
    cdef double[::1] count=counts
    cdef double m,s,v,weight,delta
    with nogil:
        for i in range(n):
            for c in range(k):
                m=parts[i,c,0,5]
                if not m: continue
                weight=m/(m+count[c])
                for j in range(d):
                    s=(<double>parts[i,c,j,0])+parts[i,c,j,1]
                    v=(<double>parts[i,c,j,2])+parts[i,c,j,3]
                    delta=(parts[i,c,j,4]-mu[c,j])+s/m
                    ss[c,j]+=max(0.,v-s*s/m)+delta*delta*weight*count[c]
                    mu[c,j]+=delta*weight
                count[c]+=m
    return means,scatter,counts

from libc.float cimport FLT_MAX

def finite_result(const float[:,::1] x):
    shape(x)
    return bool(valid(&x[0,0],x.shape[0]*x.shape[1],FLT_MAX))

def newton_matrix(const double[::1] workspace, const double[::1] penalty):
    """Mirror the lower Hessian and regularize it in a single pass."""
    cdef Py_ssize_t q=penalty.shape[0],i,j
    if q==0 or q>1025 or workspace.shape[0]!=q*q:
        raise ValueError("Invalid Hessian shape")
    matrix=np.empty((q,q),dtype=np.float64)
    cdef double[:,::1] h=matrix
    for i in range(q):
        for j in range(i):
            h[i,j]=h[j,i]=workspace[i*q+j]
        h[i,i]=workspace[i*q+i]+penalty[i]
    return matrix

def nearest_labels(const float[:,::1] x, const float[:,::1] centers):
    check(x)
    return assign(x,centers)[0]

def pack_trees(list trees):
    """Combine fitted trees and compute uint32 offsets without Python lists."""
    cdef Py_ssize_t t,n=len(trees),count=0
    cdef const double[:,::1] tree
    bounds=np.empty(n+1,np.uint32)
    cdef unsigned[::1] offsets=bounds
    offsets[0]=0
    if not n: raise ValueError("Expected trees")
    for t in range(n):
        tree=trees[t]
        if tree.shape[1]!=4 or not 0<tree.shape[0]<2**24:
            raise ValueError("Invalid tree dimensions")
        count+=tree.shape[0]
        if count>2**25: raise ValueError("Metal tree storage exceeds 512 MiB")
        offsets[t+1]=count
    return bounds, np.concatenate(trees) if n>1 else trees[0]


@cython.boundscheck(False)
def forest_probabilities(const unsigned[:,::1] ids,const double[:,::1] nodes,list leaves, Py_ssize_t k):
    """Accumulate votes directly from Metal node indices, in tree order."""
    cdef Py_ssize_t t,i,j,h,leaf,n=ids.shape[1]
    cdef const double[:,::1] probs
    cdef double value
    if not ids.shape[0] or len(leaves)!=ids.shape[0] or k<1 or nodes.shape[1]!=4:
        raise ValueError("Invalid forest")
    out=np.zeros((n,k),np.float64)
    cdef double[:,::1] sums=out
    for t in range(ids.shape[0]):
        probs=leaves[t]
        if probs.shape[1]!=k: raise ValueError("Invalid classes")
        with nogil:
            for i in range(n):
                h=ids[t,i]
                if h>=nodes.shape[0]: raise ValueError("Invalid tree traversal")
                value=nodes[h,1]
                if not 0<=value<probs.shape[0]: raise ValueError("Invalid leaf")
                leaf=<Py_ssize_t>value
                if leaf!=value: raise ValueError("Invalid leaf")
                for j in range(k):
                    sums[i,j]+=probs[leaf,j]
    return out


@cython.boundscheck(False)
def sum_leaves(const unsigned[:,::1] ids, const double[:,::1] nodes):
    """Gather and accumulate in estimator order without a second tree matrix."""
    if nodes.shape[1]!=4: raise ValueError("Invalid tree")
    cdef Py_ssize_t n=ids.shape[1],i,t
    cdef unsigned h
    out=np.zeros(n,np.float64)
    cdef double[::1] total=out
    with nogil:
        for t in range(ids.shape[0]):
            for i in range(n):
                h=ids[t,i]
                if h>=nodes.shape[0]:
                    raise ValueError("Invalid tree traversal")
                total[i]+=nodes[h,1]
    return out

cdef extern from "stdlib.h":
    int posix_memalign(void**,size_t,size_t)
    void free(void*)

cdef class ArrayStorage:
    """64-byte aligned CPU allocation supporting Python's buffer protocol."""
    cdef void* data
    cdef Py_ssize_t size
    def __cinit__(self,Py_ssize_t n):
        if n<0: raise ValueError("Negative allocation")
        if posix_memalign(&self.data,64,max(n,1)): raise MemoryError()
        self.size=n
    def __getbuffer__(self,Py_buffer *v,int flags):
        PyBuffer_FillInfo(v,self,self.data,self.size,0,flags)
    def __dealloc__(self):
        free(self.data)

cdef extern from "kernels/array.h" nogil:
    void array_rows(const float*,const float*,const float*,float*,unsigned,unsigned,unsigned)
    int chain_rows(const float*,const double*,const float*,double*,unsigned,unsigned,unsigned,unsigned)

def elementwise(const float[:,::1] x,const float[::1] y,const float[::1] z,unsigned op):
    shape(x)
    cdef unsigned n=x.shape[0],d=x.shape[1]
    if y.shape[0]!=d or z.shape[0]!=d or op>4: raise ValueError("Invalid array operation")
    a=np.empty((n,d),np.float32)
    cdef float[:,::1] out=a
    with nogil:
        array_rows(&x[0,0],&y[0],&z[0],&out[0,0],n,d,op)
    return a

def chain(const float[:,::1] x,const double[::1] params,const float[::1] components,unsigned k,unsigned mode):
    shape(x)
    cdef unsigned n=x.shape[0],d=x.shape[1]
    if d>1024 or not 0<k<=1024 or mode>3 or params.shape[0]!=3*d+k+1 or components.shape[0]!=(k*d if mode&2 else 1) or (not (mode&2) and k!=d):
        raise ValueError("Invalid pipeline dimensions")
    a=np.empty(n,np.float64)
    cdef double[::1] out=a
    cdef int ok
    with nogil:
        ok=chain_rows(&x[0,0],&params[0],&components[0],&out[0],n,d,k,mode)
    status(ok)
    return a

from libc.string cimport memcpy
def upload(const unsigned char[::1] source):
    cdef SharedResult buf=SharedResult()
    cdef size_t length=source.shape[0]
    if not 0<length<=536870912: raise ValueError("Metal allocation must be 1 byte to 512 MiB")
    buf.length=length
    buf.handle=pm_output(length,&buf.data)
    if buf.handle==NULL: raise MemoryError("Metal buffer allocation failed")
    with nogil:
        memcpy(buf.data,&source[0],length)
    return buf

def metal_profile(bint enable,bint include_bound_bytes=False):
    cdef double values[7]
    if enable:
        pm_profile(NULL)
        return
    pm_profile(values)
    return list(values) if include_bound_bytes else list(values)[:6]

cdef extern from "kernels/runtime.h" nogil:
    int unpack_scores(const float*,double*,size_t)

def join_scores(const float[:,::1] pairs):
    cdef Py_ssize_t n=pairs.shape[0]
    if pairs.shape[1]!=2 or not n: raise ValueError("Expected nonempty score pairs")
    result=np.empty(n,np.float64)
    cdef double[::1] values=result
    cdef int ok
    with nogil:
        ok=unpack_scores(&pairs[0,0],&values[0],n)
    return result if ok else None

cdef extern from "kernels/runtime.h" nogil:
    int stable_partition(const float*,const float*,const unsigned*,float*,unsigned,unsigned,unsigned)

def stable_distances(const float[:,::1] x,const float[:,::1] centers,const unsigned[::1] labels):
    shape(x)
    shape(centers)
    cdef unsigned n=x.shape[0],d=x.shape[1],k=centers.shape[0]
    if labels.shape[0]!=n or centers.shape[1]!=d:
        raise ValueError("Invalid partition")
    if d>256 or k>64 or k*k>4*n:
        return None
    result=np.empty(n,np.float32)
    cdef float[::1] out=result
    cdef int stable
    with nogil:
        stable=stable_partition(&x[0,0],&centers[0,0],&labels[0],&out[0],n,d,k)
    return result if stable else None

def finish_centers(const float[:,:,::1] parts):
    """Merge binary Metal block sums and counts directly into fitted output."""
    cdef Py_ssize_t d=parts.shape[1]//2-1
    if parts.shape[2]!=2 or d<1 or parts.shape[1]!=2*d+2 or not parts.shape[0]:
        raise ValueError("Invalid class sums")
    totals=reduce_pairs(parts)
    cdef const double[::1] values=totals
    result=np.empty((2,d),np.float32)
    counts=np.empty(2,np.uint32)
    cdef float[:,::1] means=result
    cdef unsigned[::1] sizes=counts
    cdef Py_ssize_t j,c
    cdef double count
    for c in range(2):
        count=values[2*d+c]
        if not 0<count<2147483648:
            raise ValueError("Invalid class count")
        sizes[c]=<unsigned>count
        for j in range(d):
            means[c,j]=values[2*j+c]/count
            if not isfinite(means[c,j]):
                raise ValueError("Invalid centroid")
    return result,counts

def bounded_transform(const float[:,::1] offset,const float[:,::1] coefficients):
    """Conservative bound on the packed parameters of a validated transform."""
    shape(offset)
    shape(coefficients)
    if offset.shape[0]>1024 or coefficients.shape[0]>1024:
        return False
    return bool(valid(&offset[0,0],offset.shape[0]*offset.shape[1],1.e12)
                and valid(&coefficients[0,0],coefficients.shape[0]*coefficients.shape[1],1.e12))

def symmetric_lower(const double[:,::1] lower):
    """Expand the computed triangle once for the least-squares solver."""
    cdef Py_ssize_t i, j, n = lower.shape[0]
    if n != lower.shape[1]:
        raise ValueError("Expected a square matrix")
    result = np.empty((n, n), dtype=np.float64)
    cdef double[:,::1] dest = result
    for i in range(n):
        for j in range(i):
            dest[i,j] = dest[j,i] = lower[i,j]
        dest[i,i] = lower[i,i]
    return result


def within_tolerance(const double[::1] values, double tol):
    """Test the Newton infinity norm without allocating an absolute vector."""
    cdef Py_ssize_t i
    for i in range(values.shape[0]):
        if not (-tol <= values[i] <= tol):
            return False
    return True
