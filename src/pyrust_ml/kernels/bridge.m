// Synchronous boundary for NumPy. Metal never retains a Python-owned pointer.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
extern int metal_means(const float *, double *, unsigned, unsigned, float);
extern int valid(const float *, unsigned, float);
#include <mach/mach_time.h>
#include <pthread.h>
#include <dispatch/dispatch.h>
#define API __attribute__((visibility("default")))
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;

// One bounded scratch set per concurrent dispatch. Cache at most two idle sets.
// Scratch storage is separate from the buffers leased to NumPy.
typedef struct {
    id<MTLBuffer> buffers[4];
    id<MTLSharedEvent> event;
    uint64_t ticket;
} Scratch;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static Scratch pool[2];
static unsigned available;

static Scratch acquire(void) {
    Scratch s = {0};
    pthread_mutex_lock(&pool_lock);
    if (available) s=pool[--available];
    pthread_mutex_unlock(&pool_lock);
    if (!s.event) s.event=[device newSharedEvent];
    return s;
}
static void recycle(Scratch s) {
    for(int i=0;i<4;i++) {
        if (s.buffers[i].length > (8u<<20)) {
            [s.buffers[i] release];
            s.buffers[i]=nil;
        }
    }
    pthread_mutex_lock(&pool_lock);
    if(available<2) {
        pool[available++]=s;
        pthread_mutex_unlock(&pool_lock);
    } else {
        pthread_mutex_unlock(&pool_lock);
        for(int i=0;i<4;i++) [s.buffers[i] release];
        [s.event release];
    }
}
static uint64_t spin_ticks;

// Large outputs stay in shared storage until the last exported view dies.
// Keep a bounded free list separate from command encoder scratch space.
static id<MTLBuffer> free_outputs[4];

void *pm_output(size_t size, void **contents) {
    if (!size || size>device.maxBufferLength) return NULL;
    size_t capacity=65536;
    while(capacity<size) capacity*=2;
    id<MTLBuffer> b=nil;
    pthread_mutex_lock(&pool_lock);
    // Best fit among idle allocations. SharedResult exports exactly size bytes.
    int best=-1;
    for(int i=0;i<4;i++) {
        size_t length=free_outputs[i].length;
        if(length>=capacity && (best<0 || length<free_outputs[best].length))
            best=i;
    }
    if(best>=0) {
        b=free_outputs[best];
        for(int i=best;i<3;i++) free_outputs[i]=free_outputs[i+1];
        free_outputs[3]=nil;
    }
    pthread_mutex_unlock(&pool_lock);
    if(!b) b=[device newBufferWithLength:capacity options:(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeUntracked)];
    *contents=b.contents;
    return b;
}

void pm_recycle_output(void *buffer) {
    id<MTLBuffer> b=(id<MTLBuffer>)buffer;
    if(b.length<=(8u<<20)) {
        pthread_mutex_lock(&pool_lock);
        id<MTLBuffer> evicted=free_outputs[3];
        for(int i=3;i>0;i--) free_outputs[i]=free_outputs[i-1];
        free_outputs[0]=b;
        b=evicted;
        pthread_mutex_unlock(&pool_lock);
    }
    [b release];
}

static int fail(char *msg, NSError *error, const char *reason) {
    snprintf(msg, 2048, "%s %s", reason, error ? error.localizedDescription.UTF8String : "");
    return 0;
}

API int pm_init(const char *source, char *msg) {
    @autoreleasepool {
        if (library) return 1;
        if (!device) device = MTLCreateSystemDefaultDevice();
        if (!device) return fail(msg, nil, "No Metal device");
        if (!queue) queue = [device newCommandQueue];
        if (!queue) return fail(msg, nil, "Cannot create Metal command queue");
        NSError *error = nil;
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                      options:options error:&error];
        [options release];
        if (!library) return fail(msg, error, "Metal compile error");
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        spin_ticks=350000ULL*tb.denom/tb.numer;
        pipelines = [[NSMutableDictionary alloc] init];
        return 1;
    }
}

// Owned by one fit, never attached to a fitted model or an input pointer.
void pm_release(void *buffer) {
    [(id<MTLBuffer>)buffer release];
}

// Use independent 64-byte spans for large host matrices. Finish the copy
// before commit so the GPU never observes a partially staged input.
static inline void stage_input(void *dst, const void *src, size_t bytes) {
    if (bytes < (2u << 20)) {
        memcpy(dst,src,bytes);
        return;
    }
    size_t count = 8;
    size_t stride = (bytes/count) & ~(size_t)63;
    dispatch_apply(count,DISPATCH_APPLY_AUTO,^(size_t i) {
        size_t start = i*stride;
        size_t n = i+1==count ? bytes-start : stride;
        memcpy((char *)dst+start,(const char *)src+start,n);
    });
}

// Opt-in per-thread diagnostics for one synchronous dispatch, in seconds.
static _Thread_local int tracing;
static _Thread_local double sample[7];
API void pm_profile(double *out) {
    if(out) memcpy(out,sample,sizeof(sample));
    else memset(sample,0,sizeof(sample));
    tracing=!out;
}

API int pm_run(const char *name, unsigned threads, const unsigned *params,
               void **ptrs, size_t *sizes, char *msg, void **resident, void *output, int check, double *means, void **bound) {
    @autoreleasepool {
        if (!library || !threads) return fail(msg, nil, "Invalid Metal dispatch");
        if ((check || means) && (!params[0] || !params[1] ||
            (uint64_t)params[0]*params[1]*sizeof(float)!=sizes[0]))
            return fail(msg,nil,"Invalid input size");
        double start=tracing ? NSProcessInfo.processInfo.systemUptime : 0;
        // Borrow the last pipeline on this thread. The process-wide dictionary
        // retains every compiled pipeline for the lifetime of the library.
        static _Thread_local char last_name[64];
        static _Thread_local id<MTLComputePipelineState> last_pipeline;
        id<MTLComputePipelineState> pipeline=last_pipeline;
        if (!pipeline || strcmp(name,last_name)) {
            NSString *key = [NSString stringWithUTF8String:name];
            NSError *error = nil;
            @synchronized(pipelines) {
                pipeline = pipelines[key];
                if (!pipeline) {
                    id<MTLFunction> fn = [library newFunctionWithName:key];
                    if (!fn) return fail(msg, nil, "Unknown Metal kernel");
                    pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
                    [fn release];
                    if (!pipeline) return fail(msg, error, "Cannot create pipeline");
                    pipelines[key] = pipeline;
                    [pipeline release];
                }
            }
            size_t length=strlen(name);
            if(length<sizeof(last_name)) {
                memcpy(last_name,name,length+1);
                last_pipeline=pipeline;
            }
        }
        if (!strcmp(name,"cross_vec") && pipeline.threadExecutionWidth!=32)
            return fail(msg,nil,"Expected 32-lane Metal SIMD groups");
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail(msg, nil, "Cannot create Metal encoder");
        [enc setComputePipelineState:pipeline];
        [enc setBytes:params length:32 atIndex:0];
        Scratch s=acquire();
        for (int i=0;i<4;i++) {
            if(i<3 && bound[i]) {
                if(tracing) sample[6]+=sizes[i];
                [enc setBuffer:(id<MTLBuffer>)bound[i] offset:0 atIndex:i+1];
                continue;
            }
            if(i==3 && output) {
                [enc setBuffer:(id<MTLBuffer>)output offset:0 atIndex:4];
                continue;
            }
            if (i==0 && resident) {
                if (!*resident && sizes[0] && sizes[0]<=device.maxBufferLength)
                    *resident=[device newBufferWithBytes:ptrs[0] length:sizes[0]
                                           options:(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeUntracked)];
                id<MTLBuffer> input=(id<MTLBuffer>)*resident;
                if (!input || input.length!=sizes[0]) {
                    [enc endEncoding];
                    recycle(s);
                    return fail(msg,nil,"Cannot prepare Metal training matrix");
                }
                [enc setBuffer:input offset:0 atIndex:1];
                continue;
            }
            // Inline small parameter blocks in the command. Their lifetime
            // ends here and no scratch buffer needs to be retained.
            if (i>0 && i<3 && sizes[i] && sizes[i]<=1024) {
                [enc setBytes:ptrs[i] length:sizes[i] atIndex:i+1];
                continue;
            }
            if (sizes[i]>s.buffers[i].length) {
                [s.buffers[i] release];
                s.buffers[i]=nil;
                if (sizes[i]<=device.maxBufferLength)
                    s.buffers[i]=[device newBufferWithLength:MAX(4096,sizes[i]) options:(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeUntracked)];
            }
            if (!s.buffers[i] || !sizes[i]) {
                [enc endEncoding];
                recycle(s);
                return fail(msg, nil, "Cannot allocate Metal buffer");
            }
            if (i<3) stage_input(s.buffers[i].contents,ptrs[i],sizes[i]);
            [enc setBuffer:s.buffers[i] offset:0 atIndex:i+1];
        }
        [enc dispatchThreads:MTLSizeMake(threads,1,1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
        [enc endEncoding];
        // A shared event orders host reads after the GPU writes. Bound polling
        // for larger jobs, then let Metal block the caller until completion.
        if(s.event) [cmd encodeSignalEvent:s.event value:++s.ticket];
        double commit=tracing ? NSProcessInfo.processInfo.systemUptime : 0;
        [cmd commit];
        uint64_t deadline=mach_absolute_time()+spin_ticks;
        // Validate read-only features during scheduling, before exposing output.
        int accepted=1;
        if (means) accepted=metal_means(ptrs[0],means,params[0],params[1],sqrt(3e38/params[1])/2);
        else if (check) accepted=valid(ptrs[0],sizes[0]/sizeof(float),sqrt(3e38/params[1])/2);
        double checked=tracing ? NSProcessInfo.processInfo.systemUptime : 0;
        while(s.event && s.event.signaledValue<s.ticket && mach_absolute_time()<deadline) {}
        if(!s.event || s.event.signaledValue<s.ticket) {
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                recycle(s);
                return fail(msg,cmd.error,"Metal dispatch failed");
            }
        }
        if(tracing) {
            [cmd waitUntilCompleted];
            double end=NSProcessInfo.processInfo.systemUptime;
            sample[0]=commit-start;
            sample[1]=checked-commit;
            sample[2]=end-checked;
            sample[3]=cmd.GPUStartTime-commit;
            sample[4]=cmd.GPUEndTime-cmd.GPUStartTime;
            sample[5]=end-start;
        }
        if(!output && accepted) memcpy(ptrs[3],s.buffers[3].contents,sizes[3]);
        recycle(s);
        return accepted ? 1 : -1;
    }
}
