// Synchronous boundary for NumPy. Metal never retains a Python-owned pointer.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#define API __attribute__((visibility("default")))
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;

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
        pipelines = [[NSMutableDictionary alloc] init];
        return 1;
    }
}

API int pm_run(const char *name, unsigned threads, const unsigned *params,
               void **ptrs, size_t *sizes, char *msg) {
    @autoreleasepool {
        if (!library || !threads) return fail(msg, nil, "Invalid Metal dispatch");
        NSString *key = [NSString stringWithUTF8String:name];
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline;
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
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail(msg, nil, "Cannot create Metal encoder");
        [enc setComputePipelineState:pipeline];
        [enc setBytes:params length:32 atIndex:0];
        id<MTLBuffer> out = nil;
        for (int i=0; i<4; i++) {
            id<MTLBuffer> b = nil;
            if (sizes[i] && sizes[i] <= device.maxBufferLength) {
                b = [[device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared] autorelease];
            }
            if (!b) {
                [enc endEncoding];
                return fail(msg, nil, "Cannot allocate Metal buffer");
            }
            if (i==3) out=b;
            else memcpy(b.contents,ptrs[i],sizes[i]);
            [enc setBuffer:b offset:0 atIndex:i+1];
        }
        [enc dispatchThreads:MTLSizeMake(threads,1,1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail(msg,cmd.error,"Metal dispatch failed");
        memcpy(ptrs[3],out.contents,sizes[3]);
        return 1;
    }
}
