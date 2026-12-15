#import <Metal/Metal.h>

id<MTLDevice> lumen_mps_device(void) {
    static id<MTLDevice> device = nil;
    static dispatch_once_t once;

    dispatch_once(&once, ^{
        device = MTLCreateSystemDefaultDevice();
    });

    return device;
}

extern "C" {
bool lumen_mps_available(void) { return lumen_mps_device() != nil; }
}
