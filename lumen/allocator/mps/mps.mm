#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <map>
#include <mutex>

id<MTLDevice> lumen_mps_device(void);

static std::map<char *, id<MTLBuffer> __strong> g_buffers;
static std::mutex g_buffers_mu;

id<MTLBuffer> lumen_mps_buffer(const void *ptr, size_t *offset) {
    char *p = static_cast<char *>(const_cast<void *>(ptr));
    std::lock_guard<std::mutex> lock(g_buffers_mu);
    auto it = g_buffers.upper_bound(p);

    if (it == g_buffers.begin()) {
        return nil;
    }

    --it;

    if (p >= it->first + it->second.length) {
        return nil;
    }

    *offset = static_cast<size_t>(p - it->first);
    return it->second;
}

extern "C" {
void *lumen_mps_buffer_pointer(const void *ptr, size_t *offset) {
    return (__bridge void *)lumen_mps_buffer(ptr, offset);
}

void *lumen_mps_alloc(size_t nbytes) {
    @autoreleasepool {
        id<MTLDevice> device = lumen_mps_device();
        if (device == nil) {
            return nullptr;
        }

        id<MTLBuffer> buffer =
            [device newBufferWithLength:nbytes
                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (buffer == nil) {
            return nullptr;
        }

        void *contents = buffer.contents;
        {
            std::lock_guard<std::mutex> lock(g_buffers_mu);
            g_buffers[static_cast<char *>(contents)] = buffer;
        }

        return contents;
    }
}

void lumen_mps_free(void *contents) {
    if (contents == nullptr) {
        return;
    }

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(g_buffers_mu);
        g_buffers.erase(static_cast<char *>(contents));
    }
}
}
