#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../device/tpu/pjrt.h"

#define DMA 32

int lumen_tpu_read(void *buffer, size_t size, size_t offset, void *dst, size_t nbytes) {
    if (nbytes == 0) {
        return 0;
    }
    size_t start = offset - offset % DMA, end = offset + nbytes;
    end = end + (DMA - end % DMA) % DMA;
    if (end > size) {
        end = size;
    }
    void *staging = aligned_alloc(DMA, end - start + DMA);
    if (!staging) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "out of host memory staging a TPU read");
        return 1;
    }
    PJRT_Buffer_CopyRawToHost_Args copy = {.struct_size = PJRT_Buffer_CopyRawToHost_Args_STRUCT_SIZE,
                                           .buffer = (PJRT_Buffer *)buffer,
                                           .dst = staging,
                                           .offset = (int64_t)start,
                                           .transfer_size = (int64_t)(end - start)};
    int bad = lumen_pjrt_failed(lumen_pjrt_api->PJRT_Buffer_CopyRawToHost(&copy), "reading TPU memory") ||
              lumen_pjrt_awaited(copy.event, "reading TPU memory");
    if (!bad) {
        memcpy(dst, (char *)staging + (offset - start), nbytes);
    }
    free(staging);
    return bad;
}
