#include <stdio.h>
#include <stdlib.h>

#include "../../../device/tpu/pjrt.h"

#define DMA 32

void *lumen_tpu_read(void *buffer, size_t size, size_t offset, size_t nbytes, void **staging, size_t *at) {
    size_t start = offset - offset % DMA, end = offset + nbytes;
    end = end + (DMA - end % DMA) % DMA;
    if (end > size) {
        end = size;
    }
    *at = offset - start;
    *staging = aligned_alloc(DMA, (end - start + 2 * DMA - 1) / DMA * DMA);
    if (!*staging) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "out of host memory staging a TPU read");
        return NULL;
    }
    PJRT_Buffer_CopyRawToHost_Args copy = {.struct_size = PJRT_Buffer_CopyRawToHost_Args_STRUCT_SIZE,
                                           .buffer = (PJRT_Buffer *)buffer,
                                           .dst = *staging,
                                           .offset = (int64_t)start,
                                           .transfer_size = (int64_t)(end - start)};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Buffer_CopyRawToHost(&copy), "reading TPU memory")) {
        free(*staging);
        return NULL;
    }
    return copy.event;
}

void lumen_tpu_read_free(void *staging) { free(staging); }
