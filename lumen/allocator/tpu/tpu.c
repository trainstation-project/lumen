#include <stdio.h>

#include "../../device/tpu/pjrt.h"

// A buffer of `rows` rows of `lanes` 32-bit lanes, `uint32[rows, 1, lanes]`.
void *lumen_tpu_alloc(int index, size_t rows, size_t lanes) {
    if (lumen_tpu_device_count() <= index || index < 0) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "no TPU device %d", index);
        return NULL;
    }

    int64_t dims[3] = {(int64_t)rows, 1, (int64_t)lanes};

    PJRT_Client_CreateUninitializedBuffer_Args create = {
        .struct_size = PJRT_Client_CreateUninitializedBuffer_Args_STRUCT_SIZE,
        .client = lumen_pjrt_client,
        .shape_dims = dims,
        .shape_num_dims = 3,
        .shape_element_type = PJRT_Buffer_Type_U32,
        .device = lumen_pjrt_devices[index],
    };

    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Client_CreateUninitializedBuffer(&create), "reserving TPU memory")) {
        return NULL;
    }

    return create.buffer;
}

void lumen_tpu_free(void *buffer) {
    PJRT_Buffer_Destroy_Args destroy = {.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE,
                                        .buffer = (PJRT_Buffer *)buffer};

    lumen_pjrt_failed(lumen_pjrt_api->PJRT_Buffer_Destroy(&destroy), "freeing TPU memory");
}
