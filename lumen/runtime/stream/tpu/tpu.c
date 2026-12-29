#include "../../../device/tpu/pjrt.h"

int lumen_tpu_wait(void *buffer) {
    PJRT_Buffer_ReadyEvent_Args ready = {.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE,
                                         .buffer = (PJRT_Buffer *)buffer};
    return lumen_pjrt_failed(lumen_pjrt_api->PJRT_Buffer_ReadyEvent(&ready), "waiting for a TPU program") ||
           lumen_pjrt_awaited(ready.event, "waiting for a TPU program");
}
