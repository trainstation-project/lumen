#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pjrt.h"

const PJRT_Api *lumen_pjrt_api;
PJRT_Client *lumen_pjrt_client;
PJRT_Device *const *lumen_pjrt_devices;
static size_t device_count;
char lumen_pjrt_error[1024];
static pthread_once_t once = PTHREAD_ONCE_INIT;
static atomic_int opened;

int lumen_pjrt_failed(PJRT_Error *e, const char *what) {
    if (!e) {
        return 0;
    }
    PJRT_Error_Message_Args message = {.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = e};
    lumen_pjrt_api->PJRT_Error_Message(&message);
    snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "%s: %.*s", what, (int)message.message_size, message.message);
    PJRT_Error_Destroy_Args destroy = {.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = e};
    lumen_pjrt_api->PJRT_Error_Destroy(&destroy);
    return 1;
}

int lumen_pjrt_awaited(PJRT_Event *event, const char *what) {
    if (!event) {
        return 0;
    }
    PJRT_Event_Await_Args await = {.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = event};
    int bad = lumen_pjrt_failed(lumen_pjrt_api->PJRT_Event_Await(&await), what);
    PJRT_Event_Destroy_Args destroy = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = event};
    lumen_pjrt_api->PJRT_Event_Destroy(&destroy);
    return bad;
}

static void initialize(void) {
    atomic_store(&opened, 1);
    const char *path = getenv("TPU_LIBRARY_PATH");
    if (!path || !*path) {
        path = "libtpu.so";
    }
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        snprintf(lumen_pjrt_error,
                 sizeof lumen_pjrt_error,
                 "loading %s (set TPU_LIBRARY_PATH to libtpu.so): %s",
                 path,
                 dlerror());
        return;
    }
    const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(library, "GetPjrtApi");
    if (!get || !(lumen_pjrt_api = get())) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "%s has no PJRT API (GetPjrtApi)", path);
        lumen_pjrt_api = NULL;
        return;
    }
    if (!(HAS(PJRT_Error_Message) && HAS(PJRT_Error_Destroy) && HAS(PJRT_Event_Await) && HAS(PJRT_Event_Destroy) &&
          HAS(PJRT_Client_Create) && HAS(PJRT_Client_AddressableDevices) &&
          HAS(PJRT_Client_CreateUninitializedBuffer) && HAS(PJRT_Buffer_CopyRawToHost) && HAS(PJRT_Buffer_Destroy) &&
          HAS(PJRT_Client_Compile) && HAS(PJRT_Client_BufferFromHostBuffer) && HAS(PJRT_LoadedExecutable_Execute) &&
          HAS(PJRT_Buffer_ReadyEvent) && HAS(PJRT_Device_GetDescription) && HAS(PJRT_DeviceDescription_Id))) {
        snprintf(lumen_pjrt_error,
                 sizeof lumen_pjrt_error,
                 "%s's PJRT API (%d.%d) lacks a function lumen needs",
                 path,
                 lumen_pjrt_api->pjrt_api_version.major_version,
                 lumen_pjrt_api->pjrt_api_version.minor_version);
        lumen_pjrt_api = NULL;
        return;
    }
    if (HAS(PJRT_Plugin_Initialize)) {
        PJRT_Plugin_Initialize_Args args = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
        if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Plugin_Initialize(&args), "initializing libtpu")) {
            return;
        }
    }
    PJRT_Client_Create_Args create = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Client_Create(&create), "creating the TPU lumen_pjrt_client")) {
        return;
    }
    PJRT_Client_AddressableDevices_Args addressable = {.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
                                                       .client = create.client};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Client_AddressableDevices(&addressable),
                          "listing the TPU lumen_pjrt_devices")) {
        return;
    }
    lumen_pjrt_client = create.client;
    lumen_pjrt_devices = addressable.addressable_devices;
    device_count = addressable.num_addressable_devices;
}

int lumen_tpu_opened(void) { return atomic_load(&opened); }

int lumen_tpu_device_count(void) {
    pthread_once(&once, initialize);
    return lumen_pjrt_client ? (int)device_count : 0;
}

const char *lumen_tpu_error(void) {
    pthread_once(&once, initialize);
    return lumen_pjrt_error;
}

int lumen_tpu_memory(int index, int64_t *in_use, int64_t *limit) {
    if (lumen_tpu_device_count() <= index || index < 0 || !HAS(PJRT_Device_MemoryStats)) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "no memory statistics for TPU device %d", index);
        return 1;
    }
    PJRT_Device_MemoryStats_Args stats = {.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE,
                                          .device = lumen_pjrt_devices[index]};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Device_MemoryStats(&stats), "reading TPU memory statistics")) {
        return 1;
    }
    *in_use = stats.bytes_in_use;
    *limit = stats.bytes_limit;
    return 0;
}

int lumen_tpu_kind(int index, char *dst, size_t size) {
    if (lumen_tpu_device_count() <= index || index < 0 || !HAS(PJRT_DeviceDescription_Kind)) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "no kind for TPU device %d", index);
        return 1;
    }
    PJRT_Device_GetDescription_Args describe = {.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE,
                                                .device = lumen_pjrt_devices[index]};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Device_GetDescription(&describe), "describing a TPU device")) {
        return 1;
    }
    PJRT_DeviceDescription_Kind_Args kind = {.struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE,
                                             .device_description = describe.device_description};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_DeviceDescription_Kind(&kind), "naming a TPU device")) {
        return 1;
    }
    snprintf(dst, size, "%.*s", (int)kind.device_kind_size, kind.device_kind);
    return 0;
}
