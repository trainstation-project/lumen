#include <stdio.h>

#include "../../device/tpu/pjrt.h"
#include "../../device/tpu/profiler_c_api.h"

typedef struct {
    PJRT_Extension_Base base;
    PLUGIN_Profiler_Api *profiler_api;
    int64_t traceme_context_id;
} PJRT_Profiler_Extension;

static PLUGIN_Profiler *profiler;

static int profiler_failed(const PLUGIN_Profiler_Api *p, PLUGIN_Profiler_Error *e, const char *what) {
    if (!e) {
        return 0;
    }
    PLUGIN_Profiler_Error_Message_Args message = {.struct_size = PLUGIN_Profiler_Error_Message_Args_STRUCT_SIZE,
                                                  .error = e};
    p->error_message(&message);
    snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "%s: %.*s", what, (int)message.message_size, message.message);
    PLUGIN_Profiler_Error_Destroy_Args destroy = {.struct_size = PLUGIN_Profiler_Error_Destroy_Args_STRUCT_SIZE,
                                                  .error = e};
    p->error_destroy(&destroy);
    return 1;
}

static const PLUGIN_Profiler_Api *profiler_api(void) {
    if (!lumen_tpu_device_count()) {
        return NULL;
    }
    for (const PJRT_Extension_Base *e = lumen_pjrt_api->extension_start; e; e = e->next) {
        if (e->type == PJRT_Extension_Type_Profiler) {
            return ((const PJRT_Profiler_Extension *)e)->profiler_api;
        }
    }
    snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "libtpu has no profiler (PJRT's profiler extension)");
    return NULL;
}

int lumen_tpu_profiler_start(void) {
    const PLUGIN_Profiler_Api *p = profiler_api();
    if (!p) {
        return 1;
    }
    PLUGIN_Profiler_Create_Args create = {.struct_size = PLUGIN_Profiler_Create_Args_STRUCT_SIZE, .options = ""};
    if (profiler_failed(p, p->create(&create), "creating the TPU profiler")) {
        return 1;
    }
    profiler = create.profiler;
    PLUGIN_Profiler_Start_Args start = {.struct_size = PLUGIN_Profiler_Start_Args_STRUCT_SIZE, .profiler = profiler};
    return profiler_failed(p, p->start(&start), "starting the TPU profiler");
}

int lumen_tpu_profiler_stop(const uint8_t **data, size_t *size) {
    const PLUGIN_Profiler_Api *p = profiler_api();
    PLUGIN_Profiler_Stop_Args stop = {.struct_size = PLUGIN_Profiler_Stop_Args_STRUCT_SIZE, .profiler = profiler};
    if (profiler_failed(p, p->stop(&stop), "stopping the TPU profiler")) {
        return 1;
    }
    PLUGIN_Profiler_CollectData_Args collect = {.struct_size = PLUGIN_Profiler_CollectData_Args_STRUCT_SIZE,
                                                .profiler = profiler};
    if (profiler_failed(p, p->collect_data(&collect), "collecting the TPU profile")) {
        return 1;
    }
    *data = collect.buffer;
    *size = collect.buffer_size_in_bytes ? collect.buffer_size_in_bytes - 1 : 0;
    return 0;
}

void lumen_tpu_profiler_free(void) {
    const PLUGIN_Profiler_Api *p = profiler_api();
    PLUGIN_Profiler_Destroy_Args destroy = {.struct_size = PLUGIN_Profiler_Destroy_Args_STRUCT_SIZE,
                                            .profiler = profiler};
    profiler_failed(p, p->destroy(&destroy), "freeing the TPU profiler");
    profiler = NULL;
}
