#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../device/tpu/pjrt.h"

void *lumen_tpu_compile(const char *code, size_t size, int index) {
    if (lumen_tpu_device_count() <= index || index < 0) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "no TPU device %d", index);
        return NULL;
    }
    PJRT_Device_GetDescription_Args describe = {.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE,
                                                .device = lumen_pjrt_devices[index]};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Device_GetDescription(&describe), "describing a TPU device")) {
        return NULL;
    }
    PJRT_DeviceDescription_Id_Args id = {.struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE,
                                         .device_description = describe.device_description};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_DeviceDescription_Id(&id), "describing a TPU device")) {
        return NULL;
    }
    PJRT_Program program = {.struct_size = PJRT_Program_STRUCT_SIZE,
                            .code = (char *)code,
                            .code_size = size,
                            .format = "mlir",
                            .format_size = 4};
    char id_bytes[10];
    size_t id_size = 0;
    for (uint64_t v = (uint64_t)id.id; id_size == 0 || v; v >>= 7) {
        id_bytes[id_size++] = (char)((v & 0x7f) | (v >> 7 ? 0x80 : 0));
    }
    char options[32];
    size_t n = 0;
    options[n++] = 0x1a;
    options[n++] = (char)(13 + id_size);
    options[n++] = 0x20, options[n++] = 0x01, options[n++] = 0x28, options[n++] = 0x01;
    options[n++] = 0x4a;
    options[n++] = (char)(7 + id_size);
    options[n++] = 0x08, options[n++] = 0x01, options[n++] = 0x10, options[n++] = 0x01;
    options[n++] = 0x1a;
    options[n++] = (char)(1 + id_size);
    options[n++] = 0x08;
    memcpy(options + n, id_bytes, id_size);
    n += id_size;
    PJRT_Client_Compile_Args compile = {.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
                                        .client = lumen_pjrt_client,
                                        .program = &program,
                                        .compile_options = options,
                                        .compile_options_size = n};
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Client_Compile(&compile), "compiling a TPU program")) {
        return NULL;
    }
    return compile.executable;
}

static PJRT_Buffer *upload(int index, const void *data, PJRT_Buffer_Type type, const int64_t *dims, size_t num_dims) {
    PJRT_Client_BufferFromHostBuffer_Args create = {
        .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
        .client = lumen_pjrt_client,
        .data = data,
        .type = type,
        .dims = dims,
        .num_dims = num_dims,
        .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
        .device = lumen_pjrt_devices[index],
    };
    if (lumen_pjrt_failed(lumen_pjrt_api->PJRT_Client_BufferFromHostBuffer(&create), "copying to the TPU") ||
        lumen_pjrt_awaited(create.done_with_host_buffer, "copying to the TPU")) {
        return NULL;
    }
    return create.buffer;
}

#define SCALARS 1024
#define CACHED 256
static struct {
    PJRT_Buffer *buffer;
    int index;
    size_t count;
    int32_t values[SCALARS];
} scalar_buffers[CACHED];
static size_t next_scalar_buffer;
static pthread_mutex_t scalars_lock = PTHREAD_MUTEX_INITIALIZER;

static PJRT_Buffer *scalars_buffer(int index, const int32_t *scalars, size_t count, int *owned) {
    int64_t length = (int64_t)count;
    *owned = count > SCALARS;
    if (*owned) {
        return upload(index, scalars, PJRT_Buffer_Type_S32, &length, 1);
    }
    pthread_mutex_lock(&scalars_lock);
    PJRT_Buffer *buffer = NULL;
    for (size_t i = 0; i < CACHED && !buffer; i++) {
        if (scalar_buffers[i].buffer && scalar_buffers[i].index == index && scalar_buffers[i].count == count &&
            memcmp(scalar_buffers[i].values, scalars, count * sizeof *scalars) == 0) {
            buffer = scalar_buffers[i].buffer;
        }
    }
    if (!buffer && (buffer = upload(index, scalars, PJRT_Buffer_Type_S32, &length, 1))) {
        size_t i = next_scalar_buffer++ % CACHED;
        if (scalar_buffers[i].buffer) {
            lumen_tpu_free(scalar_buffers[i].buffer);
        }
        scalar_buffers[i].buffer = buffer;
        scalar_buffers[i].index = index;
        scalar_buffers[i].count = count;
        memcpy(scalar_buffers[i].values, scalars, count * sizeof *scalars);
    }
    pthread_mutex_unlock(&scalars_lock);
    return buffer;
}

int lumen_tpu_run(void *executable,
                  int index,
                  const int32_t *scalars,
                  size_t count,
                  const void *host,
                  size_t nbytes,
                  size_t lanes,
                  void **buffers,
                  size_t num_buffers,
                  size_t num_written) {
    if (lumen_tpu_device_count() <= index || index < 0) {
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "no TPU device %d", index);
        return 1;
    }
    PJRT_Buffer **args = malloc((2 + num_buffers) * sizeof *args);
    PJRT_Buffer **results = calloc(num_written ? num_written : 1, sizeof *results);
    if (!args || !results) {
        free(args);
        free(results);
        snprintf(lumen_pjrt_error, sizeof lumen_pjrt_error, "out of host memory running a TPU program");
        return 1;
    }
    size_t num_args = 0;
    int owned;
    if (!(args[num_args++] = scalars_buffer(index, scalars, count, &owned))) {
        free(args);
        free(results);
        return 1;
    }
    int64_t rows[3] = {(int64_t)(nbytes / (lanes * 4)), 1, (int64_t)lanes};
    if (nbytes && !(args[num_args++] = upload(index, host, PJRT_Buffer_Type_U32, rows, 3))) {
        if (owned) {
            lumen_tpu_free(args[0]);
        }
        free(args);
        free(results);
        return 1;
    }
    size_t first = num_args;
    for (size_t i = 0; i < num_buffers; i++) {
        args[num_args++] = (PJRT_Buffer *)buffers[i];
    }
    PJRT_Buffer *const *lists = args;
    PJRT_ExecuteOptions options = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE};
    PJRT_LoadedExecutable_Execute_Args execute = {.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
                                                  .executable = (PJRT_LoadedExecutable *)executable,
                                                  .options = &options,
                                                  .argument_lists = &lists,
                                                  .num_devices = 1,
                                                  .num_args = num_args,
                                                  .output_lists = &results};
    int bad = lumen_pjrt_failed(lumen_pjrt_api->PJRT_LoadedExecutable_Execute(&execute), "running a TPU program");
    for (size_t i = owned ? 0 : 1; i < first; i++) {
        lumen_tpu_free(args[i]);
    }
    if (!bad) {
        // The first `num_written` buffers were donated: each handle is spent and the run's result takes its place.
        for (size_t i = 0; i < num_written; i++) {
            lumen_tpu_free(buffers[i]);
            buffers[i] = results[i];
        }
    }
    free(args);
    free(results);
    return bad;
}
