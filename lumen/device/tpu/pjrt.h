// State and helpers the TPU shim's files share: the PJRT API libtpu exports, its client and devices, and the last
// error's message.

#ifndef LUMEN_PJRT_H
#define LUMEN_PJRT_H

#include <stddef.h>
#include <stdint.h>

#include "pjrt_c_api.h"

extern const PJRT_Api *lumen_pjrt_api;
extern PJRT_Client *lumen_pjrt_client;
extern PJRT_Device *const *lumen_pjrt_devices;
extern char lumen_pjrt_error[1024];

#define HAS(field) \
    (offsetof(PJRT_Api, field) + sizeof(lumen_pjrt_api->field) <= lumen_pjrt_api->struct_size && lumen_pjrt_api->field)

// Records `e`'s message, prefixed by `what`, and frees it; whether there was an error.
int lumen_pjrt_failed(PJRT_Error *e, const char *what);

// Awaits and frees `event`; whether it failed.
int lumen_pjrt_awaited(PJRT_Event *event, const char *what);

int lumen_tpu_device_count(void);
void lumen_tpu_free(void *buffer);

// Bytes per row of a TPU buffer, `uint32[rows, 1, 128]`.
#define ROW 512

#endif
