#ifndef K3_RUNTIME_H
#define K3_RUNTIME_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct k3_runtime k3_runtime;
int                       k3_runtime_open(const char * model_path, k3_runtime ** out);
int                       k3_runtime_experts(k3_runtime *, int layer);
int                       k3_runtime_layout(k3_runtime *, int layer, size_t sizes[3]);
void *                    k3_runtime_alloc(k3_runtime *, size_t bytes);
void                      k3_runtime_free(k3_runtime *, void * base);
int  k3_runtime_read(k3_runtime *, int layer, int expert, void * const dest[3], const size_t sizes[3]);
void k3_runtime_close(k3_runtime *);
#ifdef __cplusplus
}
#endif
#endif
