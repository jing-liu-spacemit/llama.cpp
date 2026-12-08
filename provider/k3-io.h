#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct k3_io;
int    k3_io_open(const char * bdf, const char * serial, const char * eui, uint64_t end, struct k3_io ** out);
int    k3_io_read(struct k3_io *, const uint64_t offsets[3], void * const dest[3], const size_t sizes[3]);
void   k3_io_close(struct k3_io *);
void * k3_io_alloc(size_t bytes);
void   k3_io_free(void * p);
#ifdef __cplusplus
}
#endif
