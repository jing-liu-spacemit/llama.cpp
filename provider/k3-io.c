#define _GNU_SOURCE
#include "k3-io.h"
#define K3_SECTOR 512u
#define K3_PARTS  3

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <rte_eal.h>
#include <spdk/env.h>
#include <spdk/nvme.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MIB        (1024u * 1024u)
#define DMA_ALIGN  4096u
#define READ_DEPTH 16u
#define TIMEOUT_NS UINT64_C(10000000000)

struct k3_io {
    struct spdk_nvme_ctrlr * ctrl;
    struct spdk_nvme_ns *    ns;
    struct spdk_nvme_qpair * qpair;
    uint32_t                 chunk;
};

// EAL retains its original PCI allowlist until process exit.
static bool eal_finished;

static uint64_t monotonic_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        abort();
    }
    return UINT64_C(1000000000) * (uint64_t) t.tv_sec + (uint64_t) t.tv_nsec;
}

static int hex_digit(char ch) {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    return -1;
}

static bool parse_eui(const char * text, uint8_t bytes[8]) {
    if (!text || strlen(text) != 16) {
        return false;
    }
    unsigned nonzero = 0;
    for (unsigned i = 0; i < 8; ++i) {
        int hi = hex_digit(text[2 * i]), lo = hex_digit(text[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        bytes[i] = (uint8_t) (16 * hi + lo);
        nonzero |= bytes[i];
    }
    return nonzero != 0;
}

int k3_io_open(const char * bdf, const char * serial, const char * eui_text, uint64_t end, struct k3_io ** out) {
    struct spdk_pci_addr target;
    uint8_t              eui[8];
    char                 canonical[32];
    if (spdk_pci_addr_parse(&target, bdf) || spdk_pci_addr_fmt(canonical, sizeof(canonical), &target) ||
        strcmp(canonical, bdf) || !parse_eui(eui_text, eui) || strlen(serial) > 20) {
        return -EINVAL;
    }
    if (eal_finished) {
        return -ENOTSUP;
    }
    int cpu = sched_getcpu();
    if (cpu < 0 || cpu >= 64) {
        return -ERANGE;
    }
    char mask[32];
    snprintf(mask, sizeof(mask), "0x%" PRIx64, UINT64_C(1) << cpu);
    struct spdk_env_opts env = { .opts_size = sizeof(env) };
    spdk_env_opts_init(&env);
    env.name           = "k3-runtime";
    env.core_mask      = mask;
    env.main_core      = cpu;
    env.pci_allowed    = &target;
    env.num_pci_addr   = 1;
    env.hugedir        = "/dev/hugepages";
    struct k3_io * dev = calloc(1, sizeof(*dev));
    if (!dev) {
        return -ENOMEM;
    }
    int result = spdk_env_init(&env);
    if (result < 0) {
        free(dev);
        return result;
    }
    /* This runtime owns the process-wide EAL initialization. */
    struct spdk_nvme_transport_id tr = { 0 };
    spdk_nvme_trid_populate_transport(&tr, SPDK_NVME_TRANSPORT_PCIE);
    snprintf(tr.traddr, sizeof(tr.traddr), "%s", canonical);
    struct spdk_nvme_ctrlr_opts opts;
    spdk_nvme_ctrlr_get_default_ctrlr_opts(&opts, sizeof(opts));
    opts.admin_timeout_ms         = 5000;
    struct spdk_nvme_ctrlr * ctrl = spdk_nvme_connect(&tr, &opts, sizeof(opts));
    int                      rc   = -ENODEV;
    if (!ctrl) {
        goto cleanup;
    }
    struct spdk_pci_device * pci = spdk_nvme_ctrlr_get_pci_device(ctrl);
    if (!pci) {
        goto cleanup;
    }
    struct spdk_pci_addr                actual = spdk_pci_device_get_addr(pci);
    const struct spdk_nvme_ctrlr_data * id     = spdk_nvme_ctrlr_get_data(ctrl);
    char                                padded[sizeof(id->sn)];
    memset(padded, ' ', sizeof(padded));
    memcpy(padded, serial, strlen(serial));
    if (spdk_pci_addr_compare(&actual, &target) || memcmp(id->sn, padded, sizeof(padded))) {
        goto cleanup;
    }
    struct spdk_nvme_ns * ns = spdk_nvme_ctrlr_get_ns(ctrl, 1);
    if (!ns || !spdk_nvme_ns_is_active(ns) || spdk_nvme_ns_get_id(ns) != 1 ||
        memcmp(&spdk_nvme_ns_get_data(ns)->eui64, eui, sizeof(eui))) {
        goto cleanup;
    }
    rc           = -ERANGE;
    uint32_t max = spdk_nvme_ns_get_max_io_xfer_size(ns);
    if (spdk_nvme_ns_get_sector_size(ns) != K3_SECTOR || spdk_nvme_ns_get_md_size(ns) ||
        spdk_nvme_ns_get_num_sectors(ns) < end / K3_SECTOR || max < K3_SECTOR) {
        goto cleanup;
    }
    dev->qpair = spdk_nvme_ctrlr_alloc_io_qpair(ctrl, NULL, 0);
    if (!dev->qpair) {
        rc = -ENOMEM;
        goto cleanup;
    }
    dev->ns    = ns;
    dev->ctrl  = ctrl;
    *out       = dev;
    dev->chunk = (max < MIB ? max : MIB) / K3_SECTOR * K3_SECTOR;
    return 0;

cleanup:
    if (ctrl) {
        if (spdk_nvme_detach(ctrl)) {
            abort();
        }
    }
    spdk_env_fini();
    if (rte_eal_cleanup() != 0) {
        abort();
    }
    eal_finished = true;
    free(dev);
    return rc;
}

struct completions {
    unsigned inflight;
    int      error;
};

static void complete(void * context, const struct spdk_nvme_cpl * cpl) {
    struct completions * state = context;
    --state->inflight;
    if (spdk_nvme_cpl_is_error(cpl)) {
        state->error = -EIO;
    }
}

static void poll_queue(struct k3_io * dev, uint64_t start) {
    if (spdk_nvme_qpair_process_completions(dev->qpair, 0) < 0 || monotonic_ns() - start > TIMEOUT_NS) {
        /* Returning would release caller-owned memory with DMA still outstanding. */
        fputs("k3-stream: lost NVMe completion; refusing to release active DMA slots\n", stderr);
        abort();
    }
}

int k3_io_read(struct k3_io * dev, const uint64_t offsets[3], void * const dests[3], const size_t sizes[3]) {
    uint64_t           start = monotonic_ns();
    struct completions state = { 0 };
    for (unsigned k = 0; k < K3_PARTS && !state.error; ++k) {
        uint64_t  offset    = offsets[k];
        uint8_t * dest      = dests[k];
        size_t    remaining = sizes[k];
        while (remaining && !state.error) {
            if (state.inflight == READ_DEPTH) {
                poll_queue(dev, start);
                continue;
            }
            uint32_t n  = remaining < dev->chunk ? (uint32_t) remaining : dev->chunk;
            int      rc = spdk_nvme_ns_cmd_read(dev->ns, dev->qpair, dest, offset / K3_SECTOR, n / K3_SECTOR, complete,
                                                &state, 0);
            if (rc) {
                if (rc == -ENOMEM && state.inflight) {
                    poll_queue(dev, start);
                    continue;
                }
                state.error = rc;
                break;
            }
            ++state.inflight;
            remaining -= n;
            dest += n;
            offset += n;
        }
    }
    while (state.inflight) {
        poll_queue(dev, start);
    }
    return state.error;
}

void k3_io_close(struct k3_io * dev) {
    if (!dev) {
        return;
    }
    if (spdk_nvme_ctrlr_free_io_qpair(dev->qpair) || spdk_nvme_detach(dev->ctrl)) {
        abort();
    }
    spdk_env_fini();
    if (rte_eal_cleanup() != 0) {
        abort();
    }
    eal_finished = true;
    free(dev);
}

void * k3_io_alloc(size_t bytes) {
    return spdk_dma_zmalloc(bytes, DMA_ALIGN, NULL);
}

void k3_io_free(void * p) {
    spdk_dma_free(p);
}
