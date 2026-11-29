/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

// Loads libibverbs.so.1 lazily with dlopen so single-host serving runs on Linux
// hosts without RDMA packages (such as stock JetPack 6 on Jetson Orin) while
// keeping the vendored roce_proxy.c byte-for-byte identical to FlashInfer.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  struct ibv_device** (*get_device_list)(int* num_devices);
  const char* (*get_device_name)(struct ibv_device* device);
  void (*free_device_list)(struct ibv_device** list);
  struct ibv_context* (*open_device)(struct ibv_device* device);
  int (*close_device)(struct ibv_context* context);
  int (*query_port)(struct ibv_context* context, uint8_t port_num,
                    struct _compat_ibv_port_attr* port_attr);
  int (*query_gid)(struct ibv_context* context, uint8_t port_num, int index, union ibv_gid* gid);
  struct ibv_pd* (*alloc_pd)(struct ibv_context* context);
  int (*dealloc_pd)(struct ibv_pd* pd);
  struct ibv_mr* (*reg_mr)(struct ibv_pd* pd, void* addr, size_t length, int access);
  struct ibv_mr* (*reg_mr_iova2)(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova,
                                 unsigned int access);
  int (*dereg_mr)(struct ibv_mr* mr);
  struct ibv_cq* (*create_cq)(struct ibv_context* context, int cqe, void* cq_context,
                              struct ibv_comp_channel* channel, int comp_vector);
  int (*destroy_cq)(struct ibv_cq* cq);
  struct ibv_qp* (*create_qp)(struct ibv_pd* pd, struct ibv_qp_init_attr* qp_init_attr);
  int (*destroy_qp)(struct ibv_qp* qp);
  int (*modify_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask);
  const char* (*wc_status_str)(enum ibv_wc_status status);
} flare_ibv_table_t;

static flare_ibv_table_t flare_ibv;
static pthread_once_t flare_ibv_once = PTHREAD_ONCE_INIT;
static int flare_ibv_ready = 0;
static char flare_ibv_err[512] = {0};

static void* flare_ibv_sym(void* handle, const char* name, const char* version) {
  void* sym = dlvsym(handle, name, version);
  if (sym == NULL) {
    sym = dlsym(handle, name);
  }
  return sym;
}

static void flare_ibv_init(void) {
  // RTLD_GLOBAL allows older provider plugins that omit DT_NEEDED on
  // libibverbs.so.1 to resolve verbs symbols; this translation unit exports
  // no ibv_* symbols of its own.
  void* handle = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (handle == NULL) {
    const char* detail = dlerror();
    snprintf(flare_ibv_err, sizeof(flare_ibv_err),
             "cannot load libibverbs.so.1 (%s); install libibverbs1 and ibverbs-providers for "
             "multi-host RoCE serving",
             detail != NULL ? detail : "unknown dlopen error");
    return;
  }

#define FLARE_LOAD_IBV(field, name, version)                                      \
  do {                                                                            \
    void* sym = flare_ibv_sym(handle, name, version);                             \
    if (sym == NULL) {                                                            \
      snprintf(flare_ibv_err, sizeof(flare_ibv_err),                              \
               "libibverbs.so.1 is missing required symbol %s", name);            \
      dlclose(handle);                                                            \
      return;                                                                     \
    }                                                                             \
    memcpy(&flare_ibv.field, &sym, sizeof(sym));                                  \
  } while (0)

  FLARE_LOAD_IBV(get_device_list, "ibv_get_device_list", "IBVERBS_1.1");
  FLARE_LOAD_IBV(get_device_name, "ibv_get_device_name", "IBVERBS_1.1");
  FLARE_LOAD_IBV(free_device_list, "ibv_free_device_list", "IBVERBS_1.1");
  FLARE_LOAD_IBV(open_device, "ibv_open_device", "IBVERBS_1.1");
  FLARE_LOAD_IBV(close_device, "ibv_close_device", "IBVERBS_1.1");
  FLARE_LOAD_IBV(query_port, "ibv_query_port", "IBVERBS_1.1");
  FLARE_LOAD_IBV(query_gid, "ibv_query_gid", "IBVERBS_1.1");
  FLARE_LOAD_IBV(alloc_pd, "ibv_alloc_pd", "IBVERBS_1.1");
  FLARE_LOAD_IBV(dealloc_pd, "ibv_dealloc_pd", "IBVERBS_1.1");
  FLARE_LOAD_IBV(reg_mr, "ibv_reg_mr", "IBVERBS_1.1");
  FLARE_LOAD_IBV(dereg_mr, "ibv_dereg_mr", "IBVERBS_1.1");
  FLARE_LOAD_IBV(create_cq, "ibv_create_cq", "IBVERBS_1.1");
  FLARE_LOAD_IBV(destroy_cq, "ibv_destroy_cq", "IBVERBS_1.1");
  FLARE_LOAD_IBV(create_qp, "ibv_create_qp", "IBVERBS_1.1");
  FLARE_LOAD_IBV(destroy_qp, "ibv_destroy_qp", "IBVERBS_1.1");
  FLARE_LOAD_IBV(modify_qp, "ibv_modify_qp", "IBVERBS_1.1");
  FLARE_LOAD_IBV(wc_status_str, "ibv_wc_status_str", "IBVERBS_1.1");

#undef FLARE_LOAD_IBV

  void* reg_iova2 = flare_ibv_sym(handle, "ibv_reg_mr_iova2", "IBVERBS_1.8");
  if (reg_iova2 != NULL) {
    memcpy(&flare_ibv.reg_mr_iova2, &reg_iova2, sizeof(reg_iova2));
  }
  flare_ibv_ready = 1;
}

int roce_ensure_libibverbs(char* err, uint64_t err_len) {
  pthread_once(&flare_ibv_once, flare_ibv_init);
  if (!flare_ibv_ready) {
    if (err != NULL && err_len > 0) {
      snprintf(err, (size_t)err_len, "%s", flare_ibv_err);
    }
    return -1;
  }
  return 0;
}

static struct ibv_device** flare_ibv_get_device_list(int* num_devices) {
  if (roce_ensure_libibverbs(NULL, 0) != 0) {
    errno = ENOSYS;
    return NULL;
  }
  return flare_ibv.get_device_list(num_devices);
}

static const char* flare_ibv_get_device_name(struct ibv_device* device) {
  return flare_ibv.get_device_name(device);
}

static void flare_ibv_free_device_list(struct ibv_device** list) {
  flare_ibv.free_device_list(list);
}

static struct ibv_context* flare_ibv_open_device(struct ibv_device* device) {
  return flare_ibv.open_device(device);
}

static int flare_ibv_close_device(struct ibv_context* context) {
  return flare_ibv.close_device(context);
}

static int flare_ibv_query_port(struct ibv_context* context, uint8_t port_num,
                                struct ibv_port_attr* port_attr) {
  struct verbs_context* vctx = verbs_get_ctx_op(context, query_port);
  if (!vctx) {
    memset(port_attr, 0, sizeof(*port_attr));
    return flare_ibv.query_port(context, port_num, (struct _compat_ibv_port_attr*)port_attr);
  }
  return vctx->query_port(context, port_num, port_attr, sizeof(*port_attr));
}

static int flare_ibv_query_gid(struct ibv_context* context, uint8_t port_num, int index,
                               union ibv_gid* gid) {
  return flare_ibv.query_gid(context, port_num, index, gid);
}

static struct ibv_pd* flare_ibv_alloc_pd(struct ibv_context* context) {
  return flare_ibv.alloc_pd(context);
}

static int flare_ibv_dealloc_pd(struct ibv_pd* pd) {
  return flare_ibv.dealloc_pd(pd);
}

static struct ibv_mr* flare_ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length,
                                       unsigned int access) {
#ifdef IBV_ACCESS_OPTIONAL_RANGE
  if ((access & IBV_ACCESS_OPTIONAL_RANGE) != 0) {
    if (flare_ibv.reg_mr_iova2 == NULL) {
      errno = ENOSYS;
      return NULL;
    }
    return flare_ibv.reg_mr_iova2(pd, addr, length, (uintptr_t)addr, access);
  }
#endif
  return flare_ibv.reg_mr(pd, addr, length, (int)access);
}

static int flare_ibv_dereg_mr(struct ibv_mr* mr) {
  return flare_ibv.dereg_mr(mr);
}

static struct ibv_cq* flare_ibv_create_cq(struct ibv_context* context, int cqe, void* cq_context,
                                          struct ibv_comp_channel* channel, int comp_vector) {
  return flare_ibv.create_cq(context, cqe, cq_context, channel, comp_vector);
}

static int flare_ibv_destroy_cq(struct ibv_cq* cq) {
  return flare_ibv.destroy_cq(cq);
}

static struct ibv_qp* flare_ibv_create_qp(struct ibv_pd* pd,
                                          struct ibv_qp_init_attr* qp_init_attr) {
  return flare_ibv.create_qp(pd, qp_init_attr);
}

static int flare_ibv_destroy_qp(struct ibv_qp* qp) {
  return flare_ibv.destroy_qp(qp);
}

static int flare_ibv_modify_qp(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask) {
  return flare_ibv.modify_qp(qp, attr, attr_mask);
}

static const char* flare_ibv_wc_status_str(enum ibv_wc_status status) {
  return flare_ibv.wc_status_str(status);
}

#undef ibv_query_port
#undef ibv_reg_mr

#define ibv_get_device_list flare_ibv_get_device_list
#define ibv_get_device_name flare_ibv_get_device_name
#define ibv_free_device_list flare_ibv_free_device_list
#define ibv_open_device flare_ibv_open_device
#define ibv_close_device flare_ibv_close_device
#define ibv_query_port flare_ibv_query_port
#define ibv_query_gid flare_ibv_query_gid
#define ibv_alloc_pd flare_ibv_alloc_pd
#define ibv_dealloc_pd flare_ibv_dealloc_pd
#define ibv_reg_mr flare_ibv_reg_mr
#define ibv_dereg_mr flare_ibv_dereg_mr
#define ibv_create_cq flare_ibv_create_cq
#define ibv_destroy_cq flare_ibv_destroy_cq
#define ibv_create_qp flare_ibv_create_qp
#define ibv_destroy_qp flare_ibv_destroy_qp
#define ibv_modify_qp flare_ibv_modify_qp
#define ibv_wc_status_str flare_ibv_wc_status_str

// roce_proxy.c defines _GNU_SOURCE itself.
#undef _GNU_SOURCE
#include "roce_proxy.c"
