// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack/pack_qu4b32sf16z8_qi4b32sf16.h"
#include "skl-test-driver.h"
#include "skl.h"
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#define n0 dst_n0
#define n1 dst_n1
#define csb2_bytes dst_cs2_bytes

#if !defined(__riscv_zve32x)
#error This file requires the Zve32x extension
#endif

#define TEST                                                                   \
  PACK_QU4B32SF16Z8_QI4B32SF16_DEFAULTS,                                       \
      .steps = {                                                               \
          .init = pack_qu4b32sf16z8_qi4b32sf16_init,                           \
          .warmup = NULL,                                                      \
          .execute = execute,                                                  \
          .verify = pack_qu4b32sf16z8_qi4b32sf16_verify,                       \
          .report = pack_qu4b32sf16z8_qi4b32sf16_test_report,                  \
          .cleanup = pack_qu4b32sf16z8_qi4b32sf16_cleanup,                     \
  }

#define BENCH                                                                  \
  PACK_QU4B32SF16Z8_QI4B32SF16_DEFAULTS,                                       \
      .steps = {                                                               \
          .init = pack_qu4b32sf16z8_qi4b32sf16_init,                           \
          .warmup = execute,                                                   \
          .execute = execute,                                                  \
          .verify = NULL,                                                      \
          .report = pack_qu4b32sf16z8_qi4b32sf16_benchmark_report,             \
          .cleanup = pack_qu4b32sf16z8_qi4b32sf16_cleanup,                     \
  }

typedef enum {
  N_LITERAL = 0,
  N_HALF_N0,
  N_HALF_N0_PLUS_1,
  N_N0_MINUS_1,
  N_N0,
  N_N0_PLUS_1,
  N_2N0_PLUS_1,
} n_mode_t;

typedef struct {
  pack_qu4b32sf16z8_qi4b32sf16_t base;
  n_mode_t n_mode;
} pack_q4_rvv_case_t;

static void execute(skl_test_t *t);

// clang-format off
static pack_q4_rvv_case_t cases[] = {
#ifdef SKL_ENABLE_BENCHMARKS
    {{BENCH, .k = 1024, .n = 128}, N_LITERAL},
    {{BENCH, .k = 4096, .n = 256}, N_LITERAL},
#endif // SKL_ENABLE_BENCHMARKS

#ifdef SKL_ENABLE_TESTS
    /* Zero dimensions */
    {{TEST, .k = 0,  .n = 0}, N_N0},
    {{TEST, .k = 32, .n = 0}, N_LITERAL},
    {{TEST, .k = 0,  .n = 0}, N_LITERAL},

    /* Dense panel boundary widths relative to runtime n0 = VLMAX(e8m1) */
    {{TEST, .k = 32,  .n = 1}, N_LITERAL},
    {{TEST, .k = 32},          N_HALF_N0},
    {{TEST, .k = 32},          N_HALF_N0_PLUS_1},
    {{TEST, .k = 32},          N_N0_MINUS_1},
    {{TEST, .k = 64},          N_N0},
    {{TEST, .k = 96},          N_N0_PLUS_1},
    {{TEST, .k = 256},         N_2N0_PLUS_1},

    /* Non-dense source and destination strides + guard checks */
    {{TEST, .k = 32,  .n = 1, .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_LITERAL},
    {{TEST, .k = 32,          .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_HALF_N0},
    {{TEST, .k = 32,          .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_HALF_N0_PLUS_1},
    {{TEST, .k = 32,          .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_N0_MINUS_1},
    {{TEST, .k = 64,          .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_N0},
    {{TEST, .k = 96,          .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_N0_PLUS_1},
    {{TEST, .k = 256,         .src_pad_bytes = 6, .dst_pad_bytes = 16}, N_2N0_PLUS_1},

    /* All 256 nibble pairs & tail high-half zero-padding */
    {{TEST, .k = 512, .pattern = PACK_Q4_PATTERN_ALL_NIBBLES}, N_N0},
    {{TEST, .k = 512, .pattern = PACK_Q4_PATTERN_ALL_NIBBLES}, N_HALF_N0},

    /* Distinct K halves, columns, K blocks, and special FP16 scale bits */
    {{TEST, .k = 64, .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES}, N_N0},
    {{TEST, .k = 64, .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES}, N_N0_MINUS_1},
    {{TEST, .k = 64, .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES}, N_N0_PLUS_1},

    /* Partitioned N-panel and K-block weight repacking */
    {{TEST, .k = 96,  .partition_n_nth = 2}, N_N0_PLUS_1},
    {{TEST, .k = 128, .partition_n_nth = 2}, N_2N0_PLUS_1},
    {{TEST, .k = 128, .partition_n_nth = 4}, N_2N0_PLUS_1},
    {{TEST, .k = 96,  .partition_k_nth = 2}, N_N0_PLUS_1},
    {{TEST, .k = 160, .partition_k_nth = 3}, N_2N0_PLUS_1},
    {{TEST, .k = 64,  .partition_k_nth = 4}, N_N0},
    {{TEST, .k = 160, .partition_n_nth = 2, .partition_k_nth = 3}, N_2N0_PLUS_1},
    {{TEST, .k = 160, .src_pad_bytes = 6, .dst_pad_bytes = 16,
      .partition_n_nth = 2, .partition_k_nth = 3}, N_2N0_PLUS_1},

    /* Unaligned src/dst pointers and strides fallback */
    {{TEST, .k = 64, .src_offset_bytes = 1}, N_N0_PLUS_1},
    {{TEST, .k = 64, .src_pad_bytes = 1}, N_N0_PLUS_1},
    {{TEST, .k = 64, .dst_offset_bytes = 1}, N_N0},
    {{TEST, .k = 64, .dst_offset_bytes = 2}, N_N0_PLUS_1},
    {{TEST, .k = 64, .dst_offset_bytes = 3}, N_2N0_PLUS_1},
    {{TEST, .k = 64, .dst_pad_bytes = 1}, N_2N0_PLUS_1},
    {{TEST, .k = 64, .dst_pad_bytes = 2}, N_2N0_PLUS_1},
    {{TEST, .k = 64, .src_offset_bytes = 1, .dst_offset_bytes = 3,
      .src_pad_bytes = 3, .dst_pad_bytes = 5,
      .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES}, N_N0_PLUS_1},
#endif // SKL_ENABLE_TESTS
};
// clang-format on

static skl_test_suite_t suite = {.name =
                                     "skl_pack_qu4b32sf16z8_qi4b32sf16_zve32x",
                                 .num_tests = sizeof(cases) / sizeof(cases[0]),
                                 .test_size = sizeof(pack_q4_rvv_case_t),
                                 .tests = cases};

static void execute(skl_test_t *t) {
  const pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (const pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;
  if (h->partition_n_nth == 0 && h->partition_k_nth == 0) {
    skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
        h->k, h->n, h->ctx.src, h->ctx.src_cs1_bytes, h->ctx.dst,
        h->ctx.csb2_bytes);
    return;
  }

  const size_t qblock_len = 32;
  const size_t src_record_bytes = sizeof(uint16_t) + qblock_len / 2;
  const size_t n_nth = h->partition_n_nth > 0 ? h->partition_n_nth : 1;
  const size_t k_nth = h->partition_k_nth > 0 ? h->partition_k_nth : 1;
  const size_t panels = h->ctx.n1;
  const size_t kb_count = h->ctx.k1;

  for (size_t ith_n = 0; ith_n < n_nth; ++ith_n) {
    const size_t rem_n = panels % n_nth;
    const size_t panel_begin =
        ith_n * (panels / n_nth) + (ith_n < rem_n ? ith_n : rem_n);
    const size_t panel_count = panels / n_nth + (ith_n < rem_n ? 1 : 0);
    if (panel_count == 0) {
      continue;
    }
    const size_t n_begin = panel_begin * h->n0;
    const size_t n_rem = h->n - n_begin;
    const size_t n_max = panel_count * h->n0;
    const size_t n_sub = n_rem < n_max ? n_rem : n_max;

    for (size_t ith_k = 0; ith_k < k_nth; ++ith_k) {
      const size_t rem_k = kb_count % k_nth;
      const size_t kb_begin =
          ith_k * (kb_count / k_nth) + (ith_k < rem_k ? ith_k : rem_k);
      const size_t kb_sub = kb_count / k_nth + (ith_k < rem_k ? 1 : 0);
      if (kb_sub == 0) {
        continue;
      }
      const uint8_t *const src_sub = h->ctx.src +
                                     n_begin * h->ctx.src_cs1_bytes +
                                     kb_begin * src_record_bytes;
      uint8_t *const dst_sub = h->ctx.dst + panel_begin * h->ctx.csb2_bytes +
                               kb_begin * h->ctx.record_bytes;
      skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
          kb_sub * qblock_len, n_sub, src_sub, h->ctx.src_cs1_bytes, dst_sub,
          h->ctx.csb2_bytes);
    }
  }
}

int main(void) {
  const size_t hw_n0 = __riscv_vsetvlmax_e8m1();
  for (size_t i = 0; i < suite.num_tests; ++i) {
    pack_qu4b32sf16z8_qi4b32sf16_t *h = &cases[i].base;
    h->n0 = hw_n0;
    switch (cases[i].n_mode) {
    case N_LITERAL:
      break;
    case N_HALF_N0:
      h->n = hw_n0 / 2;
      break;
    case N_HALF_N0_PLUS_1:
      h->n = hw_n0 / 2 + 1;
      break;
    case N_N0_MINUS_1:
      h->n = hw_n0 - 1;
      break;
    case N_N0:
      h->n = hw_n0;
      break;
    case N_N0_PLUS_1:
      h->n = hw_n0 + 1;
      break;
    case N_2N0_PLUS_1:
      h->n = 2 * hw_n0 + 1;
      break;
    }
  }
  return skl_test_driver_run_suite(&suite);
}
