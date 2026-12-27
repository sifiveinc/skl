// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack/pack_qu4b32sf16z8_qi4b32sf16.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <stddef.h>
#include <stdint.h>

#define n0 dst_n0
#define n1 dst_n1
#define csb2_bytes dst_cs2_bytes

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

static void execute(skl_test_t *t);

// clang-format off
static pack_qu4b32sf16z8_qi4b32sf16_t tests[] = {
#ifdef SKL_ENABLE_BENCHMARKS
    {BENCH, .k = 256, .n = 64, .dst_n0 = 16},
#endif // SKL_ENABLE_BENCHMARKS

#ifdef SKL_ENABLE_TESTS
    /* Zero dimensions */
    {TEST, .k = 0,  .n = 16, .dst_n0 = 16},
    {TEST, .k = 32, .n = 0,  .dst_n0 = 16},
    {TEST, .k = 0,  .n = 0, .dst_n0 = 16},

    /* Multiple panel widths n0 = 2, 6, 8, 10, 16, 32 */
    {TEST, .k = 32,  .n = 1,  .dst_n0 = 2},
    {TEST, .k = 64,  .n = 2,  .n0 = 2},
    {TEST, .k = 96,  .n = 3,  .n0 = 2,  .src_pad_bytes = 6, .dst_pad_bytes = 16},
    {TEST, .k = 32,  .n = 3,  .n0 = 6},
    {TEST, .k = 32,  .n = 4,  .n0 = 6},
    {TEST, .k = 64,  .n = 6,  .n0 = 6,  .src_pad_bytes = 6, .dst_pad_bytes = 16},
    {TEST, .k = 32,  .n = 5,  .n0 = 8},
    {TEST, .k = 96,  .n = 9,  .n0 = 8,  .src_pad_bytes = 6, .dst_pad_bytes = 16},
    {TEST, .k = 64,  .n = 11, .n0 = 10},
    {TEST, .k = 32,  .n = 1,  .n0 = 16},
    {TEST, .k = 32,  .n = 8,  .n0 = 16},
    {TEST, .k = 32,  .n = 9,  .n0 = 16},
    {TEST, .k = 32,  .n = 15, .n0 = 16},
    {TEST, .k = 64,  .n = 16, .n0 = 16},
    {TEST, .k = 96,  .n = 17, .n0 = 16, .src_pad_bytes = 6, .dst_pad_bytes = 16},
    {TEST, .k = 256, .n = 33, .n0 = 16, .src_pad_bytes = 6, .dst_pad_bytes = 16},
    {TEST, .k = 32,  .n = 17, .n0 = 32},
    {TEST, .k = 64,  .n = 33, .n0 = 32, .src_pad_bytes = 6, .dst_pad_bytes = 16},

    /* All 256 signed int4 nibble pairs & zero-padded high half */
    {TEST, .k = 512, .n = 2,  .n0 = 2,  .pattern = PACK_Q4_PATTERN_ALL_NIBBLES},
    {TEST, .k = 512, .n = 1,  .n0 = 2,  .pattern = PACK_Q4_PATTERN_ALL_NIBBLES},

    /* Distinct K halves, columns, K blocks, and special FP16 scale bits */
    {TEST, .k = 64,  .n = 6,  .n0 = 6,  .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES},
    {TEST, .k = 64,  .n = 5,  .n0 = 6,  .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES},
    {TEST, .k = 64,  .n = 6,  .n0 = 10, .pattern = PACK_Q4_PATTERN_SPECIAL_SCALES},

    /* Partitioned N-panel and K-block weight repacking */
    {TEST, .k = 96,  .n = 17, .n0 = 16, .partition_n_nth = 2},
    {TEST, .k = 128, .n = 33, .n0 = 16, .partition_n_nth = 4},
    {TEST, .k = 96,  .n = 17, .n0 = 16, .partition_k_nth = 2},
    {TEST, .k = 64,  .n = 16, .n0 = 16, .partition_k_nth = 4},
    {TEST, .k = 160, .n = 33, .n0 = 16, .partition_n_nth = 2, .partition_k_nth = 3},
    {TEST, .k = 160, .n = 33, .n0 = 16, .src_pad_bytes = 6, .dst_pad_bytes = 16,
     .partition_n_nth = 2, .partition_k_nth = 3},
#endif // SKL_ENABLE_TESTS
};
// clang-format on

static skl_test_suite_t suite = {.name = "skl_pack_qu4b32sf16z8_qi4b32sf16_ref",
                                 .num_tests = sizeof(tests) / sizeof(tests[0]),
                                 .test_size =
                                     sizeof(pack_qu4b32sf16z8_qi4b32sf16_t),
                                 .tests = tests};

static void execute(skl_test_t *t) {
  const pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (const pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;
  if (h->partition_n_nth == 0 && h->partition_k_nth == 0) {
    skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_ref(
        h->k, h->n, h->n0, h->ctx.src, h->ctx.src_cs1_bytes, h->ctx.dst,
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
      skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_ref(
          kb_sub * qblock_len, n_sub, h->n0, src_sub, h->ctx.src_cs1_bytes,
          dst_sub, h->ctx.csb2_bytes);
    }
  }
}

int main(void) { return skl_test_driver_run_suite(&suite); }
