// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack/pack_f32_qi8b32sf32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <stddef.h>

#define TEST                                                                   \
  PACK_F32_QI8B32SF32P1X32ST_DEFAULTS,                                         \
      .steps = {                                                               \
          .init = pack_f32_qi8b32sf32p1x32st_init,                             \
          .warmup = NULL,                                                      \
          .execute = execute,                                                  \
          .verify = pack_f32_qi8b32sf32p1x32st_verify,                         \
          .report = pack_f32_qi8b32sf32p1x32st_test_report,                    \
          .cleanup = pack_f32_qi8b32sf32p1x32st_cleanup,                       \
  }

#define BENCH                                                                  \
  PACK_F32_QI8B32SF32P1X32ST_DEFAULTS,                                         \
      .steps = {                                                               \
          .init = pack_f32_qi8b32sf32p1x32st_init,                             \
          .warmup = execute,                                                   \
          .execute = execute,                                                  \
          .verify = NULL,                                                      \
          .report = pack_f32_qi8b32sf32p1x32st_benchmark_report,               \
          .cleanup = pack_f32_qi8b32sf32p1x32st_cleanup,                       \
  }

static void execute(skl_test_t *t);

// clang-format off
static pack_f32_qi8b32sf32p1x32st_t tests[] = {
#ifdef SKL_ENABLE_BENCHMARKS
    {BENCH, .m = 8, .k = 1024},
#endif // SKL_ENABLE_BENCHMARKS

#ifdef SKL_ENABLE_TESTS
    /* Zero dimensions */
    {TEST, .m = 0, .k = 32},
    {TEST, .m = 4, .k = 0},
    {TEST, .m = 0, .k = 0},

    /* Dense zero, random, and half-way rounding inputs */
    {TEST, .m = 1, .k = 32,   .pattern = PACK_Q8_PATTERN_ZERO},
    {TEST, .m = 1, .k = 32,   .pattern = PACK_Q8_PATTERN_RANDOM},
    {TEST, .m = 1, .k = 32,   .pattern = PACK_Q8_PATTERN_HALFWAY},
    {TEST, .m = 1, .k = 1024, .pattern = PACK_Q8_PATTERN_RANDOM},
    {TEST, .m = 3, .k = 64,   .pattern = PACK_Q8_PATTERN_RANDOM},
    {TEST, .m = 5, .k = 96,   .pattern = PACK_Q8_PATTERN_ZERO},
    {TEST, .m = 5, .k = 96,   .pattern = PACK_Q8_PATTERN_RANDOM},
    {TEST, .m = 8, .k = 256,  .pattern = PACK_Q8_PATTERN_RANDOM},

    /* Non-dense row strides on src and dst */
    {TEST, .m = 4, .k = 64, .src_pad = 7, .dst_pad_bytes = 16,
     .pattern = PACK_Q8_PATTERN_RANDOM},
    {TEST, .m = 3, .k = 96, .src_pad = 5, .dst_pad_bytes = 12,
     .pattern = PACK_Q8_PATTERN_ZERO},

    /* Partitioned multi-thread block quantization */
    {TEST, .m = 5, .k = 96,  .partition_nth = 4},
    {TEST, .m = 8, .k = 256, .partition_nth = 16},
#endif // SKL_ENABLE_TESTS
};
// clang-format on

static skl_test_suite_t suite = {.name = "skl_pack_f32_qi8b32sf32_ref",
                                 .num_tests = sizeof(tests) / sizeof(tests[0]),
                                 .test_size =
                                     sizeof(pack_f32_qi8b32sf32p1x32st_t),
                                 .tests = tests};

static void execute(skl_test_t *t) {
  const pack_f32_qi8b32sf32p1x32st_t *h =
      (const pack_f32_qi8b32sf32p1x32st_t *)t->harness;
  if (h->partition_nth == 0) {
    skl_pack_f32_qi8b32sf32p1x32st_ref(h->m, h->k, h->ctx.src, h->ctx.rs,
                                       h->ctx.dst, h->ctx.dst_rs1_bytes);
    return;
  }

  const size_t qblock_len = 32;
  const size_t record_bytes = qblock_len + sizeof(float);
  const size_t blocks = (h->m * h->k) / qblock_len;
  const size_t nth = h->partition_nth;
  for (size_t ith = 0; ith < nth; ++ith) {
    const size_t rem = blocks % nth;
    const size_t block_begin = ith * (blocks / nth) + (ith < rem ? ith : rem);
    const size_t block_count = blocks / nth + (ith < rem ? 1 : 0);
    if (block_count == 0) {
      continue;
    }
    const size_t k_begin = block_begin * qblock_len;
    const size_t k_count = block_count * qblock_len;
    skl_pack_f32_qi8b32sf32p1x32st_ref(
        1, k_count, h->ctx.src + k_begin, k_count,
        h->ctx.dst + block_begin * record_bytes, block_count * record_bytes);
  }
}

int main(void) { return skl_test_driver_run_suite(&suite); }
