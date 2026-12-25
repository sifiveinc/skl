// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "gemm/gemm_qi8b32sf32_qi4b32sf16_f32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TEST                                                                   \
  GEMM_A1B01_QI8B32SF32_QI4B32SF16_F32_DEFAULTS,                               \
      .steps = {                                                               \
          .init = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init,                   \
          .warmup = NULL,                                                      \
          .execute = execute,                                                  \
          .verify = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_verify,               \
          .report = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_test_report,          \
          .cleanup = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_cleanup,             \
  }

#define BENCH                                                                  \
  GEMM_A1B01_QI8B32SF32_QI4B32SF16_F32_DEFAULTS,                               \
      .steps = {                                                               \
          .init = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init,                   \
          .warmup = execute,                                                   \
          .execute = execute,                                                  \
          .verify = NULL,                                                      \
          .report = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_benchmark_report,     \
          .cleanup = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_cleanup,             \
  }

static void execute(skl_test_t *t);

// clang-format off
static gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t tests[] = {
#ifdef SKL_ENABLE_BENCHMARKS
    {BENCH, .m = 4, .n = 32, .k = 128, .n0 = 16},
#endif // SKL_ENABLE_BENCHMARKS

#ifdef SKL_ENABLE_TESTS
    /* Zero-dim and k == 0 edge cases (including NULL a/b and NaN C overwrite) */
    {TEST, .m = 4, .n = 19, .k = 0,  .n0 = 16, .accum = false, .scenario = {.null_ab = true}},
    {TEST, .m = 4, .n = 19, .k = 0,  .n0 = 16, .accum = true,  .scenario = {.null_ab = true}},
    {TEST, .m = 0, .n = 19, .k = 32, .n0 = 16, .accum = false, .scenario = {.null_ab = true}},
    {TEST, .m = 4, .n = 0,  .k = 32, .n0 = 16, .accum = false, .scenario = {.null_ab = true}},

    /* Multiple n0 panel widths and N boundaries */
    {TEST, .m = 1, .n = 1,  .k = 32, .n0 = 16},
    {TEST, .m = 2, .n = 8,  .k = 64, .n0 = 16},
    {TEST, .m = 3, .n = 15, .k = 64, .n0 = 16},
    {TEST, .m = 4, .n = 16, .k = 96, .n0 = 16},
    {TEST, .m = 5, .n = 35, .k = 96, .n0 = 16, .scenario = {.direct_q8_input = true}},
    {TEST, .m = 3, .n = 11, .k = 64, .n0 = 6,  .scenario = {.direct_q8_input = true}},

    /* Boundary values, non-dense strides, accum=true, K-tiling, N-panel slice */
    {TEST, .m = 3, .n = 32, .k = 128, .n0 = 16,
     .scenario = {.boundaries = true, .direct_q8_input = true}},
    {TEST, .m = 5, .n = 21, .k = 128, .n0 = 16, .a_pad_bytes = 16,
     .b_pad_bytes = 32, .accum = false},
    {TEST, .m = 5, .n = 21, .k = 128, .n0 = 16, .a_pad_bytes = 16,
      .b_pad_bytes = 32, .accum = true,
      .scenario = {.direct_q8_input = true}},
    {TEST, .m = 3, .n = 33, .k = 160, .n0 = 16, .a_pad_bytes = 12,
      .b_pad_bytes = 24, .accum = false, .scenario = {.k_tile = 64}},
    {TEST, .m = 3, .n = 33, .k = 160, .n0 = 16, .a_pad_bytes = 12,
      .b_pad_bytes = 24, .accum = true, .scenario = {.k_tile = 32}},
    {TEST, .m = 3, .n = 35, .k = 64,  .n0 = 16,
     .scenario = {.n_panel_slice = true}},
#endif // SKL_ENABLE_TESTS
};
// clang-format on

static skl_test_suite_t suite = {
    .name = "skl_gemm_qi8b32sf32_qi4b32sf16_f32_ref",
    .num_tests = sizeof(tests) / sizeof(tests[0]),
    .test_size = sizeof(gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t),
    .tests = tests};

static void execute(skl_test_t *t) {
  const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;

  // Branch 1: External N-panel slicing (multi-threaded caller pattern),
  // invoking the kernel one n0-column panel at a time into disjoint C slices.
  if (h->scenario.n_panel_slice && h->ctx.n1 > 0) {
    for (size_t p = 0; p < h->ctx.n1; ++p) {
      const size_t n_begin = p * h->n0;
      const size_t n_rem = h->n - n_begin;
      const size_t n_slice = n_rem < h->n0 ? n_rem : h->n0;
      skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
          h->m, n_slice, h->k, h->n0, h->ctx.a, h->ctx.rsa1_bytes,
          h->ctx.b + p * h->ctx.csb2_bytes, h->ctx.csb2_bytes,
          h->ctx.c + n_begin, h->ctx.rsc, h->accum);
    }
    return;
  }

  // Branch 2: External K-tiling (cache-blocking pattern), stepping along K in
  // k_tile chunks and accumulating subsequent tiles into C with accum = true.
  if (h->scenario.k_tile > 0 && h->k > 0) {
    const size_t qblock_len = 32;
    const size_t a_record_bytes = qblock_len + sizeof(float);
    const size_t b_bytes_per_col = qblock_len / 2 + sizeof(uint16_t);
    for (size_t k0 = 0; k0 < h->k; k0 += h->scenario.k_tile) {
      const size_t k_rem = h->k - k0;
      const size_t kt = k_rem < h->scenario.k_tile ? k_rem
                                                   : h->scenario.k_tile;
      const size_t kb = k0 / qblock_len;
      skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
          h->m, h->n, kt, h->n0, h->ctx.a + kb * a_record_bytes,
          h->ctx.rsa1_bytes, h->ctx.b + kb * b_bytes_per_col * h->n0,
          h->ctx.csb2_bytes, h->ctx.c, h->ctx.rsc, h->accum || k0 > 0);
    }
    return;
  }

  // Branch 3: Standard single full-matrix call over the entire (m, n, k).
  skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
      h->m, h->n, h->k, h->n0, h->ctx.a, h->ctx.rsa1_bytes, h->ctx.b,
      h->ctx.csb2_bytes, h->ctx.c, h->ctx.rsc, h->accum);
}

int main(void) { return skl_test_driver_run_suite(&suite); }
