// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "gemm/gemm_qi8b32sf32_qi4b32sf16_f32.h"
#include "skl-test-driver.h"
#include "skl.h"
#include <riscv_vector.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(__riscv_xsfvqdotq)
#error This file requires the Xsfvqdotq extension
#endif

#if !defined(__riscv_zve32f)
#error This file requires the Zve32f extension
#endif

#if !defined(__riscv_zvfh)
#error This file requires the Zvfh extension
#endif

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
  .c_pad = 0, .c_guard = 0,                                                    \
  .steps = {                                                                   \
      .init = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init,                       \
      .warmup = execute,                                                       \
      .execute = execute,                                                      \
      .verify = NULL,                                                          \
      .report = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_benchmark_report,         \
      .cleanup = gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_cleanup,                 \
  }

// Symbolic N sizes resolved in main() against runtime n0 = VLMAX(e32m4) so the
// same static table exercises half-panel (nich) and multi-panel boundaries at
// every VLEN.
typedef enum {
  N_LITERAL = 0,     // Keep explicit .n value from the table entry
  N_HALF_N0_MINUS_1, // n = n0 / 2 - 1 (just before low/high nibble half)
  N_HALF_N0,         // n = n0 / 2 (exact low nibble half of one panel)
  N_HALF_N0_PLUS_1,  // n = n0 / 2 + 1 (first column in high nibble half)
  N_N0_MINUS_1,      // n = n0 - 1 (partial single panel tail)
  N_N0,              // n = n0 (exact single full panel)
  N_N0_PLUS_1,       // n = n0 + 1 (one full panel + 1-col tail panel)
  N_N0_PLUS_3,       // n = n0 + 3 (one full panel + 3-col tail panel)
  N_N0_PLUS_5,       // n = n0 + 5 (one full panel + 5-col tail panel)
  N_2N0,             // n = 2 * n0 (exact two full panels)
  N_2N0_PLUS_1,      // n = 2 * n0 + 1 (two full panels + 1-col tail panel)
  N_2N0_PLUS_3,      // n = 2 * n0 + 3 (two full panels + 3-col tail panel)
} n_mode_t;

typedef struct {
  gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t base;
  n_mode_t n_mode;
} gemm_vqdot_case_t;

static void execute(skl_test_t *t);

// clang-format off
static gemm_vqdot_case_t cases[] = {
#ifdef SKL_ENABLE_BENCHMARKS
    {{BENCH, .m = 1,  .n = 128, .k = 1024}, N_LITERAL},
    {{BENCH, .m = 3,  .n = 128, .k = 1024}, N_LITERAL},
    {{BENCH, .m = 32, .n = 128, .k = 1024}, N_LITERAL},
#endif // SKL_ENABLE_BENCHMARKS

#ifdef SKL_ENABLE_TESTS
    /* Zero-dim and k == 0 edge cases (NULL a/b, NaN/Inf overwrite when accum=false) */
    {{TEST, .m = 4, .k = 0,  .accum = false, .scenario = {.null_ab = true}}, N_N0_PLUS_3},
    {{TEST, .m = 4, .k = 0,  .accum = true,  .scenario = {.null_ab = true}}, N_N0_PLUS_3},
    {{TEST, .m = 0, .k = 32, .accum = false, .scenario = {.null_ab = true}}, N_N0_PLUS_3},
    {{TEST, .m = 4, .n = 0,  .k = 32, .accum = false, .scenario = {.null_ab = true}}, N_LITERAL},

    /* Register tiling paths m = 1 (GEMV), 2 (2xm4), 3 (3xm4), 4 (3+1), 5 (3+2), 7 (3+3+1)
     * across all N panel boundaries and K multiples (both FP32-quantized and direct Q8) */
    {{TEST, .m = 1, .n = 1, .k = 32},  N_LITERAL},
    {{TEST, .m = 2, .n = 2, .k = 32},  N_LITERAL},
    {{TEST, .m = 3, .k = 32},          N_HALF_N0_MINUS_1},
    {{TEST, .m = 4, .k = 32},          N_HALF_N0},
    {{TEST, .m = 5, .k = 32},          N_HALF_N0_PLUS_1},
    {{TEST, .m = 7, .k = 32},          N_N0_MINUS_1},
    {{TEST, .m = 1, .k = 64},          N_N0},
    {{TEST, .m = 2, .k = 64},          N_N0_PLUS_1},
    {{TEST, .m = 3, .k = 96},          N_2N0_PLUS_3},
    {{TEST, .m = 1, .k = 256},         N_2N0_PLUS_3},
    {{TEST, .m = 2, .k = 256},         N_N0_MINUS_1},
    {{TEST, .m = 3, .k = 256},         N_N0_PLUS_1},
    {{TEST, .m = 5, .k = 256},         N_HALF_N0_PLUS_1},
    {{TEST, .m = 7, .k = 96},          N_2N0_PLUS_3},

    /* Direct full-range [-128, 127] Q8 activations across m paths and N boundaries */
    {{TEST, .m = 1, .n = 1, .k = 64,  .scenario = {.direct_q8_input = true}}, N_LITERAL},
    {{TEST, .m = 1, .k = 96,          .scenario = {.direct_q8_input = true}}, N_HALF_N0},
    {{TEST, .m = 2, .k = 64,          .scenario = {.direct_q8_input = true}}, N_HALF_N0_MINUS_1},
    {{TEST, .m = 2, .k = 96,          .scenario = {.direct_q8_input = true}}, N_N0_PLUS_1},
    {{TEST, .m = 3, .k = 64,          .scenario = {.direct_q8_input = true}}, N_N0},
    {{TEST, .m = 4, .k = 96,          .scenario = {.direct_q8_input = true}}, N_N0_MINUS_1},
    {{TEST, .m = 5, .k = 64,          .scenario = {.direct_q8_input = true}}, N_2N0_PLUS_3},
    {{TEST, .m = 7, .k = 256,         .scenario = {.direct_q8_input = true}}, N_HALF_N0_PLUS_1},

    /* Extreme boundary values (-128/+127 activations, all nibble levels) */
    {{TEST, .m = 1, .k = 256, .scenario = {.boundaries = true, .direct_q8_input = true}}, N_2N0},
    {{TEST, .m = 2, .k = 256, .scenario = {.boundaries = true, .direct_q8_input = true}}, N_2N0},
    {{TEST, .m = 3, .k = 256, .scenario = {.boundaries = true, .direct_q8_input = true}}, N_2N0},
    {{TEST, .m = 5, .k = 256, .scenario = {.boundaries = true, .direct_q8_input = true}}, N_2N0},

    /* Non-dense strides on A, B, C with accum=false and accum=true */
    {{TEST, .m = 1, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 2, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 3, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 1, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_N0_PLUS_5},
    {{TEST, .m = 2, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_N0_PLUS_5},
    {{TEST, .m = 3, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 128, .a_pad_bytes = 16, .b_pad_bytes = 32, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_N0_PLUS_5},

    /* External K-tiling (k_tile = 64 with accum=false, k_tile = 32 with accum=true) */
    {{TEST, .m = 1, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = false,
      .scenario = {.k_tile = 64}}, N_2N0_PLUS_1},
    {{TEST, .m = 2, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = false,
      .scenario = {.k_tile = 64}}, N_2N0_PLUS_1},
    {{TEST, .m = 3, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = false,
      .scenario = {.k_tile = 64}}, N_2N0_PLUS_1},
    {{TEST, .m = 5, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = false,
      .scenario = {.k_tile = 64}}, N_2N0_PLUS_1},
    {{TEST, .m = 1, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = true,
      .scenario = {.direct_q8_input = true, .k_tile = 32}}, N_2N0_PLUS_1},
    {{TEST, .m = 2, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = true,
      .scenario = {.direct_q8_input = true, .k_tile = 32}}, N_2N0_PLUS_1},
    {{TEST, .m = 3, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = true,
      .scenario = {.direct_q8_input = true, .k_tile = 32}}, N_2N0_PLUS_1},
    {{TEST, .m = 5, .k = 160, .a_pad_bytes = 12, .b_pad_bytes = 24, .accum = true,
      .scenario = {.direct_q8_input = true, .k_tile = 32}}, N_2N0_PLUS_1},

    /* External N-panel slicing (multi-threading pattern) */
    {{TEST, .m = 1, .k = 96, .scenario = {.n_panel_slice = true}}, N_2N0_PLUS_3},
    {{TEST, .m = 2, .k = 96, .scenario = {.n_panel_slice = true}}, N_2N0_PLUS_3},
    {{TEST, .m = 3, .k = 96, .scenario = {.n_panel_slice = true}}, N_2N0_PLUS_3},
    {{TEST, .m = 5, .k = 96, .a_pad_bytes = 16, .b_pad_bytes = 32,
      .scenario = {.direct_q8_input = true, .n_panel_slice = true}}, N_2N0_PLUS_3},

    /* Unaligned A/B pointers and strides fallback */
    {{TEST, .m = 1, .k = 96, .a_offset_bytes = 1, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .a_offset_bytes = 1, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .a_offset_bytes = 2, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .a_offset_bytes = 3, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .a_pad_bytes = 1, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .a_pad_bytes = 2, .accum = true}, N_N0_PLUS_5},
    {{TEST, .m = 1, .k = 96, .b_offset_bytes = 1, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .b_offset_bytes = 2, .accum = false}, N_N0_PLUS_5},
    {{TEST, .m = 5, .k = 96, .b_offset_bytes = 1, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_2N0_PLUS_3},
    {{TEST, .m = 5, .k = 96, .b_pad_bytes = 1, .accum = false}, N_2N0_PLUS_3},
    {{TEST, .m = 5, .k = 96, .b_pad_bytes = 2, .accum = true}, N_2N0_PLUS_3},
    {{TEST, .m = 5, .k = 96, .a_offset_bytes = 1, .b_offset_bytes = 1,
      .a_pad_bytes = 3, .b_pad_bytes = 1, .accum = true,
      .scenario = {.direct_q8_input = true}}, N_2N0_PLUS_3},
#endif // SKL_ENABLE_TESTS
};
// clang-format on

static skl_test_suite_t suite = {
    .name = "skl_gemm_qi8b32sf32_qi4b32sf16_f32_xsfvqdotq",
    .num_tests = sizeof(cases) / sizeof(cases[0]),
    .test_size = sizeof(gemm_vqdot_case_t),
    .tests = cases};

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
      skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_xsfvqdotq(
          h->m, n_slice, h->k, h->ctx.a, h->ctx.rsa1_bytes,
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
      skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_xsfvqdotq(
          h->m, h->n, kt, h->ctx.a + kb * a_record_bytes, h->ctx.rsa1_bytes,
          h->ctx.b + kb * b_bytes_per_col * h->n0, h->ctx.csb2_bytes, h->ctx.c,
          h->ctx.rsc, h->accum || k0 > 0);
    }
    return;
  }

  // Branch 3: Standard single full-matrix call over the entire (m, n, k).
  skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_xsfvqdotq(
      h->m, h->n, h->k, h->ctx.a, h->ctx.rsa1_bytes, h->ctx.b,
      h->ctx.csb2_bytes, h->ctx.c, h->ctx.rsc, h->accum);
}

int main(void) {
  const size_t hw_n0 = __riscv_vsetvlmax_e32m4();
  for (size_t i = 0; i < suite.num_tests; ++i) {
    gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h = &cases[i].base;
    h->n0 = hw_n0;
    switch (cases[i].n_mode) {
    case N_LITERAL:
      break;
    case N_HALF_N0_MINUS_1:
      h->n = hw_n0 / 2 - 1;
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
    case N_N0_PLUS_3:
      h->n = hw_n0 + 3;
      break;
    case N_N0_PLUS_5:
      h->n = hw_n0 + 5;
      break;
    case N_2N0:
      h->n = 2 * hw_n0;
      break;
    case N_2N0_PLUS_1:
      h->n = 2 * hw_n0 + 1;
      break;
    case N_2N0_PLUS_3:
      h->n = 2 * hw_n0 + 3;
      break;
    }
  }
  return skl_test_driver_run_suite(&suite);
}
