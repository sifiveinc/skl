// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Implementation of the blockwise quantized GEMM/GEMV test harness.
 */

#include "gemm_qi8b32sf32_qi4b32sf16_f32.h"
#include "gemm/skl_test_gemm.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include "skl-test-layout.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  GEMM_QBLOCK_LEN = 32,
  GEMM_A_RECORD_BYTES = GEMM_QBLOCK_LEN + sizeof(float),
  GEMM_B_BYTES_PER_COL = GEMM_QBLOCK_LEN / 2 + sizeof(uint16_t),
  GEMM_TEST_SCALE_COUNT = 7,
  GEMM_TEST_A_SCALE_KB_STEP = 2,
  GEMM_TEST_A_SCALE_PHASE = 3,
  GEMM_TEST_B_SCALE_KB_STEP = 3,
  GEMM_TEST_B_SCALE_BOUNDARY_OFFSET = 2,
  GEMM_TEST_B_SCALE_BOUNDARY_COUNT = 5,
  GEMM_TEST_QI4_MASK = 0x0f,
  GEMM_TEST_A_Q8_FULL_I_STEP = 17,
  GEMM_TEST_A_Q8_FULL_ROW_STEP = 29,
  GEMM_TEST_A_Q8_FULL_KB_STEP = 13,
  GEMM_TEST_A_Q8_FULL_MODULUS = 256,
  GEMM_TEST_A_Q8_FULL_OFFSET = 128,
  GEMM_TEST_A_Q8_DEFAULT_I_STEP = 11,
  GEMM_TEST_A_Q8_DEFAULT_ROW_STEP = 7,
  GEMM_TEST_A_Q8_DEFAULT_KB_STEP = 3,
  GEMM_TEST_A_Q8_DEFAULT_MODULUS = 53,
  GEMM_TEST_A_Q8_DEFAULT_OFFSET = 26,
  GEMM_TEST_B_QI4_LOW_K_STEP = 3,
  GEMM_TEST_B_QI4_LOW_KB_STEP = 5,
  GEMM_TEST_B_QI4_HIGH_COL_STEP = 2,
  GEMM_TEST_B_QI4_HIGH_K_STEP = 5,
  GEMM_TEST_B_QI4_HIGH_KB_STEP = 7,
  GEMM_TEST_B_QI4_HIGH_PHASE = 1,
};

static bool same_f32(float actual, float expected) {
  if (isnan(actual) && isnan(expected)) {
    return true;
  }
  return actual == expected || (actual == 0.0f && expected == 0.0f);
}

// The scale table deliberately includes signed zero, positive and negative
// values, and several magnitudes. The A and B helpers use different index
// patterns so row/column and K-block scale placement errors are observable.
static const float gemm_test_scales[GEMM_TEST_SCALE_COUNT] = {
    0.0f, -0.0f, 0.125f, -0.375f, 1.5f, -2.25f, 0.03125f};

static float gemm_test_a_scale(size_t row, size_t kb) {
  const size_t index =
      (row + GEMM_TEST_A_SCALE_KB_STEP * kb + GEMM_TEST_A_SCALE_PHASE) %
      GEMM_TEST_SCALE_COUNT;
  return (float)(_Float16)gemm_test_scales[index];
}

static _Float16 gemm_test_b_scale(size_t col, size_t kb, bool boundaries) {
  const size_t index = boundaries ? GEMM_TEST_B_SCALE_BOUNDARY_OFFSET +
                                        (col + GEMM_TEST_B_SCALE_KB_STEP * kb) %
                                            GEMM_TEST_B_SCALE_BOUNDARY_COUNT
                                  : (col + GEMM_TEST_B_SCALE_KB_STEP * kb) %
                                        GEMM_TEST_SCALE_COUNT;
  return (_Float16)gemm_test_scales[index];
}

static int8_t gemm_test_qi8_value(size_t i, size_t row, size_t kb,
                                  bool boundaries, bool full_range) {
  if (boundaries) {
    // Use the two int8 endpoints to exercise saturation-adjacent products and
    // make alternating blocks easy to distinguish.
    return (row + kb) % 2 == 0 ? -128 : 127;
  }

  if (full_range) {
    // Cover the complete int8 range with a deterministic value pattern
    // instead of relying on a random seed.
    return (int8_t)((int)((GEMM_TEST_A_Q8_FULL_I_STEP * i +
                           GEMM_TEST_A_Q8_FULL_ROW_STEP * row +
                           GEMM_TEST_A_Q8_FULL_KB_STEP * kb) %
                          GEMM_TEST_A_Q8_FULL_MODULUS) -
                    GEMM_TEST_A_Q8_FULL_OFFSET);
  }

  // Keep the default pattern in a smaller range for ordinary non-boundary
  // tests while varying with position, row, and block.
  return (int8_t)(((GEMM_TEST_A_Q8_DEFAULT_I_STEP * i +
                    GEMM_TEST_A_Q8_DEFAULT_ROW_STEP * row +
                    GEMM_TEST_A_Q8_DEFAULT_KB_STEP * kb) %
                   GEMM_TEST_A_Q8_DEFAULT_MODULUS) -
                  GEMM_TEST_A_Q8_DEFAULT_OFFSET);
}

static uint8_t gemm_test_qi4_nibble(size_t col, size_t k, size_t kb,
                                    bool high_half) {
  if (high_half) {
    return (uint8_t)((GEMM_TEST_B_QI4_HIGH_COL_STEP * col +
                      GEMM_TEST_B_QI4_HIGH_K_STEP * k +
                      GEMM_TEST_B_QI4_HIGH_KB_STEP * kb +
                      GEMM_TEST_B_QI4_HIGH_PHASE) &
                     GEMM_TEST_QI4_MASK);
  }

  return (uint8_t)((col + GEMM_TEST_B_QI4_LOW_K_STEP * k +
                    GEMM_TEST_B_QI4_LOW_KB_STEP * kb) &
                   GEMM_TEST_QI4_MASK);
}

static void gemm_test_store_qi4_nich(uint8_t *record, size_t half_width,
                                     size_t local_col, size_t k, uint8_t low,
                                     uint8_t high) {
  const size_t group = k / 4;
  const size_t lane = k % 4;
  uint8_t *const out = record + group * (4 * half_width) + local_col * 4 + lane;
  *out = (uint8_t)(low | (high << 4U));
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init(skl_test_t *t) {
  gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;

  skl_matrix_layout_t a_layout;
  skl_matrix_layout_t b_layout;
  SKL_TEST_REQUIRE(t, init_status,
                   skl_layout_qi8b32sf32p1x32st(h->m, h->k, &a_layout));
  SKL_TEST_REQUIRE(
      t, init_status,
      skl_layout_qi4b32sf16cp8x1cstp4xn0cnich(h->k, h->n, h->n0, &b_layout));
  if (h->k_tile > 0) {
    SKL_TEST_REQUIRE(t, init_status, h->k_tile % GEMM_QBLOCK_LEN == 0);
  }
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  h->ctx.kb_count = b_layout.grid_m;
  h->ctx.panels = b_layout.grid_n;
  h->ctx.rsa1_bytes = a_layout.rs_bytes + h->a_pad_bytes;
  h->ctx.csb2_bytes = b_layout.cs_bytes + h->b_pad_bytes;
  h->ctx.rsc = h->n + h->c_pad;

  const size_t c_rows = h->m > 0 ? h->m : 4;
  const size_t c_stride = h->ctx.rsc > 0 ? h->ctx.rsc : 4;
  h->ctx.c_total_elems = c_rows * c_stride + 2 * h->c_guard;

  h->ctx.a_raw = NULL;
  h->ctx.a = NULL;
  h->ctx.b_raw = NULL;
  h->ctx.b = NULL;
  h->ctx.c_raw = NULL;
  h->ctx.c = NULL;
  h->ctx.ref_c_raw = NULL;
  h->ctx.ref_c = NULL;

  h->ctx.c_raw =
      (float *)skl_test_driver_alloc(0, h->ctx.c_total_elems * sizeof(float));
  SKL_TEST_REQUIRE(t, init_status, h->ctx.c_raw != NULL);
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  for (size_t i = 0; i < h->ctx.c_total_elems; ++i) {
    h->ctx.c_raw[i] = -12345.0f;
  }
  h->ctx.c = h->ctx.c_raw + h->c_guard;

  for (size_t row = 0; row < h->m; ++row) {
    for (size_t col = 0; col < h->n; ++col) {
      if (h->accum) {
        h->ctx.c[row * h->ctx.rsc + col] =
            (float)(((int)((row * 17 + col * 7) % 29)) - 14) * 0.25f;
      } else {
        // Verify accum == false overwrites NaNs and Infs without reading C.
        h->ctx.c[row * h->ctx.rsc + col] =
            ((row + col) % 2 == 0) ? NAN : INFINITY;
      }
    }
  }

  if (!h->null_ab && h->m > 0 && h->n > 0 && h->k > 0) {
    const size_t a_bytes = h->m * h->ctx.rsa1_bytes;
    const size_t b_bytes = h->ctx.panels * h->ctx.csb2_bytes;

    h->ctx.a_raw =
        (uint8_t *)skl_test_driver_alloc(0, a_bytes + h->a_offset_bytes);
    h->ctx.b_raw =
        (uint8_t *)skl_test_driver_alloc(0, b_bytes + h->b_offset_bytes);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.a_raw != NULL);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.b_raw != NULL);
    if (t->status.init_status != SKL_TEST_PASS) {
      return;
    }

    memset(h->ctx.a_raw, 0x5a, a_bytes + h->a_offset_bytes);
    memset(h->ctx.b_raw, 0xa5, b_bytes + h->b_offset_bytes);
    h->ctx.a = h->ctx.a_raw + h->a_offset_bytes;
    h->ctx.b = h->ctx.b_raw + h->b_offset_bytes;

    // Fill the physical quantized buffers directly. The GEMM comparison only
    // needs valid qi8/q4 packed inputs; packers are tested separately.
    int8_t *const a_i8 = (int8_t *)h->ctx.a;
    for (size_t row = 0; row < h->m; ++row) {
      for (size_t kb = 0; kb < h->ctx.kb_count; ++kb) {
        int8_t *const block =
            a_i8 + row * h->ctx.rsa1_bytes + kb * GEMM_A_RECORD_BYTES;
        const float d = gemm_test_a_scale(row, kb);
        memcpy(block + GEMM_QBLOCK_LEN, &d, sizeof(d));
        for (size_t i = 0; i < GEMM_QBLOCK_LEN; ++i) {
          block[i] = gemm_test_qi8_value(i, row, kb, h->boundaries,
                                         h->direct_q8_input);
        }
      }
    }

    const size_t half_width = h->n0 / 2;
    const size_t quant_bytes = (GEMM_QBLOCK_LEN / 2) * h->n0;
    for (size_t panel = 0; panel < h->ctx.panels; ++panel) {
      const size_t panel_begin = panel * h->n0;
      uint8_t *const panel_dst = h->ctx.b + panel * h->ctx.csb2_bytes;
      for (size_t kb = 0; kb < h->ctx.kb_count; ++kb) {
        uint8_t *const record = panel_dst + kb * GEMM_B_BYTES_PER_COL * h->n0;
        for (size_t k = 0; k < GEMM_QBLOCK_LEN; ++k) {
          for (size_t local_col = 0; local_col < half_width; ++local_col) {
            // NICH stores two signed QI4 values in each byte. The low nibble
            // belongs to the first half of the panel and the high nibble
            // belongs to the second half.
            const size_t low_col = panel_begin + local_col;
            const size_t high_col = low_col + half_width;
            const uint8_t low = gemm_test_qi4_nibble(low_col, k, kb, false);
            const uint8_t high = gemm_test_qi4_nibble(high_col, k, kb, true);
            gemm_test_store_qi4_nich(record, half_width, local_col, k, low,
                                     high);
          }
        }
        for (size_t local_col = 0; local_col < h->n0; ++local_col) {
          const size_t col = panel_begin + local_col;
          // B scales are stored as FP16 values immediately after the packed
          // QI4 payload.
          const _Float16 d = gemm_test_b_scale(col, kb, h->boundaries);
          memcpy(record + quant_bytes + local_col * sizeof(d), &d, sizeof(d));
        }
      }
    }
  }

  if (h->steps.verify != NULL && h->ctx.c_total_elems > 0) {
    h->ctx.ref_c_raw = (float *)malloc(h->ctx.c_total_elems * sizeof(float));
    SKL_TEST_REQUIRE(t, init_status, h->ctx.ref_c_raw != NULL);
    if (h->ctx.ref_c_raw != NULL) {
      memcpy(h->ctx.ref_c_raw, h->ctx.c_raw,
             h->ctx.c_total_elems * sizeof(float));
      h->ctx.ref_c = h->ctx.ref_c_raw + h->c_guard;
    }
  }
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_verify(skl_test_t *t) {
  const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;

  // Compute reference result (matching K-tiling boundaries if configured)
  if (h->k_tile == 0 || h->k == 0) {
    skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xn0cnich_f32_ref(
        h->m, h->n, h->k, h->n0, h->ctx.a, h->ctx.rsa1_bytes, h->ctx.b,
        h->ctx.csb2_bytes, h->ctx.ref_c, h->ctx.rsc, h->accum);
  } else {
    for (size_t k0 = 0; k0 < h->k; k0 += h->k_tile) {
      const size_t k_rem = h->k - k0;
      const size_t kt = k_rem < h->k_tile ? k_rem : h->k_tile;
      const size_t kb = k0 / GEMM_QBLOCK_LEN;
      skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xn0cnich_f32_ref(
          h->m, h->n, kt, h->n0, h->ctx.a + kb * GEMM_A_RECORD_BYTES,
          h->ctx.rsa1_bytes, h->ctx.b + kb * GEMM_B_BYTES_PER_COL * h->n0,
          h->ctx.csb2_bytes, h->ctx.ref_c, h->ctx.rsc, h->accum || k0 > 0);
    }
  }

  // Compare full C buffer including front/rear guard floats and row padding
  for (size_t i = 0; i < h->ctx.c_total_elems; ++i) {
    if (!same_f32(h->ctx.c_raw[i], h->ctx.ref_c_raw[i])) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "c_raw[%zu]: %f != ref %f (guard=%zu, rsc=%zu)\n", i,
                   h->ctx.c_raw[i], h->ctx.ref_c_raw[i], h->c_guard,
                   h->ctx.rsc);
      t->status.verify_status = SKL_TEST_FAIL;
      return;
    }
  }
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_test_report(skl_test_t *t) {
  const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;
  SKL_TEST_LOG(t, SKL_TEST_LOG_INFO,
               "M: %zu, N: %zu, K: %zu, N0: %zu, RSA1: %zu B, CSB2: %zu B, "
               "RSC: %zu\n",
               h->m, h->n, h->k, h->n0, h->ctx.rsa1_bytes, h->ctx.csb2_bytes,
               h->ctx.rsc);
  SKL_TEST_LOG(t, SKL_TEST_LOG_INFO,
               "Accum: %d, DirectQ8: %d, Bounds: %d, KTile: %zu, "
               "NPanelSlice: %d\n",
               (int)h->accum, (int)h->direct_q8_input, (int)h->boundaries,
               h->k_tile, (int)h->n_panel_slice);
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_benchmark_report(skl_test_t *t) {
  const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;
  gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_test_report(t);
  gemm_rcprc_rcprc_rcprc_report_perf(t, h->steps.warmup, h->m * h->n * h->k);
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_cleanup(skl_test_t *t) {
  gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;
  skl_test_driver_free(0, h->ctx.a_raw);
  skl_test_driver_free(0, h->ctx.b_raw);
  skl_test_driver_free(0, h->ctx.c_raw);
  free(h->ctx.ref_c_raw);
  h->ctx.a_raw = NULL;
  h->ctx.a = NULL;
  h->ctx.b_raw = NULL;
  h->ctx.b = NULL;
  h->ctx.c_raw = NULL;
  h->ctx.c = NULL;
  h->ctx.ref_c_raw = NULL;
  h->ctx.ref_c = NULL;
}
