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
  GEMM_W_SCALE_BYTES = sizeof(uint16_t),
  GEMM_W_QUANTS_BYTES = GEMM_QBLOCK_LEN / 2,
  GEMM_W_RECORD_BYTES = GEMM_W_SCALE_BYTES + GEMM_W_QUANTS_BYTES,
  GEMM_A_RECORD_BYTES = GEMM_QBLOCK_LEN + sizeof(float),
  GEMM_B_BYTES_PER_COL = GEMM_QBLOCK_LEN / 2 + sizeof(uint16_t),
};

static bool same_f32(float actual, float expected) {
  if (isnan(actual) && isnan(expected)) {
    return true;
  }
  return actual == expected || (actual == 0.0f && expected == 0.0f);
}

static void run_generic_reference(
    const gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h, size_t k,
    const void *a, const void *b, float *c, bool accum) {
  const size_t k1 = k == h->k ? h->ctx.k1 : k / h->k0;
  skl_gemm_qi8b32sf32_qi4b32sf16_f32_ref(
      h->m, h->n, k, h->m0, h->n0, h->k0, h->ctx.m1, h->ctx.n1, k1,
      h->kb0,
      h->kb1, a, h->ctx.rsa0_bytes, h->ctx.csa0_bytes,
      h->ctx.rsa1_bytes, h->ctx.csa1_bytes, h->ctx.a_scale_offset_bytes,
      h->a_scale_location, b, h->ctx.rsb0_bytes, h->ctx.csb0_bytes,
      h->ctx.rsb1_bytes, h->ctx.csb1_bytes, h->ctx.rsb2_bytes,
      h->ctx.csb2_bytes, h->ctx.b_scale_offset_bytes, h->b_scale_location, c,
      h->ctx.rsc0, h->ctx.csc0, h->ctx.rsc, h->ctx.csc1, accum,
      h->nibble_layout);
}

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init(skl_test_t *t) {
  gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *h =
      (gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t *)t->harness;

  SKL_TEST_REQUIRE(t, init_status, h->m0 == 1);
  SKL_TEST_REQUIRE(t, init_status, h->k0 == GEMM_QBLOCK_LEN);
  SKL_TEST_REQUIRE(t, init_status, h->kb0 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->kb0 * h->kb1 == h->k0);
  SKL_TEST_REQUIRE(t, init_status, h->a_scale_location == SKL_QSCALE_TAIL);
  SKL_TEST_REQUIRE(t, init_status, h->b_scale_location == SKL_QSCALE_TAIL);
  SKL_TEST_REQUIRE(t, init_status, h->nibble_layout == SKL_QI4_NIBBLE_NICH);
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  skl_matrix_layout_t w_layout;
  skl_matrix_layout_t a_layout;
  skl_matrix_layout_t b_layout;
  SKL_TEST_REQUIRE(t, init_status,
                   skl_layout_qu4b32sf16z8cp32x1cshnirh(h->k, h->n, &w_layout));
  SKL_TEST_REQUIRE(t, init_status,
                   skl_layout_qi8b32sf32p1x32st(h->m, h->k, &a_layout));
  SKL_TEST_REQUIRE(
      t, init_status,
      skl_layout_qi4b32sf16cp8x1cstp4xe8m1cnich(h->k, h->n, h->n0, &b_layout));
  if (h->scenario.k_tile > 0) {
    SKL_TEST_REQUIRE(t, init_status,
                     h->scenario.k_tile % GEMM_QBLOCK_LEN == 0);
  }
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  SKL_TEST_REQUIRE(t, init_status, a_layout.grid_n == b_layout.grid_m);
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  h->ctx.m1 = a_layout.grid_m;
  h->ctx.n1 = b_layout.grid_n;
  h->ctx.k1 = a_layout.grid_n;
  h->ctx.a_scale_offset_bytes = h->k0;
  h->ctx.b_scale_offset_bytes = (h->k0 / 2) * h->n0;
  h->ctx.rsa0_bytes = 0;
  h->ctx.csa0_bytes = 1;
  h->ctx.csa1_bytes = h->k0 + sizeof(float);
  h->ctx.rsb0_bytes = 1;
  h->ctx.csb0_bytes = 0;
  h->ctx.rsb1_bytes = h->kb0 * (h->n0 / 2);
  h->ctx.csb1_bytes = h->kb0;
  h->ctx.src_cs1_bytes = w_layout.cs_bytes;
  h->ctx.rsa1_bytes = a_layout.rs_bytes + h->a_pad_bytes;
  h->ctx.csb2_bytes = b_layout.cs_bytes + h->b_pad_bytes;
  h->ctx.rsb2_bytes = GEMM_B_BYTES_PER_COL * h->n0;
  h->ctx.rsc = h->n + h->c_pad;
  h->ctx.rsc0 = 0;
  h->ctx.csc0 = 1;
  h->ctx.csc1 = h->n0;

  const size_t c_rows = h->m > 0 ? h->m : 4;
  const size_t c_stride = h->ctx.rsc > 0 ? h->ctx.rsc : 4;
  h->ctx.c_total_elems = c_rows * c_stride + 2 * h->c_guard;

  h->ctx.weights = NULL;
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

  static const float scales[] = {0.0f, -0.0f,  0.125f,  -0.375f,
                                 1.5f, -2.25f, 0.03125f};

  if (!h->scenario.null_ab && h->m > 0 && h->n > 0 && h->k > 0) {
    const size_t weights_bytes = h->n * h->ctx.src_cs1_bytes;
    const size_t a_bytes = h->m * h->ctx.rsa1_bytes;
    const size_t b_bytes = h->ctx.n1 * h->ctx.csb2_bytes;

    h->ctx.weights = (uint8_t *)malloc(weights_bytes);
    h->ctx.a_raw =
        (uint8_t *)skl_test_driver_alloc(0, a_bytes + h->a_offset_bytes);
    h->ctx.b_raw =
        (uint8_t *)skl_test_driver_alloc(0, b_bytes + h->b_offset_bytes);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.weights != NULL);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.a_raw != NULL);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.b_raw != NULL);
    if (t->status.init_status != SKL_TEST_PASS) {
      return;
    }

    memset(h->ctx.a_raw, 0x5a, a_bytes + h->a_offset_bytes);
    memset(h->ctx.b_raw, 0xa5, b_bytes + h->b_offset_bytes);
    h->ctx.a = h->ctx.a_raw + h->a_offset_bytes;
    h->ctx.b = h->ctx.b_raw + h->b_offset_bytes;

    for (size_t col = 0; col < h->n; ++col) {
      // Keep paired column halves distinct even for panels wider than 16.
      const size_t col_pat = col ^ (col >> 4U) ^ (col >> 8U) ^ (col >> 12U);
      for (size_t kb = 0; kb < h->k / h->k0; ++kb) {
        uint8_t *rec = h->ctx.weights + col * h->ctx.src_cs1_bytes +
                       kb * GEMM_W_RECORD_BYTES;
        const _Float16 d = h->scenario.boundaries
                               ? (_Float16)scales[2 + (col + 3 * kb) % 5]
                               : (_Float16)scales[(col + 3 * kb) % 7];
        memcpy(rec, &d, sizeof(d));
        for (size_t i = 0; i < GEMM_W_QUANTS_BYTES; ++i) {
          if (h->scenario.boundaries) {
            rec[GEMM_W_SCALE_BYTES + i] = (uint8_t)((col_pat & 15U) * 0x11U);
          } else {
            const unsigned lo = (col_pat + 3 * i + 5 * kb) & 15U;
            const unsigned hi = (2 * col_pat + 5 * i + 7 * kb + 1) & 15U;
            rec[GEMM_W_SCALE_BYTES + i] = (uint8_t)(lo | (hi << 4U));
          }
        }
      }
    }

    skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_ref(
        h->k, h->n, h->n0, h->ctx.weights, h->ctx.src_cs1_bytes, h->ctx.b,
        h->ctx.csb2_bytes);

    if (!h->scenario.direct_q8_input) {
      float *src_f32 = (float *)malloc(h->m * h->k * sizeof(float));
      SKL_TEST_REQUIRE(t, init_status, src_f32 != NULL);
      if (src_f32 == NULL) {
        return;
      }
      for (size_t row = 0; row < h->m; ++row) {
        for (size_t kb = 0; kb < h->k / h->k0; ++kb) {
          for (size_t i = 0; i < GEMM_QBLOCK_LEN; ++i) {
            const int val = (int)((11 * i + 7 * row + 3 * kb) % 53) - 26;
            src_f32[row * h->k + kb * GEMM_QBLOCK_LEN + i] =
                (row + kb) % 5 == 1
                    ? 0.0f
                    : (float)val * (float)(row + 1) * (float)(kb + 1) * 0.0625f;
          }
        }
      }
      skl_pack_f32_qi8b32sf32p1x32st_ref(h->m, h->k, src_f32, h->k, h->ctx.a,
                                         h->ctx.rsa1_bytes);
      free(src_f32);
    } else {
      int8_t *a_i8 = (int8_t *)h->ctx.a;
      for (size_t row = 0; row < h->m; ++row) {
        for (size_t kb = 0; kb < h->k / h->k0; ++kb) {
          int8_t *block =
              a_i8 + row * h->ctx.rsa1_bytes + kb * GEMM_A_RECORD_BYTES;
          const float d = (float)(_Float16)scales[(row + 2 * kb + 3) % 7];
          memcpy(block + GEMM_QBLOCK_LEN, &d, sizeof(d));
          for (size_t i = 0; i < GEMM_QBLOCK_LEN; ++i) {
            if (h->scenario.boundaries) {
              if ((row + kb) % 2 == 0) {
                block[i] = -128;
              } else {
                block[i] = 127;
              }
            } else {
              block[i] =
                  (int8_t)((int)((17 * i + 29 * row + 13 * kb) % 256) - 128);
            }
          }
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
  if (h->scenario.k_tile == 0 || h->k == 0) {
    run_generic_reference(h, h->k, h->ctx.a, h->ctx.b, h->ctx.ref_c,
                          h->accum);
  } else {
    for (size_t k0 = 0; k0 < h->k; k0 += h->scenario.k_tile) {
      const size_t k_rem = h->k - k0;
      const size_t kt = k_rem < h->scenario.k_tile ? k_rem
                                                   : h->scenario.k_tile;
      const size_t kb = k0 / h->k0;
      run_generic_reference(
          h, kt, h->ctx.a + kb * (h->k0 + sizeof(float)),
          h->ctx.b + kb * h->ctx.rsb2_bytes, h->ctx.ref_c,
          h->accum || k0 > 0);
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

  // For full-K non-empty cases, independently verify against original Q4_0
  // weights (bypassing packed B layout) to catch any layout discrepancy.
  if (h->scenario.k_tile == 0 && !h->accum && h->ctx.weights != NULL &&
      h->m > 0 &&
      h->n > 0 && h->k > 0) {
    const int8_t *a_i8 = (const int8_t *)h->ctx.a;
    for (size_t row = 0; row < h->m; ++row) {
      for (size_t col = 0; col < h->n; ++col) {
        float expected = 0.0f;
    for (size_t kb = 0; kb < h->k / h->k0; ++kb) {
          const uint8_t *w_rec = h->ctx.weights + col * h->ctx.src_cs1_bytes +
                                 kb * GEMM_W_RECORD_BYTES;
          const int8_t *a_block =
              a_i8 + row * h->ctx.rsa1_bytes + kb * GEMM_A_RECORD_BYTES;
          float a_scale = 0.0f;
          _Float16 w_scale = (_Float16)0.0f;
          memcpy(&a_scale, a_block + GEMM_QBLOCK_LEN, sizeof(a_scale));
          memcpy(&w_scale, w_rec, sizeof(w_scale));
          int32_t dot = 0;
          for (size_t i = 0; i < GEMM_QBLOCK_LEN; ++i) {
            const int q =
                i < GEMM_W_QUANTS_BYTES
                    ? (int)(w_rec[GEMM_W_SCALE_BYTES + i] & 0x0fU)
                    : (w_rec[GEMM_W_SCALE_BYTES + i - GEMM_W_QUANTS_BYTES] >>
                       4U);
            dot += (int32_t)a_block[i] * (q - 8);
          }
          expected = fmaf((float)dot * a_scale, (float)w_scale, expected);
        }
        const float actual = h->ctx.c[row * h->ctx.rsc + col];
        if (!same_f32(actual, expected)) {
          SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                       "direct Q4_0 mismatch [%zu, %zu]: %f != %f\n", row, col,
                       actual, expected);
          t->status.verify_status = SKL_TEST_FAIL;
          return;
        }
      }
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
               (int)h->accum, (int)h->scenario.direct_q8_input,
               (int)h->scenario.boundaries, h->scenario.k_tile,
               (int)h->scenario.n_panel_slice);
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
  free(h->ctx.weights);
  skl_test_driver_free(0, h->ctx.a_raw);
  skl_test_driver_free(0, h->ctx.b_raw);
  skl_test_driver_free(0, h->ctx.c_raw);
  free(h->ctx.ref_c_raw);
  h->ctx.weights = NULL;
  h->ctx.a_raw = NULL;
  h->ctx.a = NULL;
  h->ctx.b_raw = NULL;
  h->ctx.b = NULL;
  h->ctx.c_raw = NULL;
  h->ctx.c = NULL;
  h->ctx.ref_c_raw = NULL;
  h->ctx.ref_c = NULL;
}
