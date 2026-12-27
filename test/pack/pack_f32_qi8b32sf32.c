// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Implementation of the FP32 -> qi8b32sf32p1x32st quantization and
 * packing test harness.
 */

#include "pack_f32_qi8b32sf32.h"
#include "pack/skl_test_pack.h"
#include "ref/quant.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include "skl-test-layout.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { PACK_Q8_SENTINEL = 0xa5 };

static uint32_t next_u32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13U;
  x ^= x >> 17U;
  x ^= x << 5U;
  *state = x;
  return x;
}

static float next_f32_range(uint32_t *state, float lo, float hi) {
  const float u = (float)(next_u32(state) & 0x00ffffffU) / (float)0x01000000U;
  return lo + u * (hi - lo);
}

void pack_f32_qi8b32sf32_init(skl_test_t *t) {
  pack_f32_qi8b32sf32_t *h = (pack_f32_qi8b32sf32_t *)t->harness;

  SKL_TEST_REQUIRE(t, init_status, h->m0 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->k0 > 0);
  SKL_TEST_REQUIRE(t, init_status,
                   h->scale_location == SKL_QSCALE_HEAD ||
                       h->scale_location == SKL_QSCALE_TAIL);

  skl_matrix_layout_t dst_layout;
  SKL_TEST_REQUIRE(t, init_status,
                   skl_layout_qi8b32sf32p1x32st(h->m, h->k, &dst_layout));
  if (h->partition_nth > 0) {
    SKL_TEST_REQUIRE(t, init_status, h->src_pad == 0 && h->dst_pad_bytes == 0);
  }
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  h->ctx.k1 = dst_layout.grid_n;
  h->ctx.rs = h->k + h->src_pad;
  h->ctx.min_rs1_bytes = dst_layout.rs_bytes;
  h->ctx.dst_rs1_bytes = h->ctx.min_rs1_bytes + h->dst_pad_bytes;
  h->ctx.output_bytes = h->m * h->ctx.dst_rs1_bytes;

  const size_t src_elems = h->m * h->ctx.rs;
  const size_t src_alloc_bytes =
      (src_elems > 0 ? src_elems : 4) * sizeof(float);
  h->ctx.dst_alloc_bytes =
      h->ctx.output_bytes + 2 * h->guard_bytes + h->dst_offset_bytes;
  if (h->ctx.dst_alloc_bytes == 0) {
    h->ctx.dst_alloc_bytes = 16;
  }

  h->ctx.src = (float *)skl_test_driver_alloc(0, src_alloc_bytes);
  h->ctx.dst_raw = (uint8_t *)skl_test_driver_alloc(0, h->ctx.dst_alloc_bytes);
  SKL_TEST_REQUIRE(t, init_status, h->ctx.src != NULL);
  SKL_TEST_REQUIRE(t, init_status, h->ctx.dst_raw != NULL);
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  for (size_t i = 0; i < (src_elems > 0 ? src_elems : 4); ++i) {
    h->ctx.src[i] = 999.0f;
  }
  memset(h->ctx.dst_raw, PACK_Q8_SENTINEL, h->ctx.dst_alloc_bytes);
  h->ctx.dst = h->ctx.dst_raw + h->guard_bytes + h->dst_offset_bytes;

  uint32_t rng =
      (uint32_t)(h->m * 37 + h->k + h->src_pad * 13 + h->dst_pad_bytes + 1);
  for (size_t row = 0; row < h->m; ++row) {
    for (size_t col = 0; col < h->k; ++col) {
      if (h->pattern == PACK_Q8_PATTERN_ZERO) {
        h->ctx.src[row * h->ctx.rs + col] = 0.0f;
      } else if (h->pattern == PACK_Q8_PATTERN_HALFWAY) {
        // Set max_abs = 127.0f so d = 1.0f and exact half-integers test RMM.
        const size_t lane = col % PACK_Q8_BLOCK_LEN;
        if (lane == 0) {
          h->ctx.src[row * h->ctx.rs + col] = 127.0f;
        } else if (lane == 1) {
          h->ctx.src[row * h->ctx.rs + col] = -127.0f;
        } else {
          const int signed_idx = (int)lane - 16;
          h->ctx.src[row * h->ctx.rs + col] =
              (float)signed_idx + (signed_idx >= 0 ? 0.5f : -0.5f);
        }
      } else {
        h->ctx.src[row * h->ctx.rs + col] = next_f32_range(&rng, -32.0f, 32.0f);
      }
    }
  }

  h->ctx.ref_dst_raw = NULL;
  h->ctx.ref_dst = NULL;
  if (h->steps.verify != NULL) {
    h->ctx.ref_dst_raw = (uint8_t *)malloc(h->ctx.dst_alloc_bytes);
    SKL_TEST_REQUIRE(t, init_status, h->ctx.ref_dst_raw != NULL);
    if (h->ctx.ref_dst_raw != NULL) {
      memcpy(h->ctx.ref_dst_raw, h->ctx.dst_raw, h->ctx.dst_alloc_bytes);
      h->ctx.ref_dst =
          h->ctx.ref_dst_raw + h->guard_bytes + h->dst_offset_bytes;
    }
  }
}

void pack_f32_qi8b32sf32_verify(skl_test_t *t) {
  const pack_f32_qi8b32sf32_t *h = (const pack_f32_qi8b32sf32_t *)t->harness;

  const size_t m1 = (h->m + h->m0 - 1) / h->m0;
  const size_t k1 = (h->k + h->k0 - 1) / h->k0;

  skl_pack_f32_qi8b32sf32_ref(h->m, h->k, h->m0, h->k0, m1, k1, h->ctx.src,
                              h->ctx.rs, 1, h->ctx.ref_dst, h->dst_rs0_bytes,
                              h->dst_cs0_bytes, h->ctx.dst_rs1_bytes,
                              h->dst_cs1_bytes, h->scale_location);

  // Check guard bytes before and after output buffer
  const size_t front_guard = h->guard_bytes + h->dst_offset_bytes;
  for (size_t i = 0; i < front_guard; ++i) {
    if (h->ctx.dst_raw[i] != PACK_Q8_SENTINEL) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "front output guard overwritten at %zu\n", i);
      t->status.verify_status = SKL_TEST_FAIL;
      return;
    }
  }
  for (size_t i = 0; i < h->guard_bytes; ++i) {
    if (h->ctx.dst_raw[front_guard + h->ctx.output_bytes + i] !=
        PACK_Q8_SENTINEL) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "rear output guard overwritten at %zu\n", i);
      t->status.verify_status = SKL_TEST_FAIL;
      return;
    }
  }

  // Check per-row trailing padding bytes were not overwritten
  for (size_t row = 0; row < h->m; ++row) {
    const uint8_t *row_ptr = h->ctx.dst + row * h->ctx.dst_rs1_bytes;
    for (size_t off = h->ctx.min_rs1_bytes; off < h->ctx.dst_rs1_bytes; ++off) {
      if (row_ptr[off] != PACK_Q8_SENTINEL) {
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "row %zu padding overwritten at offset %zu\n", row, off);
        t->status.verify_status = SKL_TEST_FAIL;
        return;
      }
    }
  }

  // Byte-exact comparison against reference output
  if (h->ctx.output_bytes > 0 &&
      memcmp(h->ctx.dst, h->ctx.ref_dst, h->ctx.output_bytes) != 0) {
    for (size_t i = 0; i < h->ctx.output_bytes; ++i) {
      if (h->ctx.dst[i] != h->ctx.ref_dst[i]) {
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "byte [%zu]: 0x%02x != ref 0x%02x\n", i, h->ctx.dst[i],
                     h->ctx.ref_dst[i]);
        break;
      }
    }
    t->status.verify_status = SKL_TEST_FAIL;
    return;
  }

  // Independently verify FP32 scale bit-pattern and int8 quantized values
  const int8_t *q = (const int8_t *)h->ctx.dst;
  for (size_t row = 0; row < h->m; ++row) {
    for (size_t kb = 0; kb < h->ctx.k1; ++kb) {
      const float *src_block =
          h->ctx.src + row * h->ctx.rs + kb * PACK_Q8_BLOCK_LEN;
      const int8_t *actual =
          q + row * h->ctx.dst_rs1_bytes + kb * PACK_Q8_RECORD_BYTES;
      float amax = 0.0f;
      for (size_t i = 0; i < PACK_Q8_BLOCK_LEN; ++i) {
        const float abs_val = fabsf(src_block[i]);
        if (abs_val > amax) {
          amax = abs_val;
        }
      }
      const float expected_d = amax / 127.0f;
      uint32_t actual_d_bits = 0;
      uint32_t expected_d_bits = 0;
      memcpy(&actual_d_bits, actual + PACK_Q8_BLOCK_LEN, sizeof(actual_d_bits));
      memcpy(&expected_d_bits, &expected_d, sizeof(expected_d_bits));
      if (actual_d_bits != expected_d_bits) {
        float actual_d = 0.0f;
        memcpy(&actual_d, &actual_d_bits, sizeof(actual_d));
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "scale mismatch row=%zu kb=%zu: %f != %f\n", row, kb,
                     actual_d, expected_d);
        t->status.verify_status = SKL_TEST_FAIL;
        return;
      }
      const float id = expected_d != 0.0f ? 1.0f / expected_d : 0.0f;
      for (size_t i = 0; i < PACK_Q8_BLOCK_LEN; ++i) {
        const int8_t expected_q = (int8_t)roundf(src_block[i] * id);
        if (actual[i] != expected_q) {
          SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                       "quant mismatch row=%zu kb=%zu lane=%zu: %d != %d\n",
                       row, kb, i, (int)actual[i], (int)expected_q);
          t->status.verify_status = SKL_TEST_FAIL;
          return;
        }
      }
    }
  }
}

void pack_f32_qi8b32sf32_test_report(skl_test_t *t) {
  const pack_f32_qi8b32sf32_t *h = (const pack_f32_qi8b32sf32_t *)t->harness;
  SKL_TEST_LOG(t, SKL_TEST_LOG_INFO,
               "M: %zu, K: %zu, RS: %zu, DstRS1: %zu B, PartNth: %zu\n", h->m,
               h->k, h->ctx.rs, h->ctx.dst_rs1_bytes, h->partition_nth);
}

void pack_f32_qi8b32sf32_benchmark_report(skl_test_t *t) {
  const pack_f32_qi8b32sf32_t *h = (const pack_f32_qi8b32sf32_t *)t->harness;
  pack_f32_qi8b32sf32_test_report(t);
  pack_rc_rcprc_report_perf(t, h->steps.warmup, h->m * h->k);
}

void pack_f32_qi8b32sf32_cleanup(skl_test_t *t) {
  pack_f32_qi8b32sf32_t *h = (pack_f32_qi8b32sf32_t *)t->harness;
  skl_test_driver_free(0, h->ctx.src);
  skl_test_driver_free(0, h->ctx.dst_raw);
  free(h->ctx.ref_dst_raw);
  h->ctx.src = NULL;
  h->ctx.dst_raw = NULL;
  h->ctx.dst = NULL;
  h->ctx.ref_dst_raw = NULL;
  h->ctx.ref_dst = NULL;
}
