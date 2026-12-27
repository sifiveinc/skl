// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Implementation of the Q4_0 weight repacking test harness.
 */

#include "pack_qu4b32sf16z8_qi4b32sf16.h"
#include "pack/skl_test_pack.h"
#include "ref/quant.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include "skl-test-layout.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
  PACK_Q4_SRC_PAD_BYTE = 0x5c,
  PACK_Q4_SENTINEL = 0xa5,
  PACK_Q4_BLOCK_LEN = 32,
  PACK_Q4_SCALE_BYTES = sizeof(uint16_t),
  PACK_Q4_QUANTS_BYTES = PACK_Q4_BLOCK_LEN / 2,
  PACK_Q4_RECORD_BYTES = PACK_Q4_SCALE_BYTES + PACK_Q4_QUANTS_BYTES,
};

static uint32_t next_u32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13U;
  x ^= x >> 17U;
  x ^= x << 5U;
  *state = x;
  return x;
}

static int8_t expected_quantized_weight(const uint8_t *src,
                                        size_t src_cs1_bytes, size_t n,
                                        size_t k) {
  const uint8_t *rec =
      src + n * src_cs1_bytes + (k / PACK_Q4_BLOCK_LEN) * PACK_Q4_RECORD_BYTES;
  const size_t in_block = k % PACK_Q4_BLOCK_LEN;
  const uint8_t q = in_block < PACK_Q4_QUANTS_BYTES
                        ? (uint8_t)(rec[PACK_Q4_SCALE_BYTES + in_block] & 0x0fU)
                        : (uint8_t)(rec[PACK_Q4_SCALE_BYTES + in_block -
                                        PACK_Q4_QUANTS_BYTES] >>
                                    4U);
  return (int8_t)((int)q - 8);
}

void pack_qu4b32sf16z8_qi4b32sf16_init(skl_test_t *t) {
  pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;

  SKL_TEST_REQUIRE(t, init_status, h->src_n0 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->k0 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->kd0 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->kd1 > 0);
  SKL_TEST_REQUIRE(t, init_status, h->k0 == h->kd0 * h->kd1);
  SKL_TEST_REQUIRE(t, init_status, h->src_n0 == 1);
  SKL_TEST_REQUIRE(t, init_status, h->k0 == PACK_Q4_BLOCK_LEN);
  SKL_TEST_REQUIRE(t, init_status,
                   h->src_scale_location == SKL_QSCALE_HEAD ||
                       h->src_scale_location == SKL_QSCALE_TAIL);
  SKL_TEST_REQUIRE(t, init_status, h->src_nibble_layout == SKL_QI4_NIBBLE_NIRH);
  SKL_TEST_REQUIRE(t, init_status,
                   h->dst_scale_location == SKL_QSCALE_HEAD ||
                       h->dst_scale_location == SKL_QSCALE_TAIL);
  SKL_TEST_REQUIRE(t, init_status, h->dst_nibble_layout == SKL_QI4_NIBBLE_NICH);

  skl_matrix_layout_t src_layout;
  skl_matrix_layout_t dst_layout;
  SKL_TEST_REQUIRE(
      t, init_status,
      skl_layout_qu4b32sf16z8cp32x1cshnirh(h->k, h->n, &src_layout));
  SKL_TEST_REQUIRE(t, init_status,
                   skl_layout_qi4b32sf16cp8x1cstp4xe8m1cnich(
                       h->k, h->n, h->dst_n0, &dst_layout));
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  h->ctx.k1 = dst_layout.grid_m;
  h->ctx.dst_n1 = dst_layout.grid_n;
  h->ctx.record_bytes = dst_layout.rs_bytes;
  h->ctx.dense_panel_bytes = dst_layout.cs_bytes;
  h->ctx.src_rs0_bytes = PACK_Q4_RECORD_BYTES;
  h->ctx.src_cs0_bytes = 0;
  h->ctx.src_rs1_bytes = PACK_Q4_RECORD_BYTES;
  h->ctx.src_cs1_bytes = src_layout.cs_bytes + h->src_pad_bytes;
  h->ctx.dst_rs0_bytes = 1;
  h->ctx.dst_cs0_bytes = 0;
  h->ctx.dst_rs1_bytes = h->kd0 * (h->dst_n0 / 2);
  h->ctx.dst_cs1_bytes = h->kd0;
  h->ctx.dst_rs2_bytes = h->ctx.record_bytes;
  h->ctx.dst_cs2_bytes = h->ctx.dense_panel_bytes + h->dst_pad_bytes;
  h->ctx.src_total_bytes = h->n * h->ctx.src_cs1_bytes;
  h->ctx.output_bytes = h->ctx.dst_n1 * h->ctx.dst_cs2_bytes;

  const size_t src_alloc =
      (h->ctx.src_total_bytes > 0 ? h->ctx.src_total_bytes : 16) +
      h->src_offset_bytes;
  h->ctx.dst_alloc_bytes =
      h->ctx.output_bytes + 2 * h->guard_bytes + h->dst_offset_bytes;
  if (h->ctx.dst_alloc_bytes == 0) {
    h->ctx.dst_alloc_bytes = 16;
  }

  h->ctx.src_raw = (uint8_t *)skl_test_driver_alloc(0, src_alloc);
  h->ctx.dst_raw = (uint8_t *)skl_test_driver_alloc(0, h->ctx.dst_alloc_bytes);
  SKL_TEST_REQUIRE(t, init_status, h->ctx.src_raw != NULL);
  SKL_TEST_REQUIRE(t, init_status, h->ctx.dst_raw != NULL);
  if (t->status.init_status != SKL_TEST_PASS) {
    return;
  }

  memset(h->ctx.src_raw, PACK_Q4_SRC_PAD_BYTE, src_alloc);
  memset(h->ctx.dst_raw, PACK_Q4_SENTINEL, h->ctx.dst_alloc_bytes);
  h->ctx.src = h->ctx.src_raw + h->src_offset_bytes;
  h->ctx.dst = h->ctx.dst_raw + h->guard_bytes + h->dst_offset_bytes;

  static const uint16_t special_scales[] = {0x0000U, 0x8000U, 0x3c00U,
                                            0xbc00U, 0x7e01U, 0x1234U};
  uint32_t rng = (uint32_t)(h->k * 31 + h->n * 17 + h->dst_n0 + 1);

  for (size_t col = 0; col < h->n; ++col) {
    for (size_t kb = 0; kb < h->ctx.k1; ++kb) {
      uint8_t *rec =
          h->ctx.src + col * h->ctx.src_cs1_bytes + kb * PACK_Q4_RECORD_BYTES;
      uint16_t scale = 0;
      if (h->pattern == PACK_Q4_PATTERN_SPECIAL_SCALES) {
        scale = special_scales[(col * h->ctx.k1 + kb) % 6];
        memcpy(rec, &scale, sizeof(scale));
        for (size_t i = 0; i < PACK_Q4_QUANTS_BYTES; ++i) {
          const unsigned lo = (col + 3 * i + 5 * kb) & 0x0fU;
          const unsigned hi = (2 * col + i + 7 * kb + 1) & 0x0fU;
          rec[PACK_Q4_SCALE_BYTES + i] = (uint8_t)(lo | (hi << 4U));
        }
      } else if (h->pattern == PACK_Q4_PATTERN_ALL_NIBBLES) {
        const size_t local_n = col % h->dst_n0;
        const bool is_high_half = local_n >= h->dst_n0 / 2;
        scale = is_high_half ? 0x8000U : 0xbc00U;
        memcpy(rec, &scale, sizeof(scale));
        for (size_t i = 0; i < PACK_Q4_QUANTS_BYTES; ++i) {
          const unsigned pattern = (unsigned)((kb * 16 + i) & 0xffU);
          const unsigned nib =
              is_high_half ? ((pattern >> 4U) & 0x0fU) : (pattern & 0x0fU);
          rec[PACK_Q4_SCALE_BYTES + i] = (uint8_t)(nib * 0x11U);
        }
      } else {
        scale = (uint16_t)(next_u32(&rng) & 0xffffU);
        memcpy(rec, &scale, sizeof(scale));
        for (size_t i = 0; i < PACK_Q4_QUANTS_BYTES; ++i) {
          rec[PACK_Q4_SCALE_BYTES + i] = (uint8_t)(next_u32(&rng) & 0xffU);
        }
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

void pack_qu4b32sf16z8_qi4b32sf16_verify(skl_test_t *t) {
  const pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (const pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;

  const size_t k1 = (h->k + h->k0 - 1) / h->k0;
  const size_t dst_n1 = (h->n + h->dst_n0 - 1) / h->dst_n0;
  const size_t src_n1 = (h->n + h->src_n0 - 1) / h->src_n0;
  skl_pack_qu4sf16z8_qi4sf16_ref(
      h->k, h->n, h->k0, k1, h->src_n0, src_n1, h->ctx.src,
      h->ctx.src_rs0_bytes, h->ctx.src_cs0_bytes, h->ctx.src_rs1_bytes,
      h->ctx.src_cs1_bytes, h->dst_n0, dst_n1, h->kd0, h->kd1,
      h->src_scale_location, h->src_nibble_layout, h->ctx.ref_dst,
      h->ctx.dst_rs0_bytes, h->ctx.dst_cs0_bytes, h->ctx.dst_rs1_bytes,
      h->ctx.dst_cs1_bytes, h->ctx.dst_rs2_bytes, h->ctx.dst_cs2_bytes,
      h->dst_scale_location, h->dst_nibble_layout);

  // Check guard bytes before and after output buffer
  const size_t front_guard = h->guard_bytes + h->dst_offset_bytes;
  for (size_t i = 0; i < front_guard; ++i) {
    if (h->ctx.dst_raw[i] != PACK_Q4_SENTINEL) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "front output guard overwritten at %zu\n", i);
      t->status.verify_status = SKL_TEST_FAIL;
      return;
    }
  }
  for (size_t i = 0; i < h->guard_bytes; ++i) {
    if (h->ctx.dst_raw[front_guard + h->ctx.output_bytes + i] !=
        PACK_Q4_SENTINEL) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "rear output guard overwritten at %zu\n", i);
      t->status.verify_status = SKL_TEST_FAIL;
      return;
    }
  }

  // Check inter-panel padding bytes were not overwritten
  for (size_t panel = 0; panel < h->ctx.dst_n1; ++panel) {
    const uint8_t *pad =
        h->ctx.dst + panel * h->ctx.dst_cs2_bytes + h->ctx.dense_panel_bytes;
    for (size_t i = 0; i < h->dst_pad_bytes; ++i) {
      if (pad[i] != PACK_Q4_SENTINEL) {
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "panel %zu padding overwritten at %zu\n", panel, i);
        t->status.verify_status = SKL_TEST_FAIL;
        return;
      }
    }
  }

  // Byte-exact comparison against reference implementation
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

  // Independent element-by-element & scale verification directly from src
  if (h->k == 0 || h->n == 0) {
    return;
  }
  const size_t half_width = h->dst_n0 / 2;
  for (size_t panel = 0; panel < h->ctx.dst_n1; ++panel) {
    const uint8_t *panel_base = h->ctx.dst + panel * h->ctx.dst_cs2_bytes;
    for (size_t local_n = 0; local_n < h->dst_n0; ++local_n) {
      const size_t col = panel * h->dst_n0 + local_n;
      for (size_t kb = 0; kb < h->ctx.k1; ++kb) {
        const uint8_t *record = panel_base + kb * h->ctx.record_bytes;
        uint16_t scale = 0;
        memcpy(&scale,
               record + PACK_Q4_QUANTS_BYTES * h->dst_n0 +
                   local_n * sizeof(uint16_t),
               sizeof(scale));
        uint16_t expected_scale = 0;
        if (col < h->n) {
          memcpy(&expected_scale,
                 h->ctx.src + col * h->ctx.src_cs1_bytes +
                     kb * PACK_Q4_RECORD_BYTES,
                 sizeof(expected_scale));
        }
        if (scale != expected_scale) {
          SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                       "scale mismatch panel=%zu local_n=%zu kb=%zu: "
                       "0x%04x != 0x%04x\n",
                       panel, local_n, kb, scale, expected_scale);
          t->status.verify_status = SKL_TEST_FAIL;
          return;
        }
      }
      for (size_t kk = 0; kk < h->k; ++kk) {
        const uint8_t *record =
            panel_base + (kk / PACK_Q4_BLOCK_LEN) * h->ctx.record_bytes;
        const size_t tile_offset =
            ((kk % PACK_Q4_BLOCK_LEN) / 4) * 2 * h->dst_n0;
        const uint8_t packed =
            record[tile_offset + 4 * (local_n % half_width) + kk % 4];
        const uint8_t nibble = local_n < half_width ? (uint8_t)(packed & 0x0fU)
                                                    : (uint8_t)(packed >> 4U);
        const int8_t actual =
            (int8_t)(nibble < 8 ? (int)nibble : (int)nibble - 16);
        int8_t expected = 0;
        if (col < h->n) {
          expected = expected_quantized_weight(h->ctx.src, h->ctx.src_cs1_bytes,
                                               col, kk);
        }
        if (actual != expected) {
          SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                       "quant mismatch panel=%zu local_n=%zu k=%zu: %d != %d\n",
                       panel, local_n, kk, (int)actual, (int)expected);
          t->status.verify_status = SKL_TEST_FAIL;
          return;
        }
      }
    }
  }
}

void pack_qu4b32sf16z8_qi4b32sf16_test_report(skl_test_t *t) {
  const pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (const pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;
  SKL_TEST_LOG(t, SKL_TEST_LOG_INFO,
               "K: %zu, N: %zu, N0: %zu, SrcCS1: %zu B, DstCS2: %zu B, "
               "PartN: %zu, PartK: %zu\n",
               h->k, h->n, h->dst_n0, h->ctx.src_cs1_bytes,
               h->ctx.dst_cs2_bytes, h->partition_n_nth, h->partition_k_nth);
}

void pack_qu4b32sf16z8_qi4b32sf16_benchmark_report(skl_test_t *t) {
  const pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (const pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;
  pack_qu4b32sf16z8_qi4b32sf16_test_report(t);
  const size_t output_elements = h->k * h->ctx.dst_n1 * h->dst_n0;
  pack_rc_rcprc_report_perf(t, h->steps.warmup, output_elements);
}

void pack_qu4b32sf16z8_qi4b32sf16_cleanup(skl_test_t *t) {
  pack_qu4b32sf16z8_qi4b32sf16_t *h =
      (pack_qu4b32sf16z8_qi4b32sf16_t *)t->harness;
  skl_test_driver_free(0, h->ctx.src_raw);
  skl_test_driver_free(0, h->ctx.dst_raw);
  free(h->ctx.ref_dst_raw);
  h->ctx.src_raw = NULL;
  h->ctx.src = NULL;
  h->ctx.dst_raw = NULL;
  h->ctx.dst = NULL;
  h->ctx.ref_dst_raw = NULL;
  h->ctx.ref_dst = NULL;
}
