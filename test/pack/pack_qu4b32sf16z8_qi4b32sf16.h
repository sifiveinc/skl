// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Test and benchmark harness for Q4_0 weight repacking
 * (`qu4b32sf16z8cp32x1cshnirh` -> `qi4b32sf16cp8x1cstp4xe8m1cnich`).
 */

#pragma once

#include "ref/quant.h"
#include "skl-test-driver.h"
#include <stddef.h>
#include <stdint.h>

typedef enum {
  PACK_Q4_PATTERN_RANDOM = 0,
  PACK_Q4_PATTERN_SPECIAL_SCALES,
  PACK_Q4_PATTERN_ALL_NIBBLES,
} pack_q4_pattern_t;

typedef struct {
  // Test function pointers for various steps
  // *** This field must be placed first within this struct ***
  skl_test_steps_t steps;

  // Configurable parameters
  size_t k;
  size_t n;
  size_t src_n0;
  size_t k0;
  size_t dst_n0;
  size_t kd0;
  size_t kd1;
  skl_qscale_location_t src_scale_location;
  skl_qi4_nibble_layout_t src_nibble_layout;
  skl_qscale_location_t dst_scale_location;
  skl_qi4_nibble_layout_t dst_nibble_layout;

  // Input/output perturbations.
  size_t src_pad_bytes;
  size_t dst_pad_bytes;
  size_t src_offset_bytes;
  size_t dst_offset_bytes;
  size_t guard_bytes;

  // Test generation and execution controls.
  pack_q4_pattern_t pattern;
  size_t partition_n_nth;
  size_t partition_k_nth;

  // Derived parameters & buffers (private to the test harness)
  struct {
    size_t k1;
    size_t dst_n1;
    size_t record_bytes;
    size_t dense_panel_bytes;
    size_t src_rs0_bytes;
    size_t src_cs0_bytes;
    size_t src_rs1_bytes;
    size_t src_cs1_bytes;
    size_t dst_rs0_bytes;
    size_t dst_cs0_bytes;
    size_t dst_rs1_bytes;
    size_t dst_cs1_bytes;
    size_t dst_rs2_bytes;
    size_t dst_cs2_bytes;
    size_t src_total_bytes;
    size_t output_bytes;
    size_t dst_alloc_bytes;
    uint8_t *src_raw;
    uint8_t *src;
    uint8_t *dst_raw;
    uint8_t *dst;
    uint8_t *ref_dst_raw;
    uint8_t *ref_dst;
  } ctx;
} pack_qu4b32sf16z8_qi4b32sf16_t;

#define PACK_QU4B32SF16Z8_QI4B32SF16_DEFAULTS                                  \
  .src_n0 = 1, .k0 = 32, .kd0 = 4, .kd1 = 8,                                   \
  .src_scale_location = SKL_QSCALE_HEAD,                                       \
  .src_nibble_layout = SKL_QI4_NIBBLE_NIRH,                                    \
  .dst_scale_location = SKL_QSCALE_TAIL,                                       \
  .dst_nibble_layout = SKL_QI4_NIBBLE_NICH, .guard_bytes = 16

void pack_qu4b32sf16z8_qi4b32sf16_init(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_verify(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_test_report(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_benchmark_report(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_cleanup(skl_test_t *t);
