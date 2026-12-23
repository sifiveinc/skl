// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Test and benchmark harness for Q4_0 weight repacking
 * (`qu4b32sf16z8cp32x1cshnirh` -> `qi4b32sf16cp8x1cstp4xe8m1cnich`).
 */

#pragma once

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
  size_t n0;
  size_t src_pad_bytes;
  size_t dst_pad_bytes;
  size_t src_offset_bytes;
  size_t dst_offset_bytes;
  size_t guard_bytes;
  pack_q4_pattern_t pattern;
  size_t partition_n_nth;
  size_t partition_k_nth;

  // Derived parameters & buffers (private to the test harness)
  struct {
    size_t kb_count;
    size_t panels;
    size_t record_bytes;
    size_t dense_panel_bytes;
    size_t src_cs1_bytes;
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

#define PACK_QU4B32SF16Z8_QI4B32SF16_DEFAULTS .guard_bytes = 16

void pack_qu4b32sf16z8_qi4b32sf16_init(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_verify(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_test_report(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_benchmark_report(skl_test_t *t);
void pack_qu4b32sf16z8_qi4b32sf16_cleanup(skl_test_t *t);
