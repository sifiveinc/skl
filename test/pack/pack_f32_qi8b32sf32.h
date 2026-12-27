// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Test and benchmark harness for FP32 activation quantization and
 * packing (`f32` -> `qi8b32sf32p1x32st`).
 */

#pragma once

#include "ref/quant.h"
#include "skl-test-driver.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
  PACK_Q8_PATTERN_RANDOM = 0,
  PACK_Q8_PATTERN_ZERO,
  PACK_Q8_PATTERN_HALFWAY,
} pack_q8_pattern_t;

enum {
  PACK_Q8_BLOCK_LEN = 32,
  PACK_Q8_RECORD_BYTES = PACK_Q8_BLOCK_LEN + sizeof(float),
};

typedef struct {
  // Test function pointers for various steps
  // *** This field must be placed first within this struct ***
  skl_test_steps_t steps;

  // Configurable parameters
  size_t m;
  size_t k;
  size_t m0;
  size_t k0;
  size_t dst_rs0_bytes;
  size_t dst_cs0_bytes;
  size_t dst_cs1_bytes;
  skl_qscale_location_t scale_location;

  // Input/output perturbations.
  size_t src_pad;
  size_t dst_pad_bytes;
  size_t dst_offset_bytes;
  size_t guard_bytes;

  // Test generation and execution controls.
  pack_q8_pattern_t pattern;
  size_t partition_nth;

  // Derived parameters & buffers (private to the test harness)
  struct {
    size_t k1;
    size_t rs;
    size_t min_rs1_bytes;
    size_t dst_rs1_bytes;
    size_t output_bytes;
    size_t dst_alloc_bytes;
    float *src;
    uint8_t *dst_raw;
    uint8_t *dst;
    uint8_t *ref_dst_raw;
    uint8_t *ref_dst;
  } ctx;
} pack_f32_qi8b32sf32_t;

#define PACK_F32_QI8B32SF32_DEFAULTS                                           \
  .m0 = 1, .k0 = PACK_Q8_BLOCK_LEN, .dst_rs0_bytes = 0, .dst_cs0_bytes = 1,    \
  .dst_cs1_bytes = PACK_Q8_RECORD_BYTES, .scale_location = SKL_QSCALE_TAIL,    \
  .guard_bytes = 16

void pack_f32_qi8b32sf32_init(skl_test_t *t);
void pack_f32_qi8b32sf32_verify(skl_test_t *t);
void pack_f32_qi8b32sf32_test_report(skl_test_t *t);
void pack_f32_qi8b32sf32_benchmark_report(skl_test_t *t);
void pack_f32_qi8b32sf32_cleanup(skl_test_t *t);
