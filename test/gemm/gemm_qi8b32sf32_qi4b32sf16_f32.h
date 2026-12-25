// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @brief Test and benchmark harness for blockwise quantized GEMM/GEMV
 * (`qi8b32sf32p1x32st` x `qi4b32sf16cp8x1cstp4xe8m1cnich` -> `f32`).
 */

#pragma once

#include "skl-ref.h"
#include "skl-test-driver.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
  // Test function pointers for various steps
  // *** This field must be placed first within this struct ***
  skl_test_steps_t steps;

  // Configurable parameters
  size_t m;
  size_t n;
  size_t k;
  size_t m0;
  size_t n0;
  size_t k0;
  size_t kb0;
  size_t kb1;
  skl_qscale_location_t a_scale_location;
  skl_qscale_location_t b_scale_location;
  skl_qi4_nibble_layout_t nibble_layout;
  bool accum;

  // Extra bytes added to the A row and B panel strides.
  size_t a_pad_bytes;
  size_t b_pad_bytes;
  // Prefix offsets from the raw allocations to the active A and B buffers.
  size_t a_offset_bytes;
  size_t b_offset_bytes;
  // Extra elements at the end of each C row and sentinel elements before and
  // after the active C allocation. The active C pointer is offset by
  // c_guard, and the sentinels detect out-of-bounds writes.
  size_t c_pad;
  size_t c_guard;

  struct {
    bool boundaries;
    bool direct_q8_input;
    size_t k_tile;
    bool n_panel_slice;
    bool null_ab;
  } scenario;

  // Derived parameters & buffers (private to the test harness)
  struct {
    size_t m1;
    size_t n1;
    size_t k1;
    size_t rsa0_bytes;
    size_t csa0_bytes;
    size_t rsa1_bytes;
    size_t csa1_bytes;
    size_t a_scale_offset_bytes;
    size_t rsb0_bytes;
    size_t csb0_bytes;
    size_t rsb1_bytes;
    size_t csb1_bytes;
    size_t rsb2_bytes;
    size_t csb2_bytes;
    size_t b_scale_offset_bytes;
    size_t rsc0;
    size_t csc0;
    size_t csc1;
    size_t rsc;
    size_t src_cs1_bytes;
    size_t c_total_elems;
    uint8_t *weights;
    uint8_t *a_raw;
    uint8_t *a;
    uint8_t *b_raw;
    uint8_t *b;
    float *c_raw;
    float *c;
    float *ref_c_raw;
    float *ref_c;
  } ctx;
} gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_t;

#define GEMM_A1B01_QI8B32SF32_QI4B32SF16_F32_DEFAULTS \
  .m0 = 1, .k0 = 32, .kb0 = 4, .kb1 = 8, \
  .a_scale_location = SKL_QSCALE_TAIL, \
  .b_scale_location = SKL_QSCALE_TAIL, \
  .nibble_layout = SKL_QI4_NIBBLE_NICH, .c_pad = 3, .c_guard = 4

void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_init(skl_test_t *t);
void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_verify(skl_test_t *t);
void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_test_report(skl_test_t *t);
void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_benchmark_report(skl_test_t *t);
void gemm_a1b01_qi8b32sf32_qi4b32sf16_f32_cleanup(skl_test_t *t);
