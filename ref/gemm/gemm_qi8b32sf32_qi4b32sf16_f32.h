// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include "skl-common.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief Reference implementation for blockwise quantized GEMM/GEMV
 * (`qi8b32sf32p1x32st` x `qi4b32sf16cp8x1cstp4xe8m1cnich` -> `f32`).
 *
 * @param m - Logical number of rows in matrices A and C.
 * @param n - Logical number of columns in matrices B and C.
 * @param k - Logical inner dimension (must be a multiple of 32).
 * @param n0 - Panel width of packed matrix B in columns (must be positive and
 *             even when `k > 0`).
 * @param a - Pointer to quantized activation matrix A (`qi8b32sf32p1x32st`).
 * @param rsa1_bytes - Row stride of A in bytes (minimum `(k / 32) * 36`).
 * @param b - Pointer to repacked weight matrix B
 *            (`qi4b32sf16cp8x1cstp4xe8m1cnich`).
 * @param csb2_bytes - Column stride between `n0`-column panels of B in bytes
 *                     (minimum `(k / 32) * 18 * n0`).
 * @param c - Pointer to row-major FP32 output matrix C.
 * @param rsc - Row stride of C in `float` elements (minimum `n`).
 * @param accum - If `false`, overwrites C (`C = A * B`, never reading C);
 *                if `true`, accumulates into C (`C += A * B`).
 *
 * Defines the functional semantics of all
 * `skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_*`
 * kernels for arbitrary even panel width `n0`.
 *
 * @note Buffers `a`, `b`, and `c` must not overlap.
 */
void skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
    size_t m, size_t n, size_t k, size_t n0, const void *SKL_RESTRICT a,
    size_t rsa1_bytes, const void *SKL_RESTRICT b, size_t csb2_bytes,
    float *SKL_RESTRICT c, size_t rsc, bool accum);

/**
 * @brief Generic reference implementation for blockwise quantized GEMM.
 *
 * A is laid out as [m1 x k1] blocks of [m0 x k0] quantized values. Each A
 * block has m0 FP32 scale values, one per row, located according to
 * `a_scale_location`. For head scales, the scale array is at the block start
 * and the quantized data follows it. For tail scales, the scale array follows
 * the quantized values immediately within each block.
 * B is laid out as [k1 x n1] blocks of [kb1 x n0] blocks of [kb0 x 1]
 * quantized values, with n0 FP16 scales located according to
 * `b_scale_location`. For head scales, they precede the quantized data. For
 * tail scales, the scale array follows the quantized values immediately within
 * each block.
 * The B zero level is selected by `b_nibble_layout`. This reference
 * implementation currently supports only `SKL_QI4_NIBBLE_NICH`; NIRH is
 * reserved for future vectorization-specific verification and is rejected.
 *
 * A and B strides are in bytes because their layouts contain packed values and
 * scale metadata. C strides are in float elements.
 */
typedef enum {
  SKL_QI4_NIBBLE_NICH,
  // Reserved until the corresponding vectorized layout is verified.
  SKL_QI4_NIBBLE_NIRH,
} skl_qi4_nibble_layout_t;

typedef enum {
  SKL_QSCALE_HEAD,
  SKL_QSCALE_TAIL,
} skl_qscale_location_t;

void skl_gemm_qi8b32sf32_qi4b32sf16_f32_ref(
    size_t m, size_t n, size_t k, size_t m0, size_t n0, size_t k0,
    size_t m1, size_t n1, size_t k1, size_t kb0, size_t kb1,
    const void *SKL_RESTRICT a, size_t rsa0_bytes, size_t csa0_bytes,
    size_t rsa1_bytes, size_t csa1_bytes, skl_qscale_location_t a_scale_location,
    const void *SKL_RESTRICT b, size_t rsb0_bytes, size_t csb0_bytes,
    size_t rsb1_bytes, size_t csb1_bytes, size_t rsb2_bytes,
    size_t csb2_bytes, skl_qscale_location_t b_scale_location,
    skl_qi4_nibble_layout_t b_nibble_layout, float *SKL_RESTRICT c,
    size_t rsc0, size_t csc0, size_t rsc1, size_t csc1, bool accum);

#if defined(__cplusplus)
} // extern "C"
#endif
