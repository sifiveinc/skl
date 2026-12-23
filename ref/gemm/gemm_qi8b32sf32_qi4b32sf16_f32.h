// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include "skl-common.h"
#include <stdbool.h>
#include <stddef.h>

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

#if defined(__cplusplus)
} // extern "C"
#endif
