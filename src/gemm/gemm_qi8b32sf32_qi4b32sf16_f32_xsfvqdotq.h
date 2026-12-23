// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(__riscv_xsfvqdotq)
#error This source file requires compiler support for the Xsfvqdotq extension.
#endif

#if !defined(__riscv_zve32f)
#error This source file requires compiler support for the RISC-V Zve32f extension.
#endif

#if !defined(__riscv_zvfh)
#error This source file requires compiler support for the RISC-V Zvfh extension.
#endif

#include "skl-common.h"
#include <stdbool.h>
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief Xsfvqdotq blockwise quantized GEMM/GEMV (`qi8b32sf32` x `qi4b32sf16`
 * -> `f32`).
 *
 * @param m - Logical number of rows in matrices A and C.
 * @param n - Logical number of columns in matrices B and C.
 * @param k - Logical inner dimension (must be a multiple of 32).
 * @param a - Pointer to quantized activation matrix A (`qi8b32sf32p1x32st`).
 *            Works best when at least 4-byte aligned.
 * @param rsa1_bytes - Row stride of A in bytes (minimum `(k / 32) * 36`; works
 *                     best when a multiple of 4 for `m > 1`).
 * @param b - Pointer to repacked weight matrix B
 *            (`qi4b32sf16cp8x1cstp4xe8m1cnich`). Works best when at least
 *            4-byte aligned.
 * @param csb2_bytes - Column stride between `n0`-column panels of B in bytes
 *                     (minimum `(k / 32) * 18 * n0`; works best when a
 *                     multiple of 4 for `n > n0`).
 * @param c - Pointer to row-major FP32 output matrix C.
 * @param rsc - Row stride of C in `float` elements (minimum `n`).
 * @param accum - If `false`, overwrites C (`C = A * B`, never reading C);
 *                if `true`, accumulates into C (`C += A * B`).
 *
 * Computes `C = A * B` (`accum == false`) or `C += A * B` (`accum == true`)
 * using SiFive Xsfvqdotq 4-element 8-bit dot products (`sf.vqdot.vx`) with
 * per-32-element blockwise FP32/FP16 dequantization. Dispatches internally to
 * 3-row, 2-row, and 1-row (GEMV) register-tiled microkernels across panels of
 * width `n0 = VLMAX(e8m1) = VLMAX(e32m4)`.
 *
 * When `k == 0`, `accum == false` zero-fills C without reading it and
 * `accum == true` is a no-op.
 *
 * Functionally equivalent to calling:
 * ```
 * skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
 *     m, n, k, __riscv_vsetvlmax_e8m1(),
 *     a, rsa1_bytes,
 *     b, csb2_bytes,
 *     c, rsc,
 *     accum
 * );
 * ```
 *
 * @note If `a` is not 4-byte aligned, (`m > 1` and `rsa1_bytes` is not a
 * multiple of 4), `b` is not 4-byte aligned, or (`n > n0` and `csb2_bytes` is
 * not a multiple of 4), the kernel falls back to an unaligned 1-row
 * implementation that is unlikely to achieve peak performance.
 *
 * @note Buffers `a`, `b`, and `c` must not overlap.
 */
void skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_xsfvqdotq(
    size_t m, size_t n, size_t k, const void *SKL_RESTRICT a, size_t rsa1_bytes,
    const void *SKL_RESTRICT b, size_t csb2_bytes, float *SKL_RESTRICT c,
    size_t rsc, bool accum);

#if defined(__cplusplus)
} // extern "C"
#endif
