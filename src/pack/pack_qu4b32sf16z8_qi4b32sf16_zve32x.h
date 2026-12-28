// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(__riscv_zve32x)
#error This file requires the Zve32x extension
#endif

#include "skl-common.h"
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief RVV-based Q4_0 weight repacking kernel for Zvdot4a8i GEMM/GEMV.
 *
 * @param k - Logical number of rows in the weight matrix (must be a multiple
 *            of 32).
 * @param n - Logical number of columns in the weight matrix.
 * @param src - Input Q4_0 weight matrix (`qu4b32sf16z8cp32x1cshnirh`). Works
 *              best when at least 2-byte aligned.
 * @param src_cs1_bytes - Column stride between columns of `src` in bytes
 *                        (minimum `(k / 32) * 18`; works best when a multiple
 *                        of 2 for `n > 1`).
 * @param dst - Output repacked weight matrix
 *              (`qi4b32sf16cp8x1cstp4xe8m1cnich`). Works best when at least
 *              4-byte aligned.
 * @param dst_cs2_bytes - Column stride between `n0`-column panels of `dst` in
 *                        bytes (minimum `(k / 32) * 18 * n0`; works best when
 *                        a multiple of 4 for `n > n0`).
 *
 * Converts column-major GGML Q4_0 weights (`qu4b32sf16z8cp32x1cshnirh`) into
 * the Zvdot4a8i-friendly repacked weight format
 * (`qi4b32sf16cp8x1cstp4xe8m1cnich`) with target panel width `n0 =
 * VLMAX(e8m1)`. Applies the `-8` zero-point shift (`q_B = q_W - 8`), transforms
 * row-half nibble interleaving (`nirh`) into column-half nibble interleaving
 * (`nich`), relocates FP16 scales from record head to record tail bit-for-bit,
 * and zero-pads tail N columns and scales.
 *
 * Functionally equivalent to calling:
 * ```
 * skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xn0cnich_ref(
 *     k, n, __riscv_vsetvlmax_e8m1(),
 *     src, src_cs1_bytes,
 *     dst, dst_cs2_bytes
 * );
 * ```
 *
 * @note If `src` is not 2-byte aligned, (`n > 1` and `src_cs1_bytes` is not a
 * multiple of 2), `dst` is not 4-byte aligned, or (`n > n0` and `dst_cs2_bytes`
 * is not a multiple of 4), the kernel falls back to an unaligned implementation
 * that may have lower performance.
 *
 * @note Input and output buffers must not overlap. Requires `VLEN >= 128`.
 */
void skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
    size_t k, size_t n, const void *SKL_RESTRICT src, size_t src_cs1_bytes,
    void *SKL_RESTRICT dst, size_t dst_cs2_bytes);

#if defined(__cplusplus)
} // extern "C"
#endif
