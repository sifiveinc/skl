// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(__riscv_zve32f)
#error This file requires the Zve32f extension
#endif

#include "skl-common.h"
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief RVV-based FP32 activation quantization and packing kernel
 * (`f32` to `qi8b32sf32p1x32st`).
 *
 * @param m - Logical number of rows in the activation matrix.
 * @param k - Logical number of columns in the activation matrix (must be a
 *            multiple of 32).
 * @param src - Input row-major FP32 activation matrix.
 * @param rs - Row stride of `src` in `float` elements (minimum `k`).
 * @param dst - Output quantized activation buffer (`qi8b32sf32p1x32st`). Works
 *              best when at least 4-byte aligned.
 * @param dst_rs1_bytes - Row stride of `dst` in bytes (minimum `(k / 32) * 36`;
 *                        works best when a multiple of 4 for `m > 1`).
 *
 * Quantizes each 32-element row block along `K` into a 36-byte record
 * `[32 int8 quants][FP32 scale]` using `d = max_abs / 127.0f` and
 * round-to-nearest ties-away-from-zero (`round_ties_away(x / d)`). All-zero
 * blocks produce zero quants and `d = 0.0f`.
 *
 * Functionally equivalent to calling:
 * ```
 * skl_pack_f32_qi8b32sf32p1x32st_ref(m, k, src, rs, dst, dst_rs1_bytes);
 * ```
 *
 * @note If `dst` is not 4-byte aligned or (`m > 1` and `dst_rs1_bytes` is not
 * a multiple of 4), the kernel falls back to an unaligned implementation that
 * may have lower performance.
 *
 * @note Input and output buffers must not overlap. Requires `VLEN >= 128`.
 */
void skl_pack_f32_qi8b32sf32p1x32st_zve32f(size_t m, size_t k,
                                           const float *SKL_RESTRICT src,
                                           size_t rs, void *SKL_RESTRICT dst,
                                           size_t dst_rs1_bytes);

#if defined(__cplusplus)
} // extern "C"
#endif
