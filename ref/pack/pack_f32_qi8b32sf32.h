// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include "skl-common.h"
#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief Reference implementation for quantizing and packing row-major FP32
 * activations into `qi8b32sf32p1x32st`.
 *
 * @param m - Logical number of rows in the activation matrix.
 * @param k - Logical number of columns in the activation matrix (must be a
 *            multiple of 32).
 * @param src - Input row-major FP32 activation matrix.
 * @param rs - Row stride of `src` in `float` elements (minimum `k`).
 * @param dst - Output quantized activation buffer (`qi8b32sf32p1x32st`).
 * @param dst_rs1_bytes - Row stride of `dst` in bytes (minimum `(k / 32) *
 * 36`).
 *
 * Defines the functional semantics of all `skl_pack_f32_qi8b32sf32p1x32st_*`
 * kernels.
 *
 * @note Input and output buffers must not overlap.
 */
void skl_pack_f32_qi8b32sf32p1x32st_ref(size_t m, size_t k,
                                        const float *SKL_RESTRICT src,
                                        size_t rs, void *SKL_RESTRICT dst,
                                        size_t dst_rs1_bytes);

#if defined(__cplusplus)
} // extern "C"
#endif
