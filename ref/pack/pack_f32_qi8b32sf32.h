// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include "ref/quant.h"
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

/**
 * @brief Generic reference implementation for FP32 quantization and packing.
 *
 * The output is laid out as an `[m1 x k1]` grid of `[m0 x k0]` blocks. Here,
 * `k0` is the logical K dimension of one output block. Each block contains
 * one FP32 scale per row and `m0 x k0` int8 values. Scales are either at the
 * block head or immediately after the quantized payload.
 *
 * @param m - Logical number of source rows.
 * @param k - Logical number of source columns.
 * @param m0 - Rows in each output block.
 * @param k0 - Columns in each output block.
 * @param m1 - Number of output block rows.
 * @param k1 - Number of output block columns.
 * @param src - Input FP32 matrix.
 * @param src_rs - Source row stride in float elements.
 * @param src_cs - Source column stride in float elements.
 * @param dst - Output quantized buffer.
 * @param dst_rs0_bytes - Destination row stride within a block in bytes.
 * @param dst_cs0_bytes - Destination column stride within a block in bytes.
 * @param dst_rs1_bytes - Destination stride between block rows in bytes.
 * @param dst_cs1_bytes - Destination stride between block columns in bytes.
 * @param scale_location - Location of the per-row FP32 scales.
 *
 * @note Input and output buffers must not overlap.
 */
void skl_pack_f32_qi8sf32_ref(size_t m, size_t k, size_t m0, size_t k0,
                              size_t m1, size_t k1,
                              const float *SKL_RESTRICT src, size_t src_rs,
                              size_t src_cs, void *SKL_RESTRICT dst,
                              size_t dst_rs0_bytes, size_t dst_cs0_bytes,
                              size_t dst_rs1_bytes, size_t dst_cs1_bytes,
                              skl_qscale_location_t scale_location);

#if defined(__cplusplus)
} // extern "C"
#endif
