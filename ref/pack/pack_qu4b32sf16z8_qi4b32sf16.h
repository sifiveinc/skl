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
 * @brief Reference implementation for repacking column-major Q4_0 weights
 * (`qu4b32sf16z8cp32x1cshnirh`) into `qi4b32sf16cp8x1cstp4xe8m1cnich`.
 *
 * @param k - Logical number of rows in the weight matrix (must be a multiple
 *            of 32).
 * @param n - Logical number of columns in the weight matrix.
 * @param n0 - Panel width in columns (must be positive and even).
 * @param src - Input Q4_0 weight matrix (`qu4b32sf16z8cp32x1cshnirh`).
 * @param src_cs1_bytes - Column stride between columns of `src` in bytes
 *                        (minimum `(k / 32) * 18`).
 * @param dst - Output repacked weight matrix
 * (`qi4b32sf16cp8x1cstp4xe8m1cnich`).
 * @param dst_cs2_bytes - Column stride between `n0`-column panels of `dst` in
 *                        bytes (minimum `(k / 32) * 18 * n0`).
 *
 * Defines the functional semantics of all
 * `skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_*`
 * kernels for arbitrary even panel width `n0`.
 *
 * @note Input and output buffers must not overlap.
 */
void skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_ref(
    size_t k, size_t n, size_t n0, const void *SKL_RESTRICT src,
    size_t src_cs1_bytes, void *SKL_RESTRICT dst, size_t dst_cs2_bytes);

/**
 * @brief Generic reference implementation for repacking column-major Q4_0
 * weights into the blockwise NICH destination layout.
 *
 * The destination is laid out as `[k1 x n1]` blocks. Here, `k0` is the
 * logical K dimension of one destination block and must equal `kb0 * kb1`.
 * Each block contains `[kb1 x n0]` groups of `[kb0 x 1]` values.
 * Destination strides follow the generic GEMM B layout: `rsb0_bytes` advances
 * within a `kb0` group, `csb1_bytes` advances between paired columns,
 * `rsb1_bytes` advances between `kb1` groups, `rsb2_bytes` advances between
 * K blocks, and `csb2_bytes` advances between N panels.
 *
 * @param k - Logical K dimension of the source and destination matrices.
 * @param n - Logical N dimension of the source and destination matrices.
 * @param k0 - Logical K dimension of one destination block; must equal
 *             `kb0 * kb1`.
 * @param n0 - Destination panel width in columns; must be positive and even.
 * @param k1 - Number of destination blocks along K.
 * @param n1 - Number of destination panels along N.
 * @param kb0 - Number of contiguous K values in each internal group.
 * @param kb1 - Number of internal K groups in one destination block.
 */
void skl_pack_qu4sf16z8_qi4sf16_ref(
    size_t k, size_t n, size_t k0, size_t n0, size_t k1, size_t n1, size_t kb0,
    size_t kb1, const void *SKL_RESTRICT src, size_t src_cs1_bytes,
    void *SKL_RESTRICT dst, size_t rsb0_bytes, size_t csb0_bytes,
    size_t rsb1_bytes, size_t csb1_bytes, size_t rsb2_bytes, size_t csb2_bytes,
    skl_qscale_location_t b_scale_location,
    skl_qi4_nibble_layout_t b_nibble_layout);

#if defined(__cplusplus)
} // extern "C"
#endif
