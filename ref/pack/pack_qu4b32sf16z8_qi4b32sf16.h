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
 * The source is a blocked grid of Q4 records. Source blocks have dimensions
 * `src_k0 x src_n0`, and source strides use the usual two-level blocked layout:
 * `src_rs0_bytes` and `src_cs0_bytes` are within-block strides, while
 * `src_rs1_bytes` and `src_cs1_bytes` are between-block strides.
 *
 * The destination is laid out as `[k1 x dst_n1]` blocks. Here, `k0` is the
 * logical K dimension of one destination block and must equal `kd0 * kd1`.
 * Each block contains `[kd1 x dst_n0]` groups of `[kd0 x 1]` values.
 * Destination strides use the generic GEMM B layout: `dst_rs0_bytes` advances
 * within a `kd0` group, `dst_cs1_bytes` advances between paired columns,
 * `dst_rs1_bytes` advances between `kd1` groups, `dst_rs2_bytes` advances
 * between K blocks, and `dst_cs2_bytes` advances between N panels.
 *
 * @param k - Logical K dimension of the source and destination matrices.
 * @param n - Logical N dimension of the source and destination matrices.
 * @param k0 - Logical K dimension of one source and destination block; must
 *             equal `kd0 * kd1`.
 * @param k1 - Number of source and destination blocks along K.
 * @param src_n0 - Logical N dimension of one source block.
 * @param src_n1 - Number of source blocks along N.
 * @param dst_n0 - Destination panel width in columns; must be positive and
 *                 even.
 * @param dst_n1 - Number of destination panels along N.
 * @param kd0 - Number of contiguous K values in each internal destination
 *              group.
 * @param kd1 - Number of internal destination K groups in one block.
 * @param src - Input blocked Q4 matrix.
 * @param src_rs0_bytes - Source stride between Q4 records within a source
 *                        block along K.
 * @param src_cs0_bytes - Source stride between columns within a source block.
 * @param src_rs1_bytes - Source stride between source blocks along K.
 * @param src_cs1_bytes - Source stride between source blocks along N.
 * @param src_scale_location - Location of source FP16 scales.
 * @param src_nibble_layout - Source nibble layout; only NIRH is supported.
 * @param dst - Output blocked Q4 matrix.
 * @param dst_rs0_bytes - Destination stride within a `kd0` group.
 * @param dst_cs0_bytes - Destination stride within a destination block along
 *                        its unused scalar-column dimension.
 * @param dst_rs1_bytes - Destination stride between `kd1` groups.
 * @param dst_cs1_bytes - Destination stride between paired columns.
 * @param dst_rs2_bytes - Destination stride between K blocks.
 * @param dst_cs2_bytes - Destination stride between N panels.
 * @param dst_scale_location - Location of destination FP16 scales.
 * @param dst_nibble_layout - Destination nibble layout; only NICH is supported.
 */
void skl_pack_qu4sf16z8_qi4sf16_ref(
    size_t k, size_t n, size_t k0, size_t k1, size_t src_n0, size_t src_n1,
    const void *SKL_RESTRICT src, size_t src_rs0_bytes, size_t src_cs0_bytes,
    size_t src_rs1_bytes, size_t src_cs1_bytes, size_t dst_n0, size_t dst_n1,
    size_t kd0, size_t kd1, skl_qscale_location_t src_scale_location,
    skl_qi4_nibble_layout_t src_nibble_layout, void *SKL_RESTRICT dst,
    size_t dst_rs0_bytes, size_t dst_cs0_bytes, size_t dst_rs1_bytes,
    size_t dst_cs1_bytes, size_t dst_rs2_bytes, size_t dst_cs2_bytes,
    skl_qscale_location_t dst_scale_location,
    skl_qi4_nibble_layout_t dst_nibble_layout);

#if defined(__cplusplus)
} // extern "C"
#endif
