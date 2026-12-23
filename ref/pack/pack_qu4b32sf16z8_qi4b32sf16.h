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

#if defined(__cplusplus)
} // extern "C"
#endif
