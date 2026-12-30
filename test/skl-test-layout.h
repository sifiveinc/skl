// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

/**
 * @file skl-test-layout.h
 * @brief Layout query helpers for blockwise quantized matrix test harnesses.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__riscv_zve32x)
#include <riscv_vector.h>
#endif

/**
 * @brief Top-level block grid metadata for a matrix memory layout.
 *
 * Describes buffer size, alignment, top-level block granularity, grid shape,
 * and minimum dense byte strides for unpacked, packed, and blockwise quantized
 * matrix layouts.
 */
typedef struct {
  size_t bytes;     /**< Total dense buffer size in bytes (including padding) */
  size_t alignment; /**< Minimum required buffer alignment in bytes */
  size_t block_m;   /**< Logical rows covered by one top-level block */
  size_t block_n;   /**< Logical columns covered by one top-level block */
  size_t grid_m;    /**< Top-level grid rows, ceil(rows / block_m) */
  size_t grid_n;    /**< Top-level grid columns, ceil(cols / block_n) */
  size_t rs_bytes;  /**< Dense byte stride between top-level grid rows */
  size_t cs_bytes;  /**< Dense byte stride between top-level grid columns */
} skl_matrix_layout_t;

/**
 * @brief Query layout metadata for blockwise quantized INT8 activations
 * (`qi8b32sf32p1x32st`).
 *
 * @param m - Logical row count.
 * @param k - Logical column count (must be a multiple of 32).
 * @param out - Output layout metadata structure.
 *
 * Computes dense buffer size, minimum alignment (4 bytes), block dimensions
 * `(1, 32)`, block grid `(m, k / 32)`, and dense byte strides
 * (`rs_bytes = (k / 32) * 36`, `cs_bytes = 36`).
 *
 * @note Returns `false` if `out` is NULL, `k` is not a multiple of 32, or any
 * byte count overflows `size_t`.
 */
static inline bool skl_layout_qi8b32sf32p1x32st(size_t m, size_t k,
                                                skl_matrix_layout_t *out) {
  const size_t qblock_len = 32;
  const size_t record_bytes = qblock_len + sizeof(float);

  if (out == NULL || k % qblock_len != 0) {
    return false;
  }

  const size_t kb = k / qblock_len;
  if (kb > SIZE_MAX / record_bytes) {
    return false;
  }

  const size_t rs_bytes = kb * record_bytes;
  if (m > 0 && rs_bytes > SIZE_MAX / m) {
    return false;
  }

  out->bytes = m * rs_bytes;
  out->alignment = 4;
  out->block_m = 1;
  out->block_n = qblock_len;
  out->grid_m = m;
  out->grid_n = kb;
  out->rs_bytes = rs_bytes;
  out->cs_bytes = record_bytes;
  return true;
}

/**
 * @brief Query layout metadata for column-major Q4_0 weights
 * (`qu4b32sf16z8cp32x1cshnirh`).
 *
 * @param k - Logical row count (must be a multiple of 32).
 * @param n - Logical column count.
 * @param out - Output layout metadata structure.
 *
 * Computes dense buffer size, minimum alignment (2 bytes), block dimensions
 * `(32, 1)`, block grid `(k / 32, n)`, and dense byte strides (`rs_bytes = 18`,
 * `cs_bytes = (k / 32) * 18`).
 *
 * @note Returns `false` if `out` is NULL, `k` is not a multiple of 32, or any
 * byte count overflows `size_t`.
 */
static inline bool
skl_layout_qu4b32sf16z8cp32x1cshnirh(size_t k, size_t n,
                                     skl_matrix_layout_t *out) {
  const size_t qblock_len = 32;
  const size_t record_bytes = sizeof(uint16_t) + qblock_len / 2;

  if (out == NULL || k % qblock_len != 0) {
    return false;
  }

  const size_t kb = k / qblock_len;
  if (kb > SIZE_MAX / record_bytes) {
    return false;
  }

  const size_t cs_bytes = kb * record_bytes;
  if (n > 0 && cs_bytes > SIZE_MAX / n) {
    return false;
  }

  out->bytes = n * cs_bytes;
  out->alignment = 2;
  out->block_m = qblock_len;
  out->block_n = 1;
  out->grid_m = kb;
  out->grid_n = n;
  out->rs_bytes = record_bytes;
  out->cs_bytes = cs_bytes;
  return true;
}

/**
 * @brief Query layout metadata for repacked 4-bit weights
 * (`qi4b32sf16cp8x1cstp4xn0cnich`) for an explicit panel width `n0`.
 *
 * @param k - Logical row count (must be a multiple of 32).
 * @param n - Logical column count.
 * @param n0 - Panel width in columns (must be a positive even integer).
 * @param out - Output layout metadata structure.
 *
 * Computes dense buffer size, minimum alignment (4 bytes), block dimensions
 * `(32, n0)`, block grid `(k / 32, ceil(n / n0))`, and dense byte strides
 * (`rs_bytes = 18 * n0`, `cs_bytes = (k / 32) * 18 * n0`).
 *
 * @note Returns `false` if `out` is NULL, `k` is not a multiple of 32,
 * `n0` is invalid, or any byte count overflows `size_t`.
 */
static inline bool
skl_layout_qi4b32sf16cp8x1cstp4xn0cnich(size_t k, size_t n, size_t n0,
                                        skl_matrix_layout_t *out) {
  const size_t qblock_len = 32;
  const size_t bytes_per_col = qblock_len / 2 + sizeof(uint16_t);

  if (out == NULL || k % qblock_len != 0 || n0 == 0 || n0 % 2 != 0) {
    return false;
  }

  if (n0 > SIZE_MAX / bytes_per_col) {
    return false;
  }

  const size_t rs_bytes = bytes_per_col * n0;
  const size_t kb = k / qblock_len;
  if (kb > SIZE_MAX / rs_bytes) {
    return false;
  }

  const size_t cs_bytes = kb * rs_bytes;
  const size_t panels = n == 0 ? 0 : (n - 1) / n0 + 1;
  if (panels > 0 && cs_bytes > SIZE_MAX / panels) {
    return false;
  }

  out->bytes = panels * cs_bytes;
  out->alignment = 4;
  out->block_m = qblock_len;
  out->block_n = n0;
  out->grid_m = kb;
  out->grid_n = panels;
  out->rs_bytes = rs_bytes;
  out->cs_bytes = cs_bytes;
  return true;
}

#if defined(__riscv_zve32x)
/**
 * @brief Query layout metadata for repacked 4-bit weights
 * (`qi4b32sf16cp8x1cstp4xe8m1cnich`) using target RVV VLEN.
 *
 * @param k - Logical row count (must be a multiple of 32).
 * @param n - Logical column count.
 * @param out - Output layout metadata structure.
 *
 * Queries panel width `n0 = VLMAX(e8m1)` at runtime and delegates to
 * `skl_layout_qi4b32sf16cp8x1cstp4xn0cnich`.
 */
static inline bool
skl_layout_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(size_t k, size_t n,
                                                 skl_matrix_layout_t *out) {
  return skl_layout_qi4b32sf16cp8x1cstp4xn0cnich(k, n, __riscv_vsetvlmax_e8m1(),
                                                 out);
}
#endif
