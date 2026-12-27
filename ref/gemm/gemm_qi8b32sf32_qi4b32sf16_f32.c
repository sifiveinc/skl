// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "gemm_qi8b32sf32_qi4b32sf16_f32.h"
#include "ref/quant.h"
#include "skl-common.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

SKL_FUNC void
skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_ref(
    size_t m, size_t n, size_t k, size_t n0, const void *SKL_RESTRICT a,
    size_t rsa1_bytes, const void *SKL_RESTRICT b, size_t csb2_bytes,
    float *SKL_RESTRICT c, size_t rsc, bool accum) {
  if (m == 0 || n == 0) {
    return;
  }

  if (k == 0) {
    if (!accum) {
      for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
          c[row * rsc + col] = 0.0f;
        }
      }
    }
    return;
  }

  const size_t qblock_len = 32;
  const size_t a_record_bytes = qblock_len + sizeof(float);
  const size_t b_quants_per_col = qblock_len / 2;
  const size_t b_bytes_per_col = b_quants_per_col + sizeof(_Float16);
  const size_t kb_count = k / qblock_len;
  const int8_t *const a_ptr = (const int8_t *)a;
  const uint8_t *const b_ptr = (const uint8_t *)b;
  const size_t half_width = n0 / 2;
  const size_t tile_bytes = 2 * n0;

  for (size_t row = 0; row < m; ++row) {
    for (size_t col = 0; col < n; ++col) {
      const size_t panel = col / n0;
      const size_t local_n = col % n0;
      const size_t paired_col = local_n % half_width;
      const unsigned shift = local_n < half_width ? 0U : 4U;
      const uint8_t *const b_panel = b_ptr + panel * csb2_bytes;
      float value = 0.0f;

      for (size_t kb = 0; kb < kb_count; ++kb) {
        const int8_t *const a_block =
            a_ptr + row * rsa1_bytes + kb * a_record_bytes;
        const uint8_t *const record = b_panel + kb * b_bytes_per_col * n0;
        int32_t dot = 0;
        for (size_t kk = 0; kk < qblock_len; ++kk) {
          const uint8_t packed_weights =
              record[(kk / 4) * tile_bytes + 4 * paired_col + kk % 4];
          const int32_t weight_nibble =
              (int32_t)(((unsigned)packed_weights >> shift) & 0x0fU);
          const int32_t quantized_weight =
              weight_nibble < 8 ? weight_nibble : weight_nibble - 16;
          dot += (int32_t)a_block[kk] * quantized_weight;
        }
        float act_scale;
        _Float16 weight_scale;
        skl_memcpy(&act_scale, a_block + qblock_len, sizeof(act_scale));
        skl_memcpy(&weight_scale,
                   record + b_quants_per_col * n0 + local_n * sizeof(_Float16),
                   sizeof(weight_scale));
        const float scaled = (float)dot * act_scale;
        value = fmaf(scaled, (float)weight_scale, value);
      }

      c[row * rsc + col] = accum ? (c[row * rsc + col] + value) : value;
    }
  }
}

SKL_FUNC void skl_gemm_qi8b32sf32_qi4b32sf16_f32_ref(
    size_t m, size_t n, size_t k, size_t m0, size_t n0, size_t k0, size_t m1,
    size_t n1, size_t k1, size_t kb0, size_t kb1, const void *SKL_RESTRICT a,
    size_t rsa0_bytes, size_t csa0_bytes, size_t rsa1_bytes, size_t csa1_bytes,
    skl_qscale_location_t a_scale_location, const void *SKL_RESTRICT b,
    size_t rsb0_bytes, size_t csb0_bytes, size_t rsb1_bytes, size_t csb1_bytes,
    size_t rsb2_bytes, size_t csb2_bytes,
    skl_qscale_location_t b_scale_location,
    skl_qi4_nibble_layout_t b_nibble_layout, float *SKL_RESTRICT c, size_t rsc0,
    size_t csc0, size_t rsc1, size_t csc1, bool accum) {
  if (m == 0 || n == 0) {
    return;
  }

  if (k == 0) {
    if (!accum) {
      for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
          c[row * rsc1 + col] = 0.0f;
        }
      }
    }
    return;
  }

  // NICH stores two columns per byte: the first half of the panel uses the
  // low nibble and the second half uses the high nibble.
  const size_t half_width = n0 / 2;
  const uint8_t *const a_ptr = (const uint8_t *)a;
  const uint8_t *const b_ptr = (const uint8_t *)b;
  (void)csb0_bytes;

  // The generic reference currently decodes the packed NICH representation.
  // The zero-sized checks also keep the derived payload offsets well-defined.
  // The packed-addressing below implements the NICH layout only.
  if (m0 == 0 || k0 == 0 || kb0 == 0 || kb1 == 0 || k0 != kb0 * kb1 ||
      half_width == 0 || b_nibble_layout != SKL_QI4_NIBBLE_NICH ||
      (a_scale_location != SKL_QSCALE_HEAD &&
       a_scale_location != SKL_QSCALE_TAIL) ||
      (b_scale_location != SKL_QSCALE_HEAD &&
       b_scale_location != SKL_QSCALE_TAIL)) {
    return;
  }

  // Scale arrays are either at the block head or immediately after the
  // quantized payload. The last-address formulas account for inner strides,
  // including any padding between values.
  const size_t a_quant_bytes =
      (m0 - 1) * rsa0_bytes + (k0 - 1) * csa0_bytes + sizeof(int8_t);
  const size_t b_quant_bytes = (kb1 - 1) * rsb1_bytes +
                               (half_width - 1) * csb1_bytes +
                               (kb0 - 1) * rsb0_bytes + sizeof(uint8_t);
  const size_t a_quant_offset =
      a_scale_location == SKL_QSCALE_HEAD ? m0 * sizeof(float) : 0;
  const size_t a_scale_offset =
      a_scale_location == SKL_QSCALE_HEAD ? 0 : a_quant_bytes;
  const size_t b_quant_offset =
      b_scale_location == SKL_QSCALE_HEAD ? n0 * sizeof(_Float16) : 0;
  const size_t b_scale_offset =
      b_scale_location == SKL_QSCALE_HEAD ? 0 : b_quant_bytes;

  // Walk outer block coordinates first, then logical values within each
  // [m0 x n0] output block.
  for (size_t i1 = 0; i1 < m1; ++i1) {
    const size_t row_begin = i1 * m0;
    if (row_begin >= m) {
      break;
    }
    const size_t row_count = (m - row_begin < m0) ? m - row_begin : m0;

    for (size_t j1 = 0; j1 < n1; ++j1) {
      const size_t col_begin = j1 * n0;
      if (col_begin >= n) {
        break;
      }
      const size_t col_count = (n - col_begin < n0) ? n - col_begin : n0;
      float *const c_block = c + i1 * rsc1 + j1 * csc1;
      const uint8_t *const b_block = b_ptr + j1 * csb2_bytes;

      for (size_t i0 = 0; i0 < row_count; ++i0) {
        for (size_t j0 = 0; j0 < col_count; ++j0) {
          float value = 0.0f;

          for (size_t kk1 = 0; kk1 < k1; ++kk1) {
            const uint8_t *const a_block =
                a_ptr + i1 * rsa1_bytes + kk1 * csa1_bytes;
            const uint8_t *const b_k_block = b_block + kk1 * rsb2_bytes;
            float a_scale;
            skl_memcpy(&a_scale,
                       a_block + a_scale_offset + i0 * sizeof(a_scale),
                       sizeof(a_scale));

            int32_t dot = 0;
            // A B block is arranged as kb1 groups, each containing kb0
            // bytes for every paired column in the n0-wide panel:
            //
            //   kb1 group
            //   +-- paired column 0: [kb0 bytes]
            //   +-- paired column 1: [kb0 bytes]
            //   +-- ...
            //   +-- paired column half_width - 1: [kb0 bytes]
            //
            // rsb1_bytes advances to the next kb1 group, csb1_bytes advances
            // to the next paired column, and rsb0_bytes advances within the
            // kb0 bytes. Together, kb1_index and kb0_index reconstruct the
            // logical K coordinate kk0.
            for (size_t kb1_index = 0; kb1_index < kb1; ++kb1_index) {
              for (size_t kb0_index = 0; kb0_index < kb0; ++kb0_index) {
                // Each byte contains two columns. The low/high nibble selects
                // the first/second half of the n0-wide panel, respectively.
                const size_t local_col = j0 % half_width;
                const uint8_t *const packed =
                    b_k_block + b_quant_offset + kb1_index * rsb1_bytes +
                    local_col * csb1_bytes + kb0_index * rsb0_bytes;
                const unsigned shift = j0 < half_width ? 0U : 4U;
                const int32_t nibble = ((int32_t)(*packed) >> shift) & 0x0f;
                const int32_t quantized = nibble < 8 ? nibble : nibble - 16;
                const size_t kk0 = kb1_index * kb0 + kb0_index;
                const int8_t a_value =
                    *(const int8_t *)(a_block + a_quant_offset +
                                      i0 * rsa0_bytes + kk0 * csa0_bytes);
                dot += (int32_t)a_value * quantized;
              }
            }

            _Float16 b_scale;
            skl_memcpy(&b_scale,
                       b_k_block + b_scale_offset + j0 * sizeof(b_scale),
                       sizeof(b_scale));

            // dot is the integer product sum for one [m0 x k0] by [k0 x 1]
            // block. Dequantization applies the A row scale and B column
            // scale to that sum before adding it to the FP32 result:
            //
            //   value += dot * a_scale * b_scale
            //
            // The FP16 B scale is widened to FP32 for the calculation. fmaf
            // performs the final multiply-add as one operation, while value
            // accumulates contributions from all k1 blocks.
            value = fmaf((float)dot * a_scale, (float)b_scale, value);
          }

          float *const c_value = c_block + i0 * rsc0 + j0 * csc0;
          *c_value = accum ? *c_value + value : value;
        }
      }
    }
  }
}
