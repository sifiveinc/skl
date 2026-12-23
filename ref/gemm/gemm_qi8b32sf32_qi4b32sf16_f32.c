// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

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
