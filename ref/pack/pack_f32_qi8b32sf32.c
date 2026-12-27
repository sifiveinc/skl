// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack_f32_qi8b32sf32.h"
#include "ref/quant.h"
#include "skl-common.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

SKL_FUNC void
skl_pack_f32_qi8sf32_ref(size_t m, size_t k, size_t m0, size_t k0, size_t m1,
                         size_t k1, const float *SKL_RESTRICT src,
                         size_t src_rs, size_t src_cs, void *SKL_RESTRICT dst,
                         size_t dst_rs0_bytes, size_t dst_cs0_bytes,
                         size_t dst_rs1_bytes, size_t dst_cs1_bytes,
                         skl_qscale_location_t scale_location) {
  if (m == 0 || k == 0 || m0 == 0 || k0 == 0 || m1 == 0 || k1 == 0 ||
      scale_location < SKL_QSCALE_HEAD || scale_location > SKL_QSCALE_TAIL) {
    return;
  }

  const size_t quant_bytes =
      (m0 - 1) * dst_rs0_bytes + (k0 - 1) * dst_cs0_bytes + sizeof(int8_t);
  const size_t quant_offset =
      scale_location == SKL_QSCALE_HEAD ? m0 * sizeof(float) : 0;
  const size_t scale_offset =
      scale_location == SKL_QSCALE_HEAD ? 0 : quant_bytes;
  uint8_t *const dst_ptr = (uint8_t *)dst;

  for (size_t i1 = 0; i1 < m1; ++i1) {
    const size_t row_begin = i1 * m0;
    if (row_begin >= m) {
      break;
    }
    const size_t row_count = m - row_begin < m0 ? m - row_begin : m0;

    for (size_t k1_index = 0; k1_index < k1; ++k1_index) {
      const size_t col_begin = k1_index * k0;
      if (col_begin >= k) {
        break;
      }
      const size_t col_count = k - col_begin < k0 ? k - col_begin : k0;
      uint8_t *const block =
          dst_ptr + i1 * dst_rs1_bytes + k1_index * dst_cs1_bytes;

      for (size_t i0 = 0; i0 < m0; ++i0) {
        float d = 0.0f;
        if (i0 < row_count) {
          float amax = 0.0f;
          for (size_t k0_index = 0; k0_index < col_count; ++k0_index) {
            const float value = src[(row_begin + i0) * src_rs +
                                    (col_begin + k0_index) * src_cs];
            const float abs_value = fabsf(value);
            if (abs_value > amax) {
              amax = abs_value;
            }
          }
          d = amax / 127.0f;
        }

        skl_memcpy(block + scale_offset + i0 * sizeof(d), &d, sizeof(d));
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (size_t k0_index = 0; k0_index < k0; ++k0_index) {
          int8_t quantized = 0;
          if (i0 < row_count && k0_index < col_count) {
            const float value = src[(row_begin + i0) * src_rs +
                                    (col_begin + k0_index) * src_cs];
            quantized = (int8_t)roundf(value * id);
          }
          skl_memcpy(block + quant_offset + i0 * dst_rs0_bytes +
                         k0_index * dst_cs0_bytes,
                     &quantized, sizeof(quantized));
        }
      }
    }
  }
}

SKL_FUNC void skl_pack_f32_qi8b32sf32p1x32st_ref(size_t m, size_t k,
                                                 const float *SKL_RESTRICT src,
                                                 size_t rs,
                                                 void *SKL_RESTRICT dst,
                                                 size_t dst_rs1_bytes) {
  if (m == 0 || k == 0) {
    return;
  }

  const size_t qblock_len = 32;
  const size_t record_bytes = qblock_len + sizeof(float);
  const size_t kb_count = k / qblock_len;
  int8_t *const dst_ptr = (int8_t *)dst;

  for (size_t row = 0; row < m; ++row) {
    for (size_t kb = 0; kb < kb_count; ++kb) {
      const float *const src_block = src + row * rs + kb * qblock_len;
      int8_t *const block = dst_ptr + row * dst_rs1_bytes + kb * record_bytes;
      float amax = 0.0f;
      for (size_t i = 0; i < qblock_len; ++i) {
        const float abs_val = fabsf(src_block[i]);
        if (abs_val > amax) {
          amax = abs_val;
        }
      }
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      skl_memcpy(block + qblock_len, &d, sizeof(d));
      for (size_t i = 0; i < qblock_len; ++i) {
        block[i] = (int8_t)roundf(src_block[i] * id);
      }
    }
  }
}
