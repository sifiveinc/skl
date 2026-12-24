// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "skl-common.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
