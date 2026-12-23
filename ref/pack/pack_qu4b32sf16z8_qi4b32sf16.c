// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "skl-common.h"
#include <stddef.h>
#include <stdint.h>

SKL_FUNC void
skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_ref(
    size_t k, size_t n, size_t n0, const void *SKL_RESTRICT src,
    size_t src_cs1_bytes, void *SKL_RESTRICT dst, size_t dst_cs2_bytes) {
  if (k == 0 || n == 0) {
    return;
  }

  const size_t qblock_len = 32;
  const size_t scale_bytes = sizeof(uint16_t);
  const size_t src_record_bytes = scale_bytes + qblock_len / 2;

  const size_t kb_count = k / qblock_len;
  const size_t panel_count = (n - 1) / n0 + 1;
  const size_t half_width = n0 / 2;
  const size_t tile_bytes = 4 * half_width;
  const size_t quants_bytes = (qblock_len / 4) * tile_bytes;
  const size_t record_bytes = quants_bytes + n0 * scale_bytes;

  const uint8_t *const src_ptr = (const uint8_t *)src;
  uint8_t *const dst_ptr = (uint8_t *)dst;

  for (size_t panel = 0; panel < panel_count; ++panel) {
    const size_t panel_begin = panel * n0;
    const size_t panel_rem = n - panel_begin;
    const size_t panel_width = panel_rem < n0 ? panel_rem : n0;
    uint8_t *const panel_dst = dst_ptr + panel * dst_cs2_bytes;

    for (size_t kb = 0; kb < kb_count; ++kb) {
      uint8_t *const record = panel_dst + kb * record_bytes;
      for (size_t group = 0; group < qblock_len / 4; ++group) {
        const size_t q_base = (group % 4) * 4;
        const unsigned shift = group < 4 ? 0U : 4U;
        for (size_t local_n = 0; local_n < half_width; ++local_n) {
          const uint8_t *const low_rec =
              local_n < panel_width
                  ? src_ptr + (panel_begin + local_n) * src_cs1_bytes +
                        kb * src_record_bytes
                  : NULL;
          const uint8_t *const high_rec =
              local_n + half_width < panel_width
                  ? src_ptr +
                        (panel_begin + local_n + half_width) * src_cs1_bytes +
                        kb * src_record_bytes
                  : NULL;
          uint8_t *const out = record + group * tile_bytes + local_n * 4;
          for (size_t lane = 0; lane < 4; ++lane) {
            const uint8_t low =
                low_rec != NULL
                    ? (uint8_t)((((unsigned)
                                      low_rec[scale_bytes + q_base + lane] >>
                                  shift) &
                                 0x0fU) ^
                                0x8U)
                    : 0U;
            const uint8_t high =
                high_rec != NULL
                    ? (uint8_t)((((unsigned)
                                      high_rec[scale_bytes + q_base + lane] >>
                                  shift) &
                                 0x0fU) ^
                                0x8U)
                    : 0U;
            out[lane] = (uint8_t)(low | (uint8_t)(high << 4U));
          }
        }
      }
      for (size_t local_n = 0; local_n < n0; ++local_n) {
        uint16_t scale = 0;
        if (local_n < panel_width) {
          const uint8_t *const rec = src_ptr +
                                     (panel_begin + local_n) * src_cs1_bytes +
                                     kb * src_record_bytes;
          skl_memcpy(&scale, rec, sizeof(scale));
        }
        skl_memcpy(record + quants_bytes + local_n * sizeof(uint16_t), &scale,
                   sizeof(scale));
      }
    }
  }
}
