// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack_qu4b32sf16z8_qi4b32sf16.h"
#include "ref/quant.h"
#include "skl-common.h"
#include <stddef.h>
#include <stdint.h>

SKL_FUNC void skl_pack_qu4b32sf16z8_qi4b32sf16_ref(
    size_t k, size_t n, size_t k0, size_t n0, size_t k1, size_t n1, size_t kb0,
    size_t kb1, const void *SKL_RESTRICT src, size_t src_cs1_bytes,
    void *SKL_RESTRICT dst, size_t rsb0_bytes, size_t csb0_bytes,
    size_t rsb1_bytes, size_t csb1_bytes, size_t rsb2_bytes, size_t csb2_bytes,
    skl_qscale_location_t b_scale_location,
    skl_qi4_nibble_layout_t b_nibble_layout) {
  if (k == 0 || n == 0 || k0 == 0 || n0 == 0 || k1 == 0 || n1 == 0 ||
      kb0 == 0 || kb1 == 0 || k0 != kb0 * kb1 || k0 % 32 != 0 || n0 % 2 != 0 ||
      kb0 > 16 || 16 % kb0 != 0 || kb1 != 32 / kb0 ||
      b_nibble_layout != SKL_QI4_NIBBLE_NICH ||
      (b_scale_location != SKL_QSCALE_HEAD &&
       b_scale_location != SKL_QSCALE_TAIL)) {
    return;
  }

  const size_t scale_bytes = sizeof(uint16_t);
  const size_t src_record_bytes = scale_bytes + 32 / 2;
  const size_t half_width = n0 / 2;
  const size_t b_quant_bytes = (kb1 - 1) * rsb1_bytes +
                               (half_width - 1) * csb1_bytes +
                               (kb0 - 1) * rsb0_bytes + sizeof(uint8_t);
  const size_t b_quant_offset =
      b_scale_location == SKL_QSCALE_HEAD ? n0 * scale_bytes : 0;
  const size_t b_scale_offset =
      b_scale_location == SKL_QSCALE_HEAD ? 0 : b_quant_bytes;
  const uint8_t *const src_ptr = (const uint8_t *)src;
  uint8_t *const dst_ptr = (uint8_t *)dst;
  (void)csb0_bytes;

  for (size_t block_k = 0; block_k < k1; ++block_k) {
    const size_t k_begin = block_k * k0;
    if (k_begin >= k) {
      break;
    }
    for (size_t panel = 0; panel < n1; ++panel) {
      const size_t n_begin = panel * n0;
      if (n_begin >= n) {
        break;
      }
      const size_t panel_width = n - n_begin < n0 ? n - n_begin : n0;
      uint8_t *const block =
          dst_ptr + block_k * rsb2_bytes + panel * csb2_bytes;

      for (size_t kb1_index = 0; kb1_index < kb1; ++kb1_index) {
        for (size_t kb0_index = 0; kb0_index < kb0; ++kb0_index) {
          const size_t local_k = kb1_index * kb0 + kb0_index;
          if (k_begin + local_k >= k) {
            break;
          }
          const size_t src_record_index = (k_begin + local_k) / 32;
          const size_t groups_per_half = 16 / kb0;
          for (size_t local_n = 0; local_n < half_width; ++local_n) {
            const size_t low_col = n_begin + local_n;
            const size_t high_col = low_col + half_width;
            uint8_t low = 0;
            uint8_t high = 0;
            if (local_n < panel_width) {
              const uint8_t *const low_record =
                  src_ptr + low_col * src_cs1_bytes +
                  src_record_index * src_record_bytes;
              const size_t src_byte =
                  (kb1_index % groups_per_half) * kb0 + kb0_index;
              const unsigned src_shift = kb1_index < groups_per_half ? 0U : 4U;
              low =
                  (uint8_t)(((low_record[scale_bytes + src_byte] >> src_shift) &
                             0x0fU) ^
                            0x8U);
            }
            if (high_col < n && high_col < n_begin + panel_width) {
              const uint8_t *const high_record =
                  src_ptr + high_col * src_cs1_bytes +
                  src_record_index * src_record_bytes;
              const size_t src_byte =
                  (kb1_index % groups_per_half) * kb0 + kb0_index;
              const unsigned src_shift = kb1_index < groups_per_half ? 0U : 4U;
              high = (uint8_t)(((high_record[scale_bytes + src_byte] >>
                                 src_shift) &
                                0x0fU) ^
                               0x8U);
            }
            uint8_t *const packed =
                block + b_quant_offset + kb1_index * rsb1_bytes +
                local_n * csb1_bytes + kb0_index * rsb0_bytes;
            *packed = (uint8_t)(low | (high << 4U));
          }
        }
      }

      for (size_t local_n = 0; local_n < n0; ++local_n) {
        uint16_t scale = 0;
        if (local_n < panel_width) {
          const uint8_t *const record = src_ptr +
                                        (n_begin + local_n) * src_cs1_bytes +
                                        (k_begin / 32) * src_record_bytes;
          skl_memcpy(&scale, record, sizeof(scale));
        }
        skl_memcpy(block + b_scale_offset + local_n * scale_bytes, &scale,
                   sizeof(scale));
      }
    }
  }
}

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
