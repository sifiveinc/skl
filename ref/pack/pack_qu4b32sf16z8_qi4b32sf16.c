// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "pack_qu4b32sf16z8_qi4b32sf16.h"
#include "ref/quant.h"
#include "skl-common.h"
#include <stddef.h>
#include <stdint.h>

SKL_FUNC void skl_pack_qu4sf16z8_qi4sf16_ref(
    size_t k, size_t n, size_t k0, size_t k1, size_t src_n0, size_t src_n1,
    const void *SKL_RESTRICT src, size_t src_rs0_bytes, size_t src_cs0_bytes,
    size_t src_rs1_bytes, size_t src_cs1_bytes, size_t dst_n0, size_t dst_n1,
    size_t kd0, size_t kd1, skl_qscale_location_t src_scale_location,
    skl_qi4_nibble_layout_t src_nibble_layout, void *SKL_RESTRICT dst,
    size_t dst_rs0_bytes, size_t dst_cs0_bytes, size_t dst_rs1_bytes,
    size_t dst_cs1_bytes, size_t dst_rs2_bytes, size_t dst_cs2_bytes,
    skl_qscale_location_t dst_scale_location,
    skl_qi4_nibble_layout_t dst_nibble_layout) {
  if (k == 0 || n == 0 || src_n0 == 0 || src_n1 == 0 || k0 == 0 ||
      dst_n0 == 0 || k1 == 0 || dst_n1 == 0 || kd0 == 0 || kd1 == 0 ||
      k0 != kd0 * kd1 || k0 % 32 != 0 || dst_n0 % 2 != 0 || kd0 > 16 ||
      16 % kd0 != 0 || kd1 != 32 / kd0 || k1 * k0 < k || src_n1 * src_n0 < n ||
      src_nibble_layout != SKL_QI4_NIBBLE_NIRH ||
      (src_scale_location != SKL_QSCALE_HEAD &&
       src_scale_location != SKL_QSCALE_TAIL) ||
      dst_nibble_layout != SKL_QI4_NIBBLE_NICH ||
      (dst_scale_location != SKL_QSCALE_HEAD &&
       dst_scale_location != SKL_QSCALE_TAIL)) {
    return;
  }

  const size_t scale_bytes = sizeof(uint16_t);
  const size_t src_quant_offset =
      src_scale_location == SKL_QSCALE_HEAD ? scale_bytes : 0;
  const size_t src_scale_offset =
      src_scale_location == SKL_QSCALE_HEAD ? 0 : 16;
  const size_t half_width = dst_n0 / 2;
  const size_t dst_quant_bytes = (kd1 - 1) * dst_rs1_bytes +
                                 (half_width - 1) * dst_cs1_bytes +
                                 (kd0 - 1) * dst_rs0_bytes + sizeof(uint8_t);
  const size_t dst_quant_offset =
      dst_scale_location == SKL_QSCALE_HEAD ? dst_n0 * scale_bytes : 0;
  const size_t dst_scale_offset =
      dst_scale_location == SKL_QSCALE_HEAD ? 0 : dst_quant_bytes;
  const uint8_t *const src_ptr = (const uint8_t *)src;
  uint8_t *const dst_ptr = (uint8_t *)dst;
  (void)dst_cs0_bytes;

  for (size_t block_k = 0; block_k < k1; ++block_k) {
    const size_t k_begin = block_k * k0;
    if (k_begin >= k) {
      break;
    }
    for (size_t panel = 0; panel < dst_n1; ++panel) {
      const size_t n_begin = panel * dst_n0;
      if (n_begin >= n) {
        break;
      }
      const size_t panel_width = n - n_begin < dst_n0 ? n - n_begin : dst_n0;
      uint8_t *const block =
          dst_ptr + block_k * dst_rs2_bytes + panel * dst_cs2_bytes;

      for (size_t kd1_index = 0; kd1_index < kd1; ++kd1_index) {
        for (size_t kd0_index = 0; kd0_index < kd0; ++kd0_index) {
          const size_t local_k = kd1_index * kd0 + kd0_index;
          if (k_begin + local_k >= k) {
            break;
          }
          const size_t global_k = k_begin + local_k;
          const size_t src_k_block = global_k / k0;
          const size_t src_local_k = global_k % k0;
          const size_t src_k_record = src_local_k / 32;
          const size_t src_lane = src_local_k % 32;
          const size_t src_byte = src_lane % 16;
          const unsigned src_shift = src_lane < 16 ? 0U : 4U;

          for (size_t local_n = 0; local_n < half_width; ++local_n) {
            const size_t low_col = n_begin + local_n;
            const size_t high_col = low_col + half_width;
            uint8_t low = 0;
            uint8_t high = 0;
            if (local_n < panel_width) {
              const uint8_t *const low_record =
                  src_ptr + (src_k_block * src_rs1_bytes) +
                  (low_col / src_n0) * src_cs1_bytes +
                  src_k_record * src_rs0_bytes +
                  (low_col % src_n0) * src_cs0_bytes;
              low = (uint8_t)(((low_record[src_quant_offset + src_byte] >>
                                src_shift) &
                               0x0fU) ^
                              0x8U);
            }
            if (high_col < n && high_col < n_begin + panel_width) {
              const uint8_t *const high_record =
                  src_ptr + (src_k_block * src_rs1_bytes) +
                  (high_col / src_n0) * src_cs1_bytes +
                  src_k_record * src_rs0_bytes +
                  (high_col % src_n0) * src_cs0_bytes;
              high = (uint8_t)(((high_record[src_quant_offset + src_byte] >>
                                 src_shift) &
                                0x0fU) ^
                               0x8U);
            }
            uint8_t *const packed =
                block + dst_quant_offset + kd1_index * dst_rs1_bytes +
                local_n * dst_cs1_bytes + kd0_index * dst_rs0_bytes;
            *packed = (uint8_t)(low | (high << 4U));
          }
        }
      }

      for (size_t local_n = 0; local_n < dst_n0; ++local_n) {
        uint16_t scale = 0;
        if (local_n < panel_width) {
          const size_t global_n = n_begin + local_n;
          const size_t src_k_block = k_begin / k0;
          const size_t src_k_record = (k_begin % k0) / 32;
          const uint8_t *const record = src_ptr +
                                        (src_k_block * src_rs1_bytes) +
                                        (global_n / src_n0) * src_cs1_bytes +
                                        src_k_record * src_rs0_bytes +
                                        (global_n % src_n0) * src_cs0_bytes;
          skl_memcpy(&scale, record + src_scale_offset, sizeof(scale));
        }
        skl_memcpy(block + dst_scale_offset + local_n * scale_bytes, &scale,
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
