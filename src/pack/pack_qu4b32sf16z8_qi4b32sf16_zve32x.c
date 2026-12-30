// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_zve32x)
#error This file requires the Zve32x extension
#endif

#include <riscv_vector.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "skl-common.h"

// src is 2-byte aligned (with even src_cs1_bytes when n > 1) and dst is
// 4-byte aligned (with 4-byte-multiple dst_cs2_bytes when n > n0)
SKL_FUNC_PRIVATE void
skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_aligned_zve32x(
    size_t k, size_t n, size_t n0, const void *SKL_RESTRICT src,
    size_t src_cs1_bytes, void *SKL_RESTRICT dst, size_t dst_cs2_bytes) {
  const size_t qblock_len = 32;
  const size_t scale_bytes = sizeof(uint16_t);
  const size_t src_record_bytes = scale_bytes + qblock_len / 2;

  const size_t kb_count = k / qblock_len;
  const size_t half_width = n0 / 2;
  const size_t tile_bytes = 4 * half_width;
  const size_t quants_bytes = (qblock_len / 4) * tile_bytes;
  const size_t record_bytes = quants_bytes + n0 * scale_bytes;
  const size_t panel_count = (n - 1) / n0 + 1;

  const size_t vl8_bytes = __riscv_vsetvl_e8m1(qblock_len / 2);
  const size_t vl32_words = __riscv_vsetvl_e32m1(qblock_len / 8);

  const uint8_t *const src_ptr = (const uint8_t *)src;
  uint8_t *const dst_ptr = (uint8_t *)dst;
  const ptrdiff_t utile_stride = (ptrdiff_t)tile_bytes;

  for (size_t panel = 0; panel < panel_count; ++panel) {
    const size_t panel_begin = panel * n0;
    const size_t panel_rem = n - panel_begin;
    const size_t panel_width = panel_rem < n0 ? panel_rem : n0;
    uint8_t *const panel_dst = dst_ptr + panel * dst_cs2_bytes;

    for (size_t kb = 0; kb < kb_count; ++kb) {
      uint8_t *const record = panel_dst + kb * record_bytes;
      for (size_t local_n = 0; local_n < half_width; ++local_n) {
        const bool has_low = local_n < panel_width;
        const bool has_high = local_n + half_width < panel_width;
        const uint8_t *const low_rec =
            has_low ? src_ptr + (panel_begin + local_n) * src_cs1_bytes +
                          kb * src_record_bytes
                    : NULL;
        const uint8_t *const high_rec =
            has_high
                ? src_ptr +
                      (panel_begin + local_n + half_width) * src_cs1_bytes +
                      kb * src_record_bytes
                : NULL;

        const vuint8m1_t x =
            has_low ? __riscv_vxor_vx_u8m1(
                          __riscv_vle8_v_u8m1(low_rec + scale_bytes, vl8_bytes),
                          (uint8_t)0x88U, vl8_bytes)
                    : __riscv_vmv_v_x_u8m1(0, vl8_bytes);
        const vuint8m1_t y =
            has_high
                ? __riscv_vxor_vx_u8m1(
                      __riscv_vle8_v_u8m1(high_rec + scale_bytes, vl8_bytes),
                      (uint8_t)0x88U, vl8_bytes)
                : __riscv_vmv_v_x_u8m1(0, vl8_bytes);

        // P0 pairs columns at K=0..15; P1 pairs them at K=16..31.
        const vuint8m1_t p0 = __riscv_vor_vv_u8m1(
            __riscv_vand_vx_u8m1(x, (uint8_t)0x0fU, vl8_bytes),
            __riscv_vsll_vx_u8m1(y, 4, vl8_bytes), vl8_bytes);
        const vuint8m1_t p1 = __riscv_vor_vv_u8m1(
            __riscv_vsrl_vx_u8m1(x, 4, vl8_bytes),
            __riscv_vand_vx_u8m1(y, (uint8_t)0xf0U, vl8_bytes), vl8_bytes);

        uint32_t *const low_dst = (uint32_t *)(record + local_n * 4);
        uint32_t *const high_dst =
            (uint32_t *)(record + 4 * tile_bytes + local_n * 4);
        __riscv_vsse32_v_u32m1(low_dst, utile_stride,
                               __riscv_vreinterpret_v_u8m1_u32m1(p0),
                               vl32_words);
        __riscv_vsse32_v_u32m1(high_dst, utile_stride,
                               __riscv_vreinterpret_v_u8m1_u32m1(p1),
                               vl32_words);

        uint16_t scale_low = 0;
        uint16_t scale_high = 0;
        if (has_low) {
          __builtin_memcpy(&scale_low,
                           __builtin_assume_aligned(low_rec, sizeof(uint16_t)),
                           sizeof(scale_low));
        }
        if (has_high) {
          __builtin_memcpy(&scale_high,
                           __builtin_assume_aligned(high_rec, sizeof(uint16_t)),
                           sizeof(scale_high));
        }
        __builtin_memcpy(__builtin_assume_aligned(
                             record + quants_bytes + local_n * sizeof(uint16_t),
                             sizeof(uint16_t)),
                         &scale_low, sizeof(scale_low));
        __builtin_memcpy(__builtin_assume_aligned(record + quants_bytes +
                                                      (local_n + half_width) *
                                                          sizeof(uint16_t),
                                                  sizeof(uint16_t)),
                         &scale_high, sizeof(scale_high));
      }
    }
  }
}

// src and dst may have arbitrary byte alignment and strides
SKL_FUNC_PRIVATE void
skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_unaligned_zve32x(
    size_t k, size_t n, size_t n0, const void *SKL_RESTRICT src,
    size_t src_cs1_bytes, void *SKL_RESTRICT dst, size_t dst_cs2_bytes) {
  const size_t qblock_len = 32;
  const size_t scale_bytes = sizeof(uint16_t);
  const size_t src_record_bytes = scale_bytes + qblock_len / 2;

  const size_t kb_count = k / qblock_len;
  const size_t half_width = n0 / 2;
  const size_t tile_bytes = 4 * half_width;
  const size_t quants_bytes = (qblock_len / 4) * tile_bytes;
  const size_t record_bytes = quants_bytes + n0 * scale_bytes;
  const size_t panel_count = (n - 1) / n0 + 1;

  const size_t vl8_bytes = __riscv_vsetvl_e8m1(qblock_len / 2);

  const uint8_t *const src_ptr = (const uint8_t *)src;
  uint8_t *const dst_ptr = (uint8_t *)dst;

  for (size_t panel = 0; panel < panel_count; ++panel) {
    const size_t panel_begin = panel * n0;
    const size_t panel_rem = n - panel_begin;
    const size_t panel_width = panel_rem < n0 ? panel_rem : n0;
    uint8_t *const panel_dst = dst_ptr + panel * dst_cs2_bytes;

    for (size_t kb = 0; kb < kb_count; ++kb) {
      uint8_t *const record = panel_dst + kb * record_bytes;
      for (size_t local_n = 0; local_n < half_width; ++local_n) {
        const bool has_low = local_n < panel_width;
        const bool has_high = local_n + half_width < panel_width;
        const uint8_t *const low_rec =
            has_low ? src_ptr + (panel_begin + local_n) * src_cs1_bytes +
                          kb * src_record_bytes
                    : NULL;
        const uint8_t *const high_rec =
            has_high
                ? src_ptr +
                      (panel_begin + local_n + half_width) * src_cs1_bytes +
                      kb * src_record_bytes
                : NULL;

        const vuint8m1_t x =
            has_low ? __riscv_vxor_vx_u8m1(
                          __riscv_vle8_v_u8m1(low_rec + scale_bytes, vl8_bytes),
                          (uint8_t)0x88U, vl8_bytes)
                    : __riscv_vmv_v_x_u8m1(0, vl8_bytes);
        const vuint8m1_t y =
            has_high
                ? __riscv_vxor_vx_u8m1(
                      __riscv_vle8_v_u8m1(high_rec + scale_bytes, vl8_bytes),
                      (uint8_t)0x88U, vl8_bytes)
                : __riscv_vmv_v_x_u8m1(0, vl8_bytes);

        const vuint8m1_t p0 = __riscv_vor_vv_u8m1(
            __riscv_vand_vx_u8m1(x, (uint8_t)0x0fU, vl8_bytes),
            __riscv_vsll_vx_u8m1(y, 4, vl8_bytes), vl8_bytes);
        const vuint8m1_t p1 = __riscv_vor_vv_u8m1(
            __riscv_vsrl_vx_u8m1(x, 4, vl8_bytes),
            __riscv_vand_vx_u8m1(y, (uint8_t)0xf0U, vl8_bytes), vl8_bytes);

        // Stage through byte buffers instead of vsse32.v because dst or
        // dst_cs2_bytes may not be 4-byte aligned on strict-align targets.
        uint8_t p0_buf[16];
        uint8_t p1_buf[16];
        __riscv_vse8_v_u8m1(p0_buf, p0, vl8_bytes);
        __riscv_vse8_v_u8m1(p1_buf, p1, vl8_bytes);

        uint8_t *const low_dst = record + local_n * 4;
        uint8_t *const high_dst = record + 4 * tile_bytes + local_n * 4;
        for (size_t u = 0; u < qblock_len / 8; ++u) {
          __builtin_memcpy(low_dst + u * tile_bytes, p0_buf + u * 4, 4);
          __builtin_memcpy(high_dst + u * tile_bytes, p1_buf + u * 4, 4);
        }

        uint16_t scale_low = 0;
        uint16_t scale_high = 0;
        if (has_low) {
          __builtin_memcpy(&scale_low, low_rec, sizeof(scale_low));
        }
        if (has_high) {
          __builtin_memcpy(&scale_high, high_rec, sizeof(scale_high));
        }
        __builtin_memcpy(record + quants_bytes + local_n * sizeof(uint16_t),
                         &scale_low, sizeof(scale_low));
        __builtin_memcpy(record + quants_bytes +
                             (local_n + half_width) * sizeof(uint16_t),
                         &scale_high, sizeof(scale_high));
      }
    }
  }
}

SKL_FUNC void
skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
    size_t k, size_t n, const void *SKL_RESTRICT src, size_t src_cs1_bytes,
    void *SKL_RESTRICT dst, size_t dst_cs2_bytes) {
  if (k == 0 || n == 0) {
    return;
  }

  const size_t n0 = __riscv_vsetvlmax_e8m1();
  const bool src_aligned = (uintptr_t)src % sizeof(uint16_t) == 0 &&
                           (n <= 1 || src_cs1_bytes % sizeof(uint16_t) == 0);
  const bool dst_aligned = (uintptr_t)dst % sizeof(uint32_t) == 0 &&
                           (n <= n0 || dst_cs2_bytes % sizeof(uint32_t) == 0);

  if (src_aligned && dst_aligned) {
    skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_aligned_zve32x(
        k, n, n0, src, src_cs1_bytes, dst, dst_cs2_bytes);
  } else {
    skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_unaligned_zve32x(
        k, n, n0, src, src_cs1_bytes, dst, dst_cs2_bytes);
  }
}
