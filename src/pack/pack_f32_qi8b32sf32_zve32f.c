// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_zve32f)
#error This file requires the Zve32f extension
#endif

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "skl-common.h"

/*
 * Dynamic per-block symmetric int8 quantization (`f32 -> qi8b32sf32p1x32st`):
 *
 * Each 32-element FP32 block fits in one `vfloat32m8_t` and is packed into a
 * 36-byte trailing-scale record:
 *
 *   [ 32 x int8_t quants (bytes 0..31) | float scale d (bytes 32..35) ]
 *
 * Per-block steps:
 *   1. Find `amax = max(|x[0..31]|)` via `vfabs` + `vfredmax` (seeded with 0).
 *   2. Compute `d = amax / 127.0f` and `id = (d != 0) ? 1.0f / d : 0.0f`
 *      (all-zero blocks emit `d = 0` and zero quants, avoiding 0/0).
 *   3. Scale `v_x * id`, round with `__RISCV_FRM_RMM` (round-to-nearest, ties
 *      away from zero, matching C `roundf()`) while narrowing `f32m8 -> i16m4`,
 *      then narrow `i16m4 -> i8m2` and store the 32 quantized bytes.
 */

// dst is 4-byte aligned and (m <= 1 || dst_rs1_bytes is a multiple of 4)
SKL_FUNC_PRIVATE void skl_pack_f32_qi8b32sf32p1x32st_aligned_zve32f(
    size_t m, size_t k, const float *SKL_RESTRICT src, size_t rs,
    void *SKL_RESTRICT dst, size_t dst_rs1_bytes) {
  const size_t qblock_len = 32;
  const size_t record_bytes = qblock_len + sizeof(float);
  const size_t kb_count = k / qblock_len;
  const size_t vl = __riscv_vsetvl_e32m8(qblock_len);
  int8_t *const dst_ptr = (int8_t *)dst;

  for (size_t row = 0; row < m; ++row) {
    for (size_t kb = 0; kb < kb_count; ++kb) {
      vfloat32m8_t v_x =
          __riscv_vle32_v_f32m8(src + row * rs + kb * qblock_len, vl);
      const vfloat32m8_t v_abs = __riscv_vfabs_v_f32m8(v_x, vl);
      const vfloat32m1_t v_zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
      const vfloat32m1_t v_max =
          __riscv_vfredmax_vs_f32m8_f32m1(v_abs, v_zero, vl);
      const float d = __riscv_vfmv_f_s_f32m1_f32(v_max) / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;

      int8_t *const block = dst_ptr + row * dst_rs1_bytes + kb * record_bytes;
      __builtin_memcpy(
          __builtin_assume_aligned(block + qblock_len, sizeof(float)), &d,
          sizeof(d));
      v_x = __riscv_vfmul_vf_f32m8(v_x, id, vl);
      const vint16m4_t v_i16 =
          __riscv_vfncvt_x_f_w_i16m4_rm(v_x, __RISCV_FRM_RMM, vl);
      const vint8m2_t v_i8 = __riscv_vncvt_x_x_w_i8m2(v_i16, vl);
      __riscv_vse8_v_i8m2(block, v_i8, vl);
    }
  }
}

// dst need not be 4-byte aligned nor dst_rs1_bytes a multiple of 4
SKL_FUNC_PRIVATE void skl_pack_f32_qi8b32sf32p1x32st_unaligned_zve32f(
    size_t m, size_t k, const float *SKL_RESTRICT src, size_t rs,
    void *SKL_RESTRICT dst, size_t dst_rs1_bytes) {
  const size_t qblock_len = 32;
  const size_t record_bytes = qblock_len + sizeof(float);
  const size_t kb_count = k / qblock_len;
  const size_t vl = __riscv_vsetvl_e32m8(qblock_len);
  int8_t *const dst_ptr = (int8_t *)dst;

  for (size_t row = 0; row < m; ++row) {
    for (size_t kb = 0; kb < kb_count; ++kb) {
      vfloat32m8_t v_x =
          __riscv_vle32_v_f32m8(src + row * rs + kb * qblock_len, vl);
      const vfloat32m8_t v_abs = __riscv_vfabs_v_f32m8(v_x, vl);
      const vfloat32m1_t v_zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
      const vfloat32m1_t v_max =
          __riscv_vfredmax_vs_f32m8_f32m1(v_abs, v_zero, vl);
      const float d = __riscv_vfmv_f_s_f32m1_f32(v_max) / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;

      int8_t *const block = dst_ptr + row * dst_rs1_bytes + kb * record_bytes;
      __builtin_memcpy(block + qblock_len, &d, sizeof(d));
      v_x = __riscv_vfmul_vf_f32m8(v_x, id, vl);
      const vint16m4_t v_i16 =
          __riscv_vfncvt_x_f_w_i16m4_rm(v_x, __RISCV_FRM_RMM, vl);
      const vint8m2_t v_i8 = __riscv_vncvt_x_x_w_i8m2(v_i16, vl);
      __riscv_vse8_v_i8m2(block, v_i8, vl);
    }
  }
}

SKL_FUNC void skl_pack_f32_qi8b32sf32p1x32st_zve32f(
    size_t m, size_t k, const float *SKL_RESTRICT src, size_t rs,
    void *SKL_RESTRICT dst, size_t dst_rs1_bytes) {
  if (m == 0 || k == 0) {
    return;
  }

  if ((uintptr_t)dst % sizeof(float) == 0 &&
      (m <= 1 || dst_rs1_bytes % sizeof(float) == 0)) {
    skl_pack_f32_qi8b32sf32p1x32st_aligned_zve32f(m, k, src, rs, dst,
                                                  dst_rs1_bytes);
  } else {
    skl_pack_f32_qi8b32sf32p1x32st_unaligned_zve32f(m, k, src, rs, dst,
                                                    dst_rs1_bytes);
  }
}
