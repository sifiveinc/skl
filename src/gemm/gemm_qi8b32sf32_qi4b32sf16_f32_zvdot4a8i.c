// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_zvdot4a8i)
#error This source file requires compiler support for the Zvdot4a8i extension.
#endif

#if !defined(__riscv_zve32f)
#error This source file requires compiler support for the RISC-V Zve32f extension.
#endif

#if !defined(__riscv_zvfh)
#error This source file requires compiler support for the RISC-V Zvfh extension.
#endif

#include <riscv_vector.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "skl-common.h"

SKL_FUNC_PRIVATE uint32_t
load_qi8b32sf32p1x32st_quants_aligned(const int8_t *block, size_t word) {
  uint32_t val;
  __builtin_memcpy(&val,
                   __builtin_assume_aligned(block + word * sizeof(uint32_t),
                                            sizeof(uint32_t)),
                   sizeof(val));
  return val;
}

SKL_FUNC_PRIVATE float
load_qi8b32sf32p1x32st_scale_aligned(const int8_t *block) {
  const size_t qblock_len = 32;
  float scale;
  __builtin_memcpy(&scale,
                   __builtin_assume_aligned(block + qblock_len, sizeof(float)),
                   sizeof(scale));
  return scale;
}

SKL_FUNC_PRIVATE uint32_t
load_qi8b32sf32p1x32st_quants_unaligned(const int8_t *block, size_t word) {
  uint32_t val;
  __builtin_memcpy(&val, block + word * sizeof(uint32_t), sizeof(val));
  return val;
}

SKL_FUNC_PRIVATE float
load_qi8b32sf32p1x32st_scale_unaligned(const int8_t *block) {
  const size_t qblock_len = 32;
  float scale;
  __builtin_memcpy(&scale, block + qblock_len, sizeof(scale));
  return scale;
}

/*
 * Microkernel design notes (shared by the 3xm4 / 2xm4 / 1xm4 paths below):
 *
 * 1. Column-half nibble interleave (`nich`) -> zero-shuffle u32m4 unpack:
 *    Each tile holds 4 consecutive K-elements for all n0 columns in
 *    `tile_bytes = 2 * n0` bytes (`u8m2`). Each byte packs two signed 4-bit
 *    weights from the same K position in paired columns (j, j + n0/2):
 *
 *      byte:  [ hi nibble: col j + n0/2 | lo nibble: col j ]
 *
 *    Decoding each half in place, concatenating (`vlmul_ext` + `vset`), and
 *    reinterpreting `u8m4 -> u32m4` (zero-cost bitcast):
 *
 *      low  = vsll(packed, 4)     -> 16 * [ col 0,    ..., col n0/2-1 ]
 *      high = vand(packed, 0xf0U) -> 16 * [ col n0/2, ..., col n0-1   ]
 *      bvec = vreinterpret(concat(low, high))
 *                                 -> 16 * [ col 0,    ..., col n0-1   ]
 *
 *    Every 4-byte lane in `bvec` (`u32m4`) is now one output column's 4 K
 *    weights, matching `vdot4a.vx` (`VLMAX(e32m4) = n0`) with no shuffles.
 *
 * 2. 16x sign-preserving decode with deferred 0.0625f (2^-4) rescaling:
 *    `vsll 4` shifts the low nibble to bits [7:4] (zero-filling bits [3:0])
 *    and `vand 0xf0U` (`vand.vi -16`) masks out bits [3:0] of the high nibble.
 *    Both yield signed `16 * w in [-128, 112]` in 1 instruction (saving
 *    `vsra 4`). Over a 32-element block, `|dot| <= 32 * 128 * 128 = 524,288`
 *    fits in `int32_t` and is exact in FP32 (24-bit significand), so
 *    multiplying by `0.0625f` after `vfcvt` only decrements the exponent by 4
 *    with zero rounding error.
 *
 * 3. Register tiling and K-word unrolling (32 architectural RVV vregs):
 *      3xm4 (2x K-unroll): result0..2 (12) + dot0..2 (12) + bvec0..1 (8) = 32
 *      2xm4 (2x K-unroll): 2-row tail path
 *      1xm4 (4x K-unroll): GEMV / 1-row tail with dual `dot0`/`dot1`
 *                          accumulators for extra ILP along K
 */

// a is 4-byte aligned (with 4-byte-multiple rsa1_bytes) and b_panel is 4-byte
// aligned
SKL_FUNC_PRIVATE void
skl_gemm_a1b01_3xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a,
    size_t rsa1_bytes, const uint8_t *SKL_RESTRICT b_panel,
    float *SKL_RESTRICT c, size_t rsc, bool accum) {
  const size_t qblock_len = 32;
  const size_t a_record_bytes = qblock_len + sizeof(float);
  const size_t b_quants_per_col = qblock_len / 2;
  const size_t b_bytes_per_col = b_quants_per_col + sizeof(_Float16);
  const size_t kb_count = k / qblock_len;
  const size_t tile_bytes = 2 * n0;
  vfloat32m4_t result0 = __riscv_vfmv_v_f_f32m4(0.0f, n);
  vfloat32m4_t result1 = __riscv_vfmv_v_f_f32m4(0.0f, n);
  vfloat32m4_t result2 = __riscv_vfmv_v_f_f32m4(0.0f, n);

  for (size_t kb = 0; kb < kb_count; ++kb) {
    vint32m4_t dot0 = __riscv_vmv_v_x_i32m4(0, n);
    vint32m4_t dot1 = __riscv_vmv_v_x_i32m4(0, n);
    vint32m4_t dot2 = __riscv_vmv_v_x_i32m4(0, n);
    const int8_t *const a0 = a + kb * a_record_bytes;
    const int8_t *const a1 = a0 + rsa1_bytes;
    const int8_t *const a2 = a1 + rsa1_bytes;
    const uint8_t *const record = b_panel + kb * b_bytes_per_col * n0;
    const uint8_t *b_ptr = record;

    for (size_t word = 0; word < qblock_len / sizeof(uint32_t); word += 2) {
      vuint8m2_t packed0 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed1 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;

      // Decode both halves as signed 16*w; normalize each block before scaling.
      const vuint8m2_t low0 = __riscv_vsll_vx_u8m2(packed0, 4, tile_bytes);
      const vuint8m2_t low1 = __riscv_vsll_vx_u8m2(packed1, 4, tile_bytes);
      packed0 = __riscv_vand_vx_u8m2(packed0, 0xf0U, tile_bytes);
      packed1 = __riscv_vand_vx_u8m2(packed1, 0xf0U, tile_bytes);
      const vuint32m4_t bvec0 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low0), 1, packed0));
      const vuint32m4_t bvec1 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low1), 1, packed1));

      dot0 = __riscv_vdot4a_vx_i32m4(
          dot0, bvec0, load_qi8b32sf32p1x32st_quants_aligned(a0, word), n);
      dot1 = __riscv_vdot4a_vx_i32m4(
          dot1, bvec0, load_qi8b32sf32p1x32st_quants_aligned(a1, word), n);
      dot2 = __riscv_vdot4a_vx_i32m4(
          dot2, bvec0, load_qi8b32sf32p1x32st_quants_aligned(a2, word), n);
      dot0 = __riscv_vdot4a_vx_i32m4(
          dot0, bvec1, load_qi8b32sf32p1x32st_quants_aligned(a0, word + 1), n);
      dot1 = __riscv_vdot4a_vx_i32m4(
          dot1, bvec1, load_qi8b32sf32p1x32st_quants_aligned(a1, word + 1), n);
      dot2 = __riscv_vdot4a_vx_i32m4(
          dot2, bvec1, load_qi8b32sf32p1x32st_quants_aligned(a2, word + 1), n);
    }

    const vfloat16m2_t scales_f16 = __riscv_vle16_v_f16m2(
        (const _Float16 *)(record + b_quants_per_col * n0), n);
    const vfloat32m4_t scales = __riscv_vfwcvt_f_f_v_f32m4(scales_f16, n);

    vfloat32m4_t scaled0 = __riscv_vfcvt_f_x_v_f32m4(dot0, n);
    scaled0 = __riscv_vfmul_vf_f32m4(scaled0, 0.0625f, n);
    scaled0 = __riscv_vfmul_vf_f32m4(
        scaled0, load_qi8b32sf32p1x32st_scale_aligned(a0), n);
    result0 = __riscv_vfmacc_vv_f32m4(result0, scaled0, scales, n);

    vfloat32m4_t scaled1 = __riscv_vfcvt_f_x_v_f32m4(dot1, n);
    scaled1 = __riscv_vfmul_vf_f32m4(scaled1, 0.0625f, n);
    scaled1 = __riscv_vfmul_vf_f32m4(
        scaled1, load_qi8b32sf32p1x32st_scale_aligned(a1), n);
    result1 = __riscv_vfmacc_vv_f32m4(result1, scaled1, scales, n);

    vfloat32m4_t scaled2 = __riscv_vfcvt_f_x_v_f32m4(dot2, n);
    scaled2 = __riscv_vfmul_vf_f32m4(scaled2, 0.0625f, n);
    scaled2 = __riscv_vfmul_vf_f32m4(
        scaled2, load_qi8b32sf32p1x32st_scale_aligned(a2), n);
    result2 = __riscv_vfmacc_vv_f32m4(result2, scaled2, scales, n);
  }

  if (accum) {
    result0 = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c, n), result0, n);
    result1 =
        __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c + rsc, n), result1, n);
    result2 = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c + 2 * rsc, n),
                                     result2, n);
  }

  __riscv_vse32_v_f32m4(c, result0, n);
  __riscv_vse32_v_f32m4(c + rsc, result1, n);
  __riscv_vse32_v_f32m4(c + 2 * rsc, result2, n);
}

// a is 4-byte aligned (with 4-byte-multiple rsa1_bytes) and b_panel is 4-byte
// aligned
SKL_FUNC_PRIVATE void
skl_gemm_a1b01_2xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a,
    size_t rsa1_bytes, const uint8_t *SKL_RESTRICT b_panel,
    float *SKL_RESTRICT c, size_t rsc, bool accum) {
  const size_t qblock_len = 32;
  const size_t a_record_bytes = qblock_len + sizeof(float);
  const size_t b_quants_per_col = qblock_len / 2;
  const size_t b_bytes_per_col = b_quants_per_col + sizeof(_Float16);
  const size_t kb_count = k / qblock_len;
  const size_t tile_bytes = 2 * n0;
  vfloat32m4_t result0 = __riscv_vfmv_v_f_f32m4(0.0f, n);
  vfloat32m4_t result1 = __riscv_vfmv_v_f_f32m4(0.0f, n);

  for (size_t kb = 0; kb < kb_count; ++kb) {
    vint32m4_t dot0 = __riscv_vmv_v_x_i32m4(0, n);
    vint32m4_t dot1 = __riscv_vmv_v_x_i32m4(0, n);
    const int8_t *const a0 = a + kb * a_record_bytes;
    const int8_t *const a1 = a0 + rsa1_bytes;
    const uint8_t *const record = b_panel + kb * b_bytes_per_col * n0;
    const uint8_t *b_ptr = record;

    for (size_t word = 0; word < qblock_len / sizeof(uint32_t); word += 2) {
      vuint8m2_t packed0 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed1 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;

      const vuint8m2_t low0 = __riscv_vsll_vx_u8m2(packed0, 4, tile_bytes);
      const vuint8m2_t low1 = __riscv_vsll_vx_u8m2(packed1, 4, tile_bytes);
      packed0 = __riscv_vand_vx_u8m2(packed0, 0xf0U, tile_bytes);
      packed1 = __riscv_vand_vx_u8m2(packed1, 0xf0U, tile_bytes);
      const vuint32m4_t bvec0 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low0), 1, packed0));
      const vuint32m4_t bvec1 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low1), 1, packed1));

      dot0 = __riscv_vdot4a_vx_i32m4(
          dot0, bvec0, load_qi8b32sf32p1x32st_quants_aligned(a0, word), n);
      dot1 = __riscv_vdot4a_vx_i32m4(
          dot1, bvec0, load_qi8b32sf32p1x32st_quants_aligned(a1, word), n);
      dot0 = __riscv_vdot4a_vx_i32m4(
          dot0, bvec1, load_qi8b32sf32p1x32st_quants_aligned(a0, word + 1), n);
      dot1 = __riscv_vdot4a_vx_i32m4(
          dot1, bvec1, load_qi8b32sf32p1x32st_quants_aligned(a1, word + 1), n);
    }

    const vfloat16m2_t scales_f16 = __riscv_vle16_v_f16m2(
        (const _Float16 *)(record + b_quants_per_col * n0), n);
    const vfloat32m4_t scales = __riscv_vfwcvt_f_f_v_f32m4(scales_f16, n);

    vfloat32m4_t scaled0 = __riscv_vfcvt_f_x_v_f32m4(dot0, n);
    scaled0 = __riscv_vfmul_vf_f32m4(scaled0, 0.0625f, n);
    scaled0 = __riscv_vfmul_vf_f32m4(
        scaled0, load_qi8b32sf32p1x32st_scale_aligned(a0), n);
    result0 = __riscv_vfmacc_vv_f32m4(result0, scaled0, scales, n);

    vfloat32m4_t scaled1 = __riscv_vfcvt_f_x_v_f32m4(dot1, n);
    scaled1 = __riscv_vfmul_vf_f32m4(scaled1, 0.0625f, n);
    scaled1 = __riscv_vfmul_vf_f32m4(
        scaled1, load_qi8b32sf32p1x32st_scale_aligned(a1), n);
    result1 = __riscv_vfmacc_vv_f32m4(result1, scaled1, scales, n);
  }

  if (accum) {
    result0 = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c, n), result0, n);
    result1 =
        __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c + rsc, n), result1, n);
  }

  __riscv_vse32_v_f32m4(c, result0, n);
  __riscv_vse32_v_f32m4(c + rsc, result1, n);
}

// a is 4-byte aligned and b_panel is 4-byte aligned
SKL_FUNC_PRIVATE void
skl_gemv_a1b01_1xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a,
    const uint8_t *SKL_RESTRICT b_panel, float *SKL_RESTRICT c, bool accum) {
  const size_t qblock_len = 32;
  const size_t a_record_bytes = qblock_len + sizeof(float);
  const size_t b_quants_per_col = qblock_len / 2;
  const size_t b_bytes_per_col = b_quants_per_col + sizeof(_Float16);
  const size_t kb_count = k / qblock_len;
  const size_t tile_bytes = 2 * n0;
  vfloat32m4_t result = __riscv_vfmv_v_f_f32m4(0.0f, n);

  for (size_t kb = 0; kb < kb_count; ++kb) {
    vint32m4_t dot0 = __riscv_vmv_v_x_i32m4(0, n);
    vint32m4_t dot1 = __riscv_vmv_v_x_i32m4(0, n);
    const int8_t *const a_block = a + kb * a_record_bytes;
    const uint8_t *const record = b_panel + kb * b_bytes_per_col * n0;
    const uint8_t *b_ptr = record;

    for (size_t word = 0; word < qblock_len / sizeof(uint32_t); word += 4) {
      const uint32_t a0 = load_qi8b32sf32p1x32st_quants_aligned(a_block, word);
      const uint32_t a1 =
          load_qi8b32sf32p1x32st_quants_aligned(a_block, word + 1);
      const uint32_t a2 =
          load_qi8b32sf32p1x32st_quants_aligned(a_block, word + 2);
      const uint32_t a3 =
          load_qi8b32sf32p1x32st_quants_aligned(a_block, word + 3);

      vuint8m2_t packed0 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed1 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed2 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed3 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;

      const vuint8m2_t low0 = __riscv_vsll_vx_u8m2(packed0, 4, tile_bytes);
      const vuint8m2_t low1 = __riscv_vsll_vx_u8m2(packed1, 4, tile_bytes);
      const vuint8m2_t low2 = __riscv_vsll_vx_u8m2(packed2, 4, tile_bytes);
      const vuint8m2_t low3 = __riscv_vsll_vx_u8m2(packed3, 4, tile_bytes);
      packed0 = __riscv_vand_vx_u8m2(packed0, 0xf0U, tile_bytes);
      packed1 = __riscv_vand_vx_u8m2(packed1, 0xf0U, tile_bytes);
      packed2 = __riscv_vand_vx_u8m2(packed2, 0xf0U, tile_bytes);
      packed3 = __riscv_vand_vx_u8m2(packed3, 0xf0U, tile_bytes);
      const vuint32m4_t bvec0 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low0), 1, packed0));
      const vuint32m4_t bvec1 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low1), 1, packed1));
      const vuint32m4_t bvec2 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low2), 1, packed2));
      const vuint32m4_t bvec3 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low3), 1, packed3));

      dot0 = __riscv_vdot4a_vx_i32m4(dot0, bvec0, a0, n);
      dot1 = __riscv_vdot4a_vx_i32m4(dot1, bvec1, a1, n);
      dot0 = __riscv_vdot4a_vx_i32m4(dot0, bvec2, a2, n);
      dot1 = __riscv_vdot4a_vx_i32m4(dot1, bvec3, a3, n);
    }

    dot0 = __riscv_vadd_vv_i32m4(dot0, dot1, n);
    vfloat32m4_t scaled = __riscv_vfcvt_f_x_v_f32m4(dot0, n);
    scaled = __riscv_vfmul_vf_f32m4(scaled, 0.0625f, n);
    scaled = __riscv_vfmul_vf_f32m4(
        scaled, load_qi8b32sf32p1x32st_scale_aligned(a_block), n);
    const vfloat16m2_t scales_f16 = __riscv_vle16_v_f16m2(
        (const _Float16 *)(record + b_quants_per_col * n0), n);
    const vfloat32m4_t scales = __riscv_vfwcvt_f_f_v_f32m4(scales_f16, n);
    result = __riscv_vfmacc_vv_f32m4(result, scaled, scales, n);
  }

  if (accum) {
    result = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c, n), result, n);
  }

  __riscv_vse32_v_f32m4(c, result, n);
}

// a and b_panel may have arbitrary byte alignment
SKL_FUNC_PRIVATE void
skl_gemv_a1b01_1xm4_unaligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a,
    const uint8_t *SKL_RESTRICT b_panel, float *SKL_RESTRICT c, bool accum) {
  const size_t qblock_len = 32;
  const size_t a_record_bytes = qblock_len + sizeof(float);
  const size_t b_quants_per_col = qblock_len / 2;
  const size_t b_bytes_per_col = b_quants_per_col + sizeof(_Float16);
  const size_t kb_count = k / qblock_len;
  const size_t tile_bytes = 2 * n0;
  vfloat32m4_t result = __riscv_vfmv_v_f_f32m4(0.0f, n);

  for (size_t kb = 0; kb < kb_count; ++kb) {
    vint32m4_t dot0 = __riscv_vmv_v_x_i32m4(0, n);
    vint32m4_t dot1 = __riscv_vmv_v_x_i32m4(0, n);
    const int8_t *const a_block = a + kb * a_record_bytes;
    const uint8_t *const record = b_panel + kb * b_bytes_per_col * n0;
    const uint8_t *b_ptr = record;

    for (size_t word = 0; word < qblock_len / sizeof(uint32_t); word += 4) {
      const uint32_t a0 =
          load_qi8b32sf32p1x32st_quants_unaligned(a_block, word);
      const uint32_t a1 =
          load_qi8b32sf32p1x32st_quants_unaligned(a_block, word + 1);
      const uint32_t a2 =
          load_qi8b32sf32p1x32st_quants_unaligned(a_block, word + 2);
      const uint32_t a3 =
          load_qi8b32sf32p1x32st_quants_unaligned(a_block, word + 3);

      vuint8m2_t packed0 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed1 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed2 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;
      vuint8m2_t packed3 = __riscv_vle8_v_u8m2(b_ptr, tile_bytes);
      b_ptr += tile_bytes;

      const vuint8m2_t low0 = __riscv_vsll_vx_u8m2(packed0, 4, tile_bytes);
      const vuint8m2_t low1 = __riscv_vsll_vx_u8m2(packed1, 4, tile_bytes);
      const vuint8m2_t low2 = __riscv_vsll_vx_u8m2(packed2, 4, tile_bytes);
      const vuint8m2_t low3 = __riscv_vsll_vx_u8m2(packed3, 4, tile_bytes);
      packed0 = __riscv_vand_vx_u8m2(packed0, 0xf0U, tile_bytes);
      packed1 = __riscv_vand_vx_u8m2(packed1, 0xf0U, tile_bytes);
      packed2 = __riscv_vand_vx_u8m2(packed2, 0xf0U, tile_bytes);
      packed3 = __riscv_vand_vx_u8m2(packed3, 0xf0U, tile_bytes);
      const vuint32m4_t bvec0 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low0), 1, packed0));
      const vuint32m4_t bvec1 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low1), 1, packed1));
      const vuint32m4_t bvec2 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low2), 1, packed2));
      const vuint32m4_t bvec3 =
          __riscv_vreinterpret_v_u8m4_u32m4(__riscv_vset_v_u8m2_u8m4(
              __riscv_vlmul_ext_v_u8m2_u8m4(low3), 1, packed3));

      dot0 = __riscv_vdot4a_vx_i32m4(dot0, bvec0, a0, n);
      dot1 = __riscv_vdot4a_vx_i32m4(dot1, bvec1, a1, n);
      dot0 = __riscv_vdot4a_vx_i32m4(dot0, bvec2, a2, n);
      dot1 = __riscv_vdot4a_vx_i32m4(dot1, bvec3, a3, n);
    }

    dot0 = __riscv_vadd_vv_i32m4(dot0, dot1, n);
    vfloat32m4_t scaled = __riscv_vfcvt_f_x_v_f32m4(dot0, n);
    scaled = __riscv_vfmul_vf_f32m4(scaled, 0.0625f, n);
    scaled = __riscv_vfmul_vf_f32m4(
        scaled, load_qi8b32sf32p1x32st_scale_unaligned(a_block), n);
    const vuint8m2_t scale_bytes = __riscv_vle8_v_u8m2(
        record + b_quants_per_col * n0, n * sizeof(_Float16));
    const vfloat16m2_t scales_f16 = __riscv_vreinterpret_v_u16m2_f16m2(
        __riscv_vreinterpret_v_u8m2_u16m2(scale_bytes));
    const vfloat32m4_t scales = __riscv_vfwcvt_f_f_v_f32m4(scales_f16, n);
    result = __riscv_vfmacc_vv_f32m4(result, scaled, scales, n);
  }

  if (accum) {
    result = __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(c, n), result, n);
  }

  __riscv_vse32_v_f32m4(c, result, n);
}

// a is 4-byte aligned (with 4-byte-multiple rsa1_bytes when m > 1) and b is
// 4-byte aligned (with 4-byte-multiple csb2_bytes when n > n0)
SKL_FUNC_PRIVATE void
skl_gemm_a1b01_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t m, size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a_ptr,
    size_t rsa1_bytes, const uint8_t *SKL_RESTRICT b_ptr, size_t csb2_bytes,
    float *SKL_RESTRICT c, size_t rsc, bool accum) {
  size_t i = 0;
  for (; i + 3 <= m; i += 3) {
    const int8_t *const a_strip = a_ptr + i * rsa1_bytes;
    const uint8_t *b_panel = b_ptr;
    float *const c_strip = c + i * rsc;

    for (size_t j = 0; j < n; j += n0, b_panel += csb2_bytes) {
      const size_t n_rem = n - j;
      const size_t n_vl = n_rem < n0 ? n_rem : n0;
      skl_gemm_a1b01_3xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
          n_vl, k, n0, a_strip, rsa1_bytes, b_panel, c_strip + j, rsc, accum);
    }
  }

  if (m - i == 2) {
    const int8_t *const a_strip = a_ptr + i * rsa1_bytes;
    const uint8_t *b_panel = b_ptr;
    float *const c_strip = c + i * rsc;

    for (size_t j = 0; j < n; j += n0, b_panel += csb2_bytes) {
      const size_t n_rem = n - j;
      const size_t n_vl = n_rem < n0 ? n_rem : n0;
      skl_gemm_a1b01_2xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
          n_vl, k, n0, a_strip, rsa1_bytes, b_panel, c_strip + j, rsc, accum);
    }
  } else if (m - i == 1) {
    const int8_t *const a_row = a_ptr + i * rsa1_bytes;
    const uint8_t *b_panel = b_ptr;
    float *const c_row = c + i * rsc;

    for (size_t j = 0; j < n; j += n0, b_panel += csb2_bytes) {
      const size_t n_rem = n - j;
      const size_t n_vl = n_rem < n0 ? n_rem : n0;
      skl_gemv_a1b01_1xm4_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
          n_vl, k, n0, a_row, b_panel, c_row + j, accum);
    }
  }
}

// a and b may have arbitrary byte alignment and strides
SKL_FUNC_PRIVATE void
skl_gemm_a1b01_unaligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t m, size_t n, size_t k, size_t n0, const int8_t *SKL_RESTRICT a_ptr,
    size_t rsa1_bytes, const uint8_t *SKL_RESTRICT b_ptr, size_t csb2_bytes,
    float *SKL_RESTRICT c, size_t rsc, bool accum) {
  for (size_t i = 0; i < m; ++i) {
    const int8_t *const a_row = a_ptr + i * rsa1_bytes;
    const uint8_t *b_panel = b_ptr;
    float *const c_row = c + i * rsc;

    for (size_t j = 0; j < n; j += n0, b_panel += csb2_bytes) {
      const size_t n_rem = n - j;
      const size_t n_vl = n_rem < n0 ? n_rem : n0;
      skl_gemv_a1b01_1xm4_unaligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
          n_vl, k, n0, a_row, b_panel, c_row + j, accum);
    }
  }
}

SKL_FUNC void
skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t m, size_t n, size_t k, const void *SKL_RESTRICT a, size_t rsa1_bytes,
    const void *SKL_RESTRICT b, size_t csb2_bytes, float *SKL_RESTRICT c,
    size_t rsc, bool accum) {
  if (m == 0 || n == 0) {
    return;
  }

  if (k == 0) {
    if (!accum) {
      for (size_t i = 0; i < m; ++i) {
        float *c_row = c + i * rsc;
        size_t n_rem = n;
        while (n_rem > 0) {
          const size_t vl = __riscv_vsetvl_e32m4(n_rem);
          const vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
          __riscv_vse32_v_f32m4(c_row, vzero, vl);
          c_row += vl;
          n_rem -= vl;
        }
      }
    }
    return;
  }

  const size_t n0 = __riscv_vsetvlmax_e32m4();
  const int8_t *const a_ptr = (const int8_t *)a;
  const uint8_t *const b_ptr = (const uint8_t *)b;
  const bool a_aligned = (uintptr_t)a % sizeof(uint32_t) == 0 &&
                         (m <= 1 || rsa1_bytes % sizeof(uint32_t) == 0);
  const bool b_aligned = (uintptr_t)b % sizeof(uint32_t) == 0 &&
                         (n <= n0 || csb2_bytes % sizeof(uint32_t) == 0);

  if (a_aligned && b_aligned) {
    skl_gemm_a1b01_aligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
        m, n, k, n0, a_ptr, rsa1_bytes, b_ptr, csb2_bytes, c, rsc, accum);
  } else {
    skl_gemm_a1b01_unaligned_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
        m, n, k, n0, a_ptr, rsa1_bytes, b_ptr, csb2_bytes, c, rsc, accum);
  }
}
