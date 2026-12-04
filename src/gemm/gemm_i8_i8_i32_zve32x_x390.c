// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_zve32x) || __riscv_zve32x < 1000000
#error This file requires the RISC-V Zve32x extension, version 1000000.
#endif

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "skl-common.h"

#if defined(__riscv_zihintntl)
#define NTL_P1 "ntl.p1 \n\t"
#else
#define NTL_P1
#endif

/**
 * @brief RVV int8 matrix-matrix multiplication with int32 output for row-major
 * matrices, tuned for X390.
 *
 * @param m - Number of rows in matrices A and C.
 * @param n - Number of columns in matrices B and C.
 * @param k - Number of columns in A and rows in B (inner dimension).
 * @param alpha - Scalar multiplier for A*B product.
 * @param a - Pointer to matrix A.
 * @param rsa - Row stride of matrix A in elements.
 * @param b - Pointer to matrix B.
 * @param rsb - Row stride of matrix B in elements.
 * @param beta - Scalar multiplier for matrix C.
 * @param c - Pointer to matrix C.
 * @param rsc - Row stride of matrix C in elements.
 *
 * Computes `C = alpha * A * B + beta * C` for int8 row-major matrices A and B
 * and int32 output matrix C.
 *
 * Functionally equivalent to calling:
 * ```
 * skl_gemm_i8rc_i8rc_i32rc_ref(
 *     m, n, k,
 *     alpha,
 *     a, rsa, 1,
 *     b, rsb, 1,
 *     beta,
 *     c, rsc, 1
 * );
 * ```
 * Uses a 4 x LMUL=4 x 4 register tile. Vectorized across the N dimension.
 *
 * @note
 * Works best when `m >= 4` and `n >= __riscv_vsetvlmax_e32m4()`.
 */
SKL_FUNC_PRIVATE void skl_gemm_4xm4x4_i8_i8_i32_zve32x_x390(
    size_t m, size_t n, size_t k, int32_t alpha, const int8_t *a, size_t rsa,
    const int8_t *b, size_t rsb, int32_t beta, int32_t *c, size_t rsc) {
  size_t jj_vl;
  size_t ii;
  size_t jj;
  size_t kk;

  // A matrix has 8 bit values, which will be loaded with the lb instruction to
  // take advantage of its sign extension in order to widen the values to 16
  // bits at no cost. In some cases the compiler may decide to backup and
  // restore the registers between loop iterations (perhaps in debug builds),
  // and so these values are typed as int16_t instead of int8_t below to ensure
  // the compiler reloads them having identical least significant 16 bits.
  int16_t a00w;
  int16_t a10w;
  int16_t a20w;
  int16_t a30w;
  int16_t a01w;
  int16_t a11w;
  int16_t a21w;
  int16_t a31w;
  int16_t a02w;
  int16_t a12w;
  int16_t a22w;
  int16_t a32w;
  int16_t a03w;
  int16_t a13w;
  int16_t a23w;
  int16_t a33w;

  vint8m1_t b00;
  vint8m1_t b10;
  vint8m1_t b20;
  vint8m1_t b30;

  vint16m2_t b00w;
  vint16m2_t b10w;
  vint16m2_t b20w;
  vint16m2_t b30w;

  vint32m4_t acc00;
  vint32m4_t acc10;
  vint32m4_t acc20;
  vint32m4_t acc30;
  vint32m4_t c00;
  vint32m4_t c10;
  vint32m4_t c20;
  vint32m4_t c30;

  if (k == 0 || alpha == 0) {
    for (ii = 0; ii < m; ii++) {
      for (jj = 0; jj < n; jj += jj_vl) {
        jj_vl = __riscv_vsetvl_e32m8(n - jj);
        vint32m8_t c0m8;
        if (beta != 0) {
          c0m8 = __riscv_vle32_v_i32m8(c + ii * rsc + jj, jj_vl);
          c0m8 = __riscv_vmul_vx_i32m8(c0m8, beta, jj_vl);
        } else {
          c0m8 = __riscv_vmv_v_x_i32m8(0, jj_vl);
        }
        __riscv_vse32_v_i32m8(c + ii * rsc + jj, c0m8, jj_vl);
      }
    }
    return;
  }

  for (ii = 0; ii + 4 <= m; ii += 4) {
    for (jj = 0; jj < n; jj += jj_vl) {
      jj_vl = __riscv_vsetvl_e8m1(n - jj);

      const int8_t *a_addr0 = a + (ii + 0) * rsa;
      const int8_t *a_addr1 = a + (ii + 1) * rsa;
      const int8_t *a_addr2 = a + (ii + 2) * rsa;
      const int8_t *a_addr3 = a + (ii + 3) * rsa;
      const int8_t *b_addr0 = b + jj;

      __asm__ volatile(
          // clang-format off
          "\n\t"
          "lb %[a00w], 0(%[a_addr0]) \n\t"
          "add %[a_addr0], %[a_addr0], %[a_inc] \n\t"
          "lb %[a10w], 0(%[a_addr1]) \n\t"
          "add %[a_addr1], %[a_addr1], %[a_inc] \n\t"
          "lb %[a20w], 0(%[a_addr2]) \n\t"
          "add %[a_addr2], %[a_addr2], %[a_inc] \n\t"
          "lb %[a30w], 0(%[a_addr3]) \n\t"
          "add %[a_addr3], %[a_addr3], %[a_inc] \n\t"

          "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
          "vle8.v %[b00], (%[b_addr0]) \n\t"
          "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
          "vwcvt.x.x.v %[b00w], %[b00] \n\t"

          "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
          "vwmul.vx %[acc00], %[b00w], %[a00w] \n\t"
          "vwmul.vx %[acc10], %[b00w], %[a10w] \n\t"
          "vwmul.vx %[acc20], %[b00w], %[a20w] \n\t"
          "vwmul.vx %[acc30], %[b00w], %[a30w] \n\t"
          : [a_addr0] "+&r" (a_addr0),
            [a_addr1] "+&r" (a_addr1),
            [a_addr2] "+&r" (a_addr2),
            [a_addr3] "+&r" (a_addr3),
            [b_addr0] "+&r" (b_addr0),
            [a00w] "=&r" (a00w),
            [a10w] "=&r" (a10w),
            [a20w] "=&r" (a20w),
            [a30w] "=&r" (a30w),
            [b00] "=&vr" (b00),
            [b00w] "=&vr" (b00w),
            [acc00] "=&vr" (acc00),
            [acc10] "=&vr" (acc10),
            [acc20] "=&vr" (acc20),
            [acc30] "=vr" (acc30)
          : [a_inc] "r" (sizeof(int8_t)),
            [b_inc] "r" (sizeof(int8_t) * rsb),
            [jj_vl] "r" (jj_vl)
          : "vtype", "vl", "memory"
          // clang-format on
      );

      kk = 1;
      const size_t kk_unroll_degree = 4;
      const size_t preload_distance = 4;

      if (kk_unroll_degree + preload_distance < k) {

        __asm__ volatile(
            // clang-format off
            "\n\t"
            "lb %[a00w], 0(%[a_addr0]) \n\t"
            "lb %[a10w], 0(%[a_addr1]) \n\t"
            "lb %[a20w], 0(%[a_addr2]) \n\t"
            "lb %[a30w], 0(%[a_addr3]) \n\t"

            "lb %[a01w], 1(%[a_addr0]) \n\t"
            "lb %[a11w], 1(%[a_addr1]) \n\t"
            "lb %[a21w], 1(%[a_addr2]) \n\t"
            "lb %[a31w], 1(%[a_addr3]) \n\t"

            "lb %[a02w], 2(%[a_addr0]) \n\t"
            "lb %[a12w], 2(%[a_addr1]) \n\t"
            "lb %[a22w], 2(%[a_addr2]) \n\t"
            "lb %[a32w], 2(%[a_addr3]) \n\t"

            "lb %[a03w], 3(%[a_addr0]) \n\t"
            "lb %[a13w], 3(%[a_addr1]) \n\t"
            "lb %[a23w], 3(%[a_addr2]) \n\t"
            "lb %[a33w], 3(%[a_addr3]) \n\t"

            "add %[a_addr0], %[a_addr0], %[a_inc] \n\t"
            "add %[a_addr1], %[a_addr1], %[a_inc] \n\t"
            "add %[a_addr2], %[a_addr2], %[a_inc] \n\t"
            "add %[a_addr3], %[a_addr3], %[a_inc] \n\t"

            "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"

            "vle8.v %[b00], (%[b_addr0]) \n\t"
            "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
            "vwcvt.x.x.v %[b00w], %[b00] \n\t"

            "vle8.v %[b10], (%[b_addr0]) \n\t"
            "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
            "vwcvt.x.x.v %[b10w], %[b10] \n\t"

            "vle8.v %[b20], (%[b_addr0]) \n\t"
            "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
            "vwcvt.x.x.v %[b20w], %[b20] \n\t"

            "vle8.v %[b30], (%[b_addr0]) \n\t"
            "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
            "vwcvt.x.x.v %[b30w], %[b30] \n\t"
            : [a_addr0] "+&r" (a_addr0),
              [a_addr1] "+&r" (a_addr1),
              [a_addr2] "+&r" (a_addr2),
              [a_addr3] "+&r" (a_addr3),
              [b_addr0] "+&r" (b_addr0),
              [a00w] "=&r" (a00w),
              [a10w] "=&r" (a10w),
              [a20w] "=&r" (a20w),
              [a30w] "=&r" (a30w),
              [a01w] "=&r" (a01w),
              [a11w] "=&r" (a11w),
              [a21w] "=&r" (a21w),
              [a31w] "=&r" (a31w),
              [a02w] "=&r" (a02w),
              [a12w] "=&r" (a12w),
              [a22w] "=&r" (a22w),
              [a32w] "=&r" (a32w),
              [a03w] "=&r" (a03w),
              [a13w] "=&r" (a13w),
              [a23w] "=&r" (a23w),
              [a33w] "=&r" (a33w),
              [b00] "=&vr" (b00),
              [b10] "=&vr" (b10),
              [b20] "=&vr" (b20),
              [b30] "=&vr" (b30),
              [b00w] "=&vr" (b00w),
              [b10w] "=&vr" (b10w),
              [b20w] "=&vr" (b20w),
              [b30w] "=vr" (b30w)
            : [jj_vl] "r" (jj_vl),
              [a_inc] "r" (sizeof(int8_t) * preload_distance),
              [b_inc] "r" (sizeof(int8_t) * rsb)
            : "vtype", "vl", "memory"
            // clang-format on
        );

        for (; kk + kk_unroll_degree + preload_distance <= k;
             kk += kk_unroll_degree) {

          __asm__ volatile(
              // clang-format off
              "\n\t"
              "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
              "vwmacc.vx %[acc00], %[a00w], %[b00w] \n\t"
              "vwmacc.vx %[acc10], %[a10w], %[b00w] \n\t"
              NTL_P1
              "lb %[a00w], 0(%[a_addr0]) \n\t"
              NTL_P1
              "lb %[a10w], 0(%[a_addr1]) \n\t"
              "vwmacc.vx %[acc20], %[a20w], %[b00w] \n\t"
              "vwmacc.vx %[acc30], %[a30w], %[b00w] \n\t"
              NTL_P1
              "lb %[a20w], 0(%[a_addr2]) \n\t"
              NTL_P1
              "lb %[a30w], 0(%[a_addr3]) \n\t"

              "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
              "vle8.v %[b00], (%[b_addr0]) \n\t"
              "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
              "vwcvt.x.x.v %[b00w], %[b00] \n\t"


              "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
              "vwmacc.vx %[acc00], %[a01w], %[b10w] \n\t"
              "vwmacc.vx %[acc10], %[a11w], %[b10w] \n\t"
              NTL_P1
              "lb %[a01w], 1(%[a_addr0]) \n\t"
              NTL_P1
              "lb %[a11w], 1(%[a_addr1]) \n\t"
              "vwmacc.vx %[acc20], %[a21w], %[b10w] \n\t"
              "vwmacc.vx %[acc30], %[a31w], %[b10w] \n\t"
              NTL_P1
              "lb %[a21w], 1(%[a_addr2]) \n\t"
              NTL_P1
              "lb %[a31w], 1(%[a_addr3]) \n\t"

              "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
              "vle8.v %[b10], (%[b_addr0]) \n\t"
              "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
              "vwcvt.x.x.v %[b10w], %[b10] \n\t"


              "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
              "vwmacc.vx %[acc00], %[a02w], %[b20w] \n\t"
              "vwmacc.vx %[acc10], %[a12w], %[b20w] \n\t"
              NTL_P1
              "lb %[a02w], 2(%[a_addr0]) \n\t"
              NTL_P1
              "lb %[a12w], 2(%[a_addr1]) \n\t"
              "vwmacc.vx %[acc20], %[a22w], %[b20w] \n\t"
              "vwmacc.vx %[acc30], %[a32w], %[b20w] \n\t"
              NTL_P1
              "lb %[a22w], 2(%[a_addr2]) \n\t"
              NTL_P1
              "lb %[a32w], 2(%[a_addr3]) \n\t"

              "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
              "vle8.v %[b20], (%[b_addr0]) \n\t"
              "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
              "vwcvt.x.x.v %[b20w], %[b20] \n\t"


              "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
              "vwmacc.vx %[acc00], %[a03w], %[b30w] \n\t"
              "vwmacc.vx %[acc10], %[a13w], %[b30w] \n\t"
              NTL_P1
              "lb %[a03w], 3(%[a_addr0]) \n\t"
              NTL_P1
              "lb %[a13w], 3(%[a_addr1]) \n\t"
              "vwmacc.vx %[acc20], %[a23w], %[b30w] \n\t"
              "vwmacc.vx %[acc30], %[a33w], %[b30w] \n\t"
              NTL_P1
              "lb %[a23w], 3(%[a_addr2]) \n\t"
              NTL_P1
              "lb %[a33w], 3(%[a_addr3]) \n\t"

              "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
              "vle8.v %[b30], (%[b_addr0]) \n\t"
              "add %[b_addr0], %[b_addr0], %[b_inc] \n\t"
              "vwcvt.x.x.v %[b30w], %[b30] \n\t"

              "add %[a_addr0], %[a_addr0], %[a_inc] \n\t"
              "add %[a_addr1], %[a_addr1], %[a_inc] \n\t"
              "add %[a_addr2], %[a_addr2], %[a_inc] \n\t"
              "add %[a_addr3], %[a_addr3], %[a_inc] \n\t"
              : [a_addr0] "+&r" (a_addr0),
                [a_addr1] "+&r" (a_addr1),
                [a_addr2] "+&r" (a_addr2),
                [a_addr3] "+&r" (a_addr3),
                [b_addr0] "+&r" (b_addr0),
                [a00w] "+&r" (a00w),
                [a10w] "+&r" (a10w),
                [a20w] "+&r" (a20w),
                [a30w] "+&r" (a30w),
                [a01w] "+&r" (a01w),
                [a11w] "+&r" (a11w),
                [a21w] "+&r" (a21w),
                [a31w] "+&r" (a31w),
                [a02w] "+&r" (a02w),
                [a12w] "+&r" (a12w),
                [a22w] "+&r" (a22w),
                [a32w] "+&r" (a32w),
                [a03w] "+&r" (a03w),
                [a13w] "+&r" (a13w),
                [a23w] "+&r" (a23w),
                [a33w] "+&r" (a33w),
                [b00] "=&vr" (b00),
                [b10] "=&vr" (b10),
                [b20] "=&vr" (b20),
                [b30] "=&vr" (b30),
                [b00w] "+&vr" (b00w),
                [b10w] "+&vr" (b10w),
                [b20w] "+&vr" (b20w),
                [b30w] "+&vr" (b30w),
                [acc00] "+&vr" (acc00),
                [acc10] "+&vr" (acc10),
                [acc20] "+&vr" (acc20),
                [acc30] "+&vr" (acc30)
              : [jj_vl] "r" (jj_vl),
                [a_inc] "r" (sizeof(int8_t) * kk_unroll_degree),
                [b_inc] "r" (sizeof(int8_t) * rsb)
              : "vtype", "vl", "memory"
              // clang-format on
          );
        }

        __asm__ volatile(
            // clang-format off
            "\n\t"
            "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"

            "vwmacc.vx %[acc00], %[a00w], %[b00w] \n\t"
            "vwmacc.vx %[acc10], %[a10w], %[b00w] \n\t"
            "vwmacc.vx %[acc20], %[a20w], %[b00w] \n\t"
            "vwmacc.vx %[acc30], %[a30w], %[b00w] \n\t"

            "vwmacc.vx %[acc00], %[a01w], %[b10w] \n\t"
            "vwmacc.vx %[acc10], %[a11w], %[b10w] \n\t"
            "vwmacc.vx %[acc20], %[a21w], %[b10w] \n\t"
            "vwmacc.vx %[acc30], %[a31w], %[b10w] \n\t"

            "vwmacc.vx %[acc00], %[a02w], %[b20w] \n\t"
            "vwmacc.vx %[acc10], %[a12w], %[b20w] \n\t"
            "vwmacc.vx %[acc20], %[a22w], %[b20w] \n\t"
            "vwmacc.vx %[acc30], %[a32w], %[b20w] \n\t"

            "vwmacc.vx %[acc00], %[a03w], %[b30w] \n\t"
            "vwmacc.vx %[acc10], %[a13w], %[b30w] \n\t"
            "vwmacc.vx %[acc20], %[a23w], %[b30w] \n\t"
            "vwmacc.vx %[acc30], %[a33w], %[b30w] \n\t"
            : [acc00] "+&vr" (acc00),
              [acc10] "+&vr" (acc10),
              [acc20] "+&vr" (acc20),
              [acc30] "+&vr" (acc30)
            : [jj_vl] "r" (jj_vl),
              [a00w] "r" (a00w),
              [a10w] "r" (a10w),
              [a20w] "r" (a20w),
              [a30w] "r" (a30w),
              [a01w] "r" (a01w),
              [a11w] "r" (a11w),
              [a21w] "r" (a21w),
              [a31w] "r" (a31w),
              [a02w] "r" (a02w),
              [a12w] "r" (a12w),
              [a22w] "r" (a22w),
              [a32w] "r" (a32w),
              [a03w] "r" (a03w),
              [a13w] "r" (a13w),
              [a23w] "r" (a23w),
              [a33w] "r" (a33w),
              [b00w] "vr" (b00w),
              [b10w] "vr" (b10w),
              [b20w] "vr" (b20w),
              [b30w] "vr" (b30w)
            : "vtype", "vl"
            // clang-format on
        );

        kk += preload_distance;
      }

      for (; kk < k; kk++) {
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "lb %[a00w], 0(%[a_addr0]) \n\t"
            "lb %[a10w], 0(%[a_addr1]) \n\t"
            "lb %[a20w], 0(%[a_addr2]) \n\t"
            "lb %[a30w], 0(%[a_addr3]) \n\t"

            "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
            "vle8.v %[b00], (%[b_addr0]) \n\t"
            "vwcvt.x.x.v %[b00w], %[b00] \n\t"

            "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
            "vwmacc.vx %[acc00], %[a00w], %[b00w] \n\t"
            "vwmacc.vx %[acc10], %[a10w], %[b00w] \n\t"
            "vwmacc.vx %[acc20], %[a20w], %[b00w] \n\t"
            "vwmacc.vx %[acc30], %[a30w], %[b00w] \n\t"
            : [a00w] "=&r" (a00w),
              [a10w] "=&r" (a10w),
              [a20w] "=&r" (a20w),
              [a30w] "=&r" (a30w),
              [b00] "=&vr" (b00),
              [b00w] "=&vr" (b00w),
              [acc00] "+&vr" (acc00),
              [acc10] "+&vr" (acc10),
              [acc20] "+&vr" (acc20),
              [acc30] "+vr" (acc30)
            : [jj_vl] "r" (jj_vl),
              [a_addr0] "r" (a + (ii + 0) * rsa + kk),
              [a_addr1] "r" (a + (ii + 1) * rsa + kk),
              [a_addr2] "r" (a + (ii + 2) * rsa + kk),
              [a_addr3] "r" (a + (ii + 3) * rsa + kk),
              [b_addr0] "r" (b + (kk + 0) * rsb + jj)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      }

      if (beta != 0) {
        int32_t *c_addr = c + (ii + 0) * rsc + jj;
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "vsetvli zero, %[jj_vl], e32, m4, ta, ma \n\t"

            "vle32.v %[c00], (%[c_addr]) \n\t"
            "vmul.vx %[c00], %[c00], %[beta] \n\t"
            "vmacc.vx %[c00], %[alpha], %[acc00] \n\t"
            "vse32.v %[c00], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vle32.v %[c10], (%[c_addr]) \n\t"
            "vmul.vx %[c10], %[c10], %[beta] \n\t"
            "vmacc.vx %[c10], %[alpha], %[acc10] \n\t"
            "vse32.v %[c10], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vle32.v %[c20], (%[c_addr]) \n\t"
            "vmul.vx %[c20], %[c20], %[beta] \n\t"
            "vmacc.vx %[c20], %[alpha], %[acc20] \n\t"
            "vse32.v %[c20], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vle32.v %[c30], (%[c_addr]) \n\t"
            "vmul.vx %[c30], %[c30], %[beta] \n\t"
            "vmacc.vx %[c30], %[alpha], %[acc30] \n\t"
            "vse32.v %[c30], (%[c_addr]) \n\t"
            : [c00] "=&vr" (c00),
              [c10] "=&vr" (c10),
              [c20] "=&vr" (c20),
              [c30] "=&vr" (c30),
              [c_addr] "+&r" (c_addr)
            : [jj_vl] "r" (jj_vl),
              [acc00] "vr" (acc00),
              [acc10] "vr" (acc10),
              [acc20] "vr" (acc20),
              [acc30] "vr" (acc30),
              [alpha] "r" (alpha),
              [beta] "r" (beta),
              [c_inc] "r" (sizeof(int32_t) * rsc)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      } else { // beta == 0
        int32_t *c_addr = c + (ii + 0) * rsc + jj;
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "vsetvli zero, %[jj_vl], e32, m4, ta, ma \n\t"

            "vmul.vx %[acc00], %[acc00], %[alpha] \n\t"
            "vse32.v %[acc00], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vmul.vx %[acc10], %[acc10], %[alpha] \n\t"
            "vse32.v %[acc10], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vmul.vx %[acc20], %[acc20], %[alpha] \n\t"
            "vse32.v %[acc20], (%[c_addr]) \n\t"
            "add %[c_addr], %[c_addr], %[c_inc] \n\t"

            "vmul.vx %[acc30], %[acc30], %[alpha] \n\t"
            "vse32.v %[acc30], (%[c_addr]) \n\t"
            : [acc00] "+&vr" (acc00),
              [acc10] "+&vr" (acc10),
              [acc20] "+&vr" (acc20),
              [acc30] "+&vr" (acc30),
              [c_addr] "+&r" (c_addr)
            : [jj_vl] "r" (jj_vl),
              [alpha] "r" (alpha),
              [c_inc] "r" (sizeof(int32_t) * rsc)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      }
    }
  }

  for (; ii < m; ii++) {
    for (jj = 0; jj < n; jj += jj_vl) {
      jj_vl = __riscv_vsetvl_e8m1(n - jj);

      __asm__ volatile(
          // clang-format off
          "\n\t"
          "lb %[a00w], 0(%[a_addr0]) \n\t"

          "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
          "vle8.v %[b00], (%[b_addr0]) \n\t"
          "vwcvt.x.x.v %[b00w], %[b00] \n\t"

          "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
          "vwmul.vx %[acc00], %[b00w], %[a00w] \n\t"
          : [a00w] "=&r" (a00w),
            [b00] "=&vr" (b00),
            [b00w] "=&vr" (b00w),
            [acc00] "=vr" (acc00)
          : [jj_vl] "r" (jj_vl),
            [a_addr0] "r" (a + ii * rsa),
            [b_addr0] "r" (b + jj)
          : "vtype", "vl", "memory"
          // clang-format on
      );

      for (kk = 1; kk < k; kk++) {
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "lb %[a00w], 0(%[a_addr0]) \n\t"

            "vsetvli zero, %[jj_vl], e8, m1, ta, ma \n\t"
            "vle8.v %[b00], (%[b_addr0]) \n\t"
            "vwcvt.x.x.v %[b00w], %[b00] \n\t"

            "vsetvli zero, %[jj_vl], e16, m2, ta, ma \n\t"
            "vwmacc.vx %[acc00], %[a00w], %[b00w] \n\t"
            : [a00w] "=&r" (a00w),
              [b00] "=&vr" (b00),
              [b00w] "=&vr" (b00w),
              [acc00] "+vr" (acc00)
            : [jj_vl] "r" (jj_vl),
              [a_addr0] "r" (a + ii * rsa + kk),
              [b_addr0] "r" (b + kk * rsb + jj)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      }

      if (beta != 0) {
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "vsetvli zero, %[jj_vl], e32, m4, ta, ma \n\t"
            "vle32.v %[c00], (%[c_addr]) \n\t"
            "vmul.vx %[c00], %[c00], %[beta] \n\t"
            "vmacc.vx %[c00], %[alpha], %[acc00] \n\t"
            "vse32.v %[c00], (%[c_addr]) \n\t"
            : [c00] "=&vr" (c00)
            : [jj_vl] "r" (jj_vl),
              [acc00] "vr" (acc00),
              [alpha] "r" (alpha),
              [beta] "r" (beta),
              [c_addr] "r" (c + ii * rsc + jj)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      } else { // beta == 0
        __asm__ volatile(
            // clang-format off
            "\n\t"
            "vsetvli zero, %[jj_vl], e32, m4, ta, ma \n\t"
            "vmul.vx %[acc00], %[acc00], %[alpha] \n\t"
            "vse32.v %[acc00], (%[c_addr]) \n\t"
            : [acc00] "=&vr" (acc00)
            : [jj_vl] "r" (jj_vl),
              [alpha] "r" (alpha),
              [c_addr] "r" (c + ii * rsc + jj)
            : "vtype", "vl", "memory"
            // clang-format on
        );
      }
    }
  }
}

SKL_FUNC void skl_gemm_i8_i8_i32_zve32x_x390(size_t m, size_t n, size_t k,
                                             int32_t alpha, const int8_t *a,
                                             size_t rsa, const int8_t *b,
                                             size_t rsb, int32_t beta,
                                             int32_t *c, size_t rsc) {
  skl_gemm_4xm4x4_i8_i8_i32_zve32x_x390(m, n, k, alpha, a, rsa, b, rsb, beta, c,
                                        rsc);
}

#undef NTL_P1
