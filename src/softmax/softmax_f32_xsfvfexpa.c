// Copyright (c) 2025-2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_xsfvfexpa)
#error This file requires the Xsfvfexpa extension
#endif

#include "skl-common.h"
#include <riscv_vector.h>
#include <sifive_vector.h>
#include <stddef.h>

SKL_FUNC float skl_softmax_redmax_f32_xsfvfexpa(const float *src, size_t n) {
  if (n == 0)
    return __builtin_nanf("");
  if (n == 1)
    return src[0];

  size_t vl = __riscv_vsetvl_e32m8(n);
  vfloat32m8_t vmax = __riscv_vle32_v_f32m8(src, vl);
  for (size_t i = vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vx = __riscv_vle32_v_f32m8(src + i, vl);
    vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, vx, vl);
  }
  vfloat32m1_t vfirst = __riscv_vlmul_trunc_v_f32m8_f32m1(vmax);
  vfirst = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vfirst, n);
  return __riscv_vfmv_f_s_f32m1_f32(vfirst);
}

SKL_FUNC_PRIVATE vfloat32m4_t
skl_softmax_vfexp_v_f32m4_xsfvfexpa(vfloat32m4_t vx, size_t vl) {
  /* Clamp inputs: */
  const float xmin = -0x1.6018dep6f;
  vx = __riscv_vfmax_vf_f32m4(vx, xmin, vl);
  /* Range reduction: */
  const float R = 0x1.715476p0f;  // 1/log(2)
  const float Q = 0x1.003f80p17f; // 2^(24-6-1) + B
  const float C = 0x1.62e43p-1f;  // log(2)
  vfloat32m4_t vQ = __riscv_vfmv_v_f_f32m4(Q, vl);
  vfloat32m4_t vv = __riscv_vfmacc_vf_f32m4(vQ, R, vx, vl);
  vfloat32m4_t vz = __riscv_vfsub_vf_f32m4(vv, Q, vl);
  vfloat32m4_t vs = __riscv_vfnmsac_vf_f32m4(vx, C, vz, vl);
  /* Approximate exp(s): */
  const float c2 = 0x1.ff2a6p-2f;
  vfloat32m4_t vp = __riscv_vfmul_vf_f32m4(vs, c2, vl);
  vp = __riscv_vfmadd_vv_f32m4(vp, vs, vs, vl);
  /* Reconstruction */
  vfloat32m4_t vf = __riscv_sf_vfexpa_v_f32m4(vv, vl);
  return __riscv_vfmadd_vv_f32m4(vp, vf, vf, vl); /* exp(vx) */
}

SKL_FUNC_PRIVATE vfloat32m4_t skl_softmax_vfexp_vv_f32m4_xsfvfexpa(
    vfloat32m4_t vx, float beta, vfloat32m4_t vb, size_t vl) {
  vx = __riscv_vfsub_vv_f32m4(vx, vb, vl);
  if (beta != 1.0f)
    vx = __riscv_vfmul_vf_f32m4(vx, beta, vl);
  return skl_softmax_vfexp_v_f32m4_xsfvfexpa(vx, vl);
}

SKL_FUNC_PRIVATE vfloat32m4_t skl_softmax_vfexp_vf_f32m4_xsfvfexpa(
    vfloat32m4_t vx, float beta, float bias, size_t vl) {
  vx = __riscv_vfsub_vf_f32m4(vx, bias, vl);
  if (beta != 1.0f)
    vx = __riscv_vfmul_vf_f32m4(vx, beta, vl);
  return skl_softmax_vfexp_v_f32m4_xsfvfexpa(vx, vl);
}

SKL_FUNC_PRIVATE vfloat32m8_t skl_softmax_vfexp_vf_f32m8_xsfvfexpa(
    vfloat32m8_t vx, float beta, float bias, size_t vl) {
  vx = __riscv_vfsub_vf_f32m8(vx, bias, vl);
  if (beta != 1.0f)
    vx = __riscv_vfmul_vf_f32m8(vx, beta, vl);

  /* Clamp inputs: */
  const float xmin = -0x1.6018dep6f;
  vx = __riscv_vfmax_vf_f32m8(vx, xmin, vl);
  /* Range reduction: */
  const float R = 0x1.715476p0f;  // 1/log(2)
  const float Q = 0x1.003f80p17f; // 2^(24-6-1) + B
  const float C = 0x1.62e43p-1f;  // log(2)
  vfloat32m8_t vQ = __riscv_vfmv_v_f_f32m8(Q, vl);
  vfloat32m8_t vv = __riscv_vfmacc_vf_f32m8(vQ, R, vx, vl);
  vfloat32m8_t vz = __riscv_vfsub_vf_f32m8(vv, Q, vl);
  vfloat32m8_t vs = __riscv_vfnmsac_vf_f32m8(vx, C, vz, vl);
  /* Approximate exp(s): */
  const float c2 = 0x1.ff2a6p-2f;
  vfloat32m8_t vp = __riscv_vfmul_vf_f32m8(vs, c2, vl);
  vp = __riscv_vfmadd_vv_f32m8(vp, vs, vs, vl);
  /* Reconstruction */
  vfloat32m8_t vf = __riscv_sf_vfexpa_v_f32m8(vv, vl);
  return __riscv_vfmadd_vv_f32m8(vp, vf, vf, vl); /* exp(vx) */
}

SKL_FUNC float skl_softmax_expsum_f32_xsfvfexpa(float *E, const float *src,
                                                float beta, float bias,
                                                size_t n) {
  if (n == 0)
    return 0.0f;

  size_t vl;
  vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, n);
  for (size_t i = 0; i < n; i += vl) {
    /* Calculate exp(beta * (x - bias)) */
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vx = __riscv_vle32_v_f32m8(src + i, vl);
    vfloat32m8_t vy = skl_softmax_vfexp_vf_f32m8_xsfvfexpa(vx, beta, bias, vl);
    /* Accumulate and (optionally) Store */
    vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, vy, vl);
    if (E)
      __riscv_vse32_v_f32m8(E + i, vy, vl);
  }
  vfloat32m1_t ssum = __riscv_vfmv_s_f_f32m1(0.0f, n);
  ssum = __riscv_vfredusum_vs_f32m8_f32m1(vsum, ssum, n);
  return __riscv_vfmv_f_s_f32m1_f32(ssum);
}

SKL_FUNC float skl_softmax_redmaxsumexp_f32_xsfvfexpa(float *B,
                                                      const float *src,
                                                      float beta, size_t n) {
  if (n == 0) {
    *B = __builtin_nanf("");
    return 0.0f;
  }

  size_t vl = __riscv_vsetvl_e32m4(n);
  vfloat32m4_t vmax = __riscv_vle32_v_f32m4(src, vl);
  vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(1.0f, vl);

  for (size_t i = vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(src + i, vl);
    vfloat32m4_t vm = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, vx, vl);
    /* Compute correction and exponentials */
    vfloat32m4_t vc = skl_softmax_vfexp_vv_f32m4_xsfvfexpa(vmax, beta, vm, vl);
    vfloat32m4_t ve = skl_softmax_vfexp_vv_f32m4_xsfvfexpa(vx, beta, vm, vl);
    /* Rebias and Accumulate */
    vsum = __riscv_vfmadd_vv_f32m4_tu(vsum, vc, ve, vl);
    vmax = vm;
  }

  /* Reduce maximum */
  vfloat32m1_t vf = __riscv_vlmul_trunc_v_f32m4_f32m1(vmax);
  vf = __riscv_vfredmax_vs_f32m4_f32m1(vmax, vf, n);
  *B = __riscv_vfmv_f_s_f32m1_f32(vf); /* global maximum */

  /* Rebias partial sums */
  vfloat32m4_t vc = skl_softmax_vfexp_vf_f32m4_xsfvfexpa(vmax, beta, *B, n);
  vsum = __riscv_vfmul_vv_f32m4(vsum, vc, n);

  /* Reduce corrected sums */
  vf = __riscv_vfmv_s_f_f32m1(0.0f, n);
  vf = __riscv_vfredusum_vs_f32m4_f32m1(vsum, vf, n);
  return __riscv_vfmv_f_s_f32m1_f32(vf); /* global sum */
}

SKL_FUNC void skl_softmax_expdiv_f32_xsfvfexpa(float *E, const float *src,
                                               float beta, float bias, float c,
                                               size_t n) {
  size_t vl;
  float recip = 1.0f / c;
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vx = __riscv_vle32_v_f32m8(src + i, vl);
    vfloat32m8_t vy = skl_softmax_vfexp_vf_f32m8_xsfvfexpa(vx, beta, bias, vl);
    vy = __riscv_vfmul_vf_f32m8(vy, recip, vl);
    __riscv_vse32_v_f32m8(E + i, vy, vl);
  }
}

SKL_FUNC void skl_softmax_divc_f32_xsfvfexpa(float *E, const float *src,
                                             float c, size_t n) {
  size_t vl;
  float recip = 1.0f / c;
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vx = __riscv_vle32_v_f32m8(src + i, vl);
    vx = __riscv_vfmul_vf_f32m8(vx, recip, vl);
    __riscv_vse32_v_f32m8(E + i, vx, vl);
  }
}

SKL_FUNC void skl_softmax_f32_xsfvfexpa(float *dst, const float *src,
                                        const float beta, const size_t n) {
  float max = skl_softmax_redmax_f32_xsfvfexpa(src, n);
  float sum = skl_softmax_expsum_f32_xsfvfexpa(dst, src, beta, max, n);
  skl_softmax_divc_f32_xsfvfexpa(dst, dst, sum, n);
}

SKL_FUNC void skl_softmax_redmax_f32r_xsfvfexpa(float *B, const float *a,
                                                size_t rsa, size_t m,
                                                size_t n) {
  for (size_t i = 0; i < m; ++i) {
    B[i] = skl_softmax_redmax_f32_xsfvfexpa(a + i * rsa, n);
  }
}

SKL_FUNC void skl_softmax_expsum_f32r_xsfvfexpa(float *E, size_t rse, float *S,
                                                const float *a, size_t rsa,
                                                float beta, const float *B,
                                                size_t bs, size_t m, size_t n) {
  for (size_t i = 0; i < m; ++i) {
    S[i] = skl_softmax_expsum_f32_xsfvfexpa(E + i * rse, a + i * rsa, beta,
                                            *(B + i * bs), n);
  }
}

SKL_FUNC void skl_softmax_redmaxsumexp_f32r_xsfvfexpa(float *B, float *S,
                                                      const float *a,
                                                      size_t rsa, float beta,
                                                      size_t m, size_t n) {
  for (size_t i = 0; i < m; ++i) {
    S[i] = skl_softmax_redmaxsumexp_f32_xsfvfexpa(B + i, a + i * rsa, beta, n);
  }
}

SKL_FUNC void skl_softmax_divc_f32r_xsfvfexpa(float *Y, size_t rsy,
                                              const float *E, size_t rse,
                                              const float *S, size_t m,
                                              size_t n) {
  for (size_t i = 0; i < m; ++i) {
    skl_softmax_divc_f32_xsfvfexpa(Y + i * rsy, E + i * rse, S[i], n);
  }
}

SKL_FUNC void skl_softmax_expdiv_f32r_xsfvfexpa(float *Y, size_t rsy,
                                                const float *A, size_t rsa,
                                                float beta, const float *B,
                                                size_t bs, const float *S,
                                                size_t m, size_t n) {
  for (size_t i = 0; i < m; ++i) {
    skl_softmax_expdiv_f32_xsfvfexpa(Y + i * rsy, A + i * rsa, beta,
                                     *(B + i * bs), S[i], n);
  }
}

SKL_FUNC void skl_softmax_rebias_f32r_xsfvfexpa(float *E, float *S,
                                                const float *s, const float *b0,
                                                const float *b1, float beta,
                                                size_t n) {
  size_t vl;
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m4(n - i);
    vfloat32m4_t vb0 = __riscv_vle32_v_f32m4(b0 + i, vl);
    vfloat32m4_t vb1 = __riscv_vle32_v_f32m4(b1 + i, vl);
    vfloat32m4_t vc = skl_softmax_vfexp_vv_f32m4_xsfvfexpa(vb0, beta, vb1, vl);
    vfloat32m4_t vS = __riscv_vle32_v_f32m4(S + i, vl);
    vfloat32m4_t vs = __riscv_vle32_v_f32m4(s + i, vl);
    vS = __riscv_vfmadd_vv_f32m4(vS, vc, vs, vl);
    __riscv_vse32_v_f32m4(S + i, vS, vl);
    if (E)
      __riscv_vse32_v_f32m4(E + i, vc, vl);
  }
}

SKL_FUNC void skl_softmax_f32r_xsfvfexpa(float *s, const size_t rss,
                                         const float *a, const size_t rsa,
                                         const float beta, const size_t m,
                                         const size_t n) {
  for (size_t i = 0; i < m; ++i) {
    skl_softmax_f32_xsfvfexpa(s + i * rss, a + i * rsa, beta, n);
  }
}
