// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "skl-common.h"
#include <float.h>
#include <math.h>
#include <stddef.h>

SKL_FUNC void skl_softmax_f32_ref(float *dst, const float *src, float beta,
                                  size_t n) {
  if (n < 1) {
    return;
  }

  float max = src[0];
  for (size_t i = 1; i < n; i++) {
    max = fmaxf(src[i], max);
  }

  float sum = 0;
  for (size_t i = 0; i < n; i++) {
    dst[i] = expf(beta * (src[i] - max));
    sum += dst[i];
  }

  float recip_sum = 1.0f / sum;
  for (size_t i = 0; i < n; i++) {
    dst[i] *= recip_sum;
  }
}

SKL_FUNC float skl_softmax_redmax_f32_ref(const float *src, size_t n) {
  float max = NAN;
  for (size_t i = 0; i < n; i++)
    max = fmaxf(src[i], max);
  return max;
}

SKL_FUNC float skl_softmax_expsum_f32_ref(float *E, const float *src,
                                          float beta, float bias, size_t n) {
  float sum = 0;
  for (size_t i = 0; i < n; i++) {
    float e = expf(beta * (src[i] - bias));
    sum += e;
    if (E)
      E[i] = e;
  }
  return sum;
}

SKL_FUNC float skl_softmax_redmaxsumexp_f32_ref(float *B, const float *src,
                                                float beta, size_t n) {
  *B = skl_softmax_redmax_f32_ref(src, n), sum = 0;
  return skl_softmax_expsum_f32_ref(NULL, src, beta, *B, n);
}

SKL_FUNC void skl_softmax_divc_f32_ref(float *dst, const float *src, float c,
                                       size_t n) {
  for (size_t i = 0; i < n; i++)
    dst[i] = src[i] / c;
}

SKL_FUNC void skl_softmax_expdiv_f32_ref(float *dst, const float *src,
                                         float beta, float bias, float c,
                                         size_t n) {
  skl_softmax_expsum_f32_ref(dst, src, beta, bias, n); /* Ignore return value */
  skl_softmax_divc_f32_ref(dst, dst, c, n);
}

SKL_FUNC void skl_softmax_f32r_ref(float *s, const size_t rss, const float *a,
                                   const size_t rsa, const float beta,
                                   const size_t m, const size_t n) {
  for (size_t i = 0; i < m; ++i) {
    skl_softmax_f32_ref(s + i * rss, a + i * rsa, beta, n);
  }
}

SKL_FUNC void skl_softmax_redmax_f32r_ref(float *B, const float *a, size_t rsa,
                                          size_t m, size_t n) {
  for (size_t i = 0; i < m; ++i)
    B[i] = skl_softmax_redmax_f32_ref(a + i * rsa, n);
}

SKL_FUNC void skl_softmax_expsum_f32r_ref(float *E, size_t rse, float *S,
                                          const float *a, size_t rsa,
                                          float beta, const float *B, size_t bs,
                                          size_t m, size_t n) {
  for (size_t i = 0; i < m; i++)
    S[i] = skl_softmax_expsum_f32_ref(E + i * rse, a + i * rsa, beta,
                                      *(B + i * bs), n);
}

SKL_FUNC void skl_softmax_redmaxsumexp_f32r_ref(float *B, float *S,
                                                const float *a, size_t rsa,
                                                float beta, size_t m,
                                                size_t n) {
  for (size_t i = 0; i < m; i++)
    S[i] = skl_softmax_redmaxsumexp_f32_ref(B + i, a + i * rsa, beta, n);
}

void skl_softmax_divc_f32r_ref(float *Y, size_t rsy, const float *E, size_t rse,
                               const float *S, size_t m, size_t n) {
  for (size_t i = 0; i < m; i++)
    skl_softmax_divc_f32_ref(Y + i * rsy, E + i * rse, S[i], n);
}

SKL_FUNC void skl_softmax_expdiv_f32r_ref(float *Y, size_t rsy, const float *A,
                                          size_t rsa, float beta,
                                          const float *B, size_t bs,
                                          const float *S, size_t m, size_t n) {
  for (size_t i = 0; i < m; i++)
    skl_softmax_expdiv_f32_ref(E + i * rse, A + i * rsa, beta, *(B + i * bs),
                               S[i], n);
}

SKL_FUNC void skl_softmax_rebias_f32r_ref(float *E, float *S, const float *s,
                                          const float *b0, const float *b1,
                                          float beta, size_t n) {
  for (size_t i = 0; i < n; i++) {
    float e = expf(beta * (b0[i] - b1[i]));
    S[i] = fmaf(S[i], e, s[i]);
    if (E)
      E[i] = e;
  }
