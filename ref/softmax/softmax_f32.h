// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include <stddef.h>

#if defined(__cplusplus)
extern "C" {
#endif

/** @file softmax_f32.h
 *
 * Reference functions for F32 Softmax functions.
 *
 * @note Functions here are for API documentation purposes only, and
 * should not be used for performance applications.
 */

/**
 * @brief Reference 1D unit-strided stable softmax.
 *
 * @param pDst - Array of output elements.
 * @param pSrc - Array of input elements.
 * @param beta - Scaling factor for exponential function arguments.
 * @param n - Number of elements to process.
 *
 * Computes the softmax function as defined by the following algorithm:
 * ```
 *    x_max  := max(x_i for i < n)
 *    x_i    := e^(beta * (x_i - x_max))
 *    x_sum  := sum(x_i)
 *    x_i    := x_i / x_sum
 * ```
 */
void skl_softmax_f32_ref(float *pDst, const float *pSrc, float beta, size_t n);

float skl_softmax_redmax_f32_ref(const float *src, size_t n);

float skl_softmax_expsum_f32_ref(float *E, const float *src, float beta,
                                 float bias, size_t n);

float skl_softmax_redmaxsumexp_f32_ref(float *B, const float *src, float beta,
                                       size_t n);

void skl_softmax_divc_f32_ref(float *y, const float *E, float c, size_t n);

void skl_softmax_expdiv_f32_ref(float *y, const float *x, float beta,
                                float bias, float c, size_t n);

/**
 * @brief Reference 2D stable softmax, reducing rows.
 *
 * @param s - Pointer to output matrix S.
 * @param rss - Row stride of S (stride between rows) in elements.
 * @param a - Pointer to input matrix A.
 * @param rsa - Row stride of A (stride between rows) in elements.
 * @param beta - Scaling factor for exponential function arguments.
 * @param m - Number of rows in S and A.
 * @param n - Number of columns in S and A.
 *
 * Both S and A are unit-stride row-major matrices.
 *
 * @note Input A and output S matrices may only overlap if S == A.
 */
void skl_softmax_f32r_ref(float *s, size_t rss, const float *a, size_t rsa,
                          float beta, size_t m, size_t n);

void skl_softmax_redmax_f32r_ref(float *B, const float *a, size_t rsa, size_t m,
                                 size_t n);

void skl_softmax_expsum_f32r_ref(float *E, size_t rse, float *S,
                                 const float *a, size_t rsa, float beta,
                                 const float *B, size_t bs, size_t m, size_t n);

void skl_softmax_redmaxsumexp_f32r_ref(float *B, float *S, const float *a,
                                       size_t rsa, float beta, size_t m,
                                       size_t n);

void skl_softmax_divc_f32r_zve32f(float *Y, size_t rsy, const float *E,
                                  size_t rse, const float *S, size_t m,
                                  size_t n);

void skl_softmax_expdiv_f32r_ref(float *Y, size_t rsy, const float *A,
                                 size_t rsa, float beta, const float *B,
                                 size_t bs, const float *S, size_t m, size_t n);

void skl_softmax_rebias_f32r_ref(float *E, float *S, const float *s,
                                 const float *b0, const float *b1, float beta,
                                 size_t b);

#if defined(__cplusplus)
} // extern "C"
#endif
