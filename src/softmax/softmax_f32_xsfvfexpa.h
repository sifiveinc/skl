// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#pragma once

#include <stddef.h>

#if !defined(__riscv_xsfvfexpa)
#error This file requires the Xsfvfexpa extension
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/**
 * @brief F32 softmax function accelerated with Xsfvfexpa.
 *
 * @param y - Array of output elements.
 * @param x - Array of input elements.
 * @param beta - Scaling factor for exponential function arguments.
 * @param n - Number of elements to process.
 *
 * Computes the softmax function equivalent to calling:
 * ```
 * skl_softmax_f32_ref(y, x, beta, n);
 * ```
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the e^x part of softmax.
 */
void skl_softmax_f32_xsfvfexpa(float *y, const float *x, float beta, size_t n);

/**
 * @brief F32 Reduce Maximum.
 *
 * @param x - Array of input elements
 * @param n - Number of elements to process
 * @returns The maximum value in x
 *
 * Finds and returns the scalar maximum value of the x array.
 */
float skl_softmax_redmax_f32_xsfvfexpa(const float *x, size_t n);

/**
 * @brief F32 Exponentials and their Sum
 *
 * @param E - Array of output exponentials
 * @param x - Array of input elements
 * @param beta - exponential function argument scaling factor
 * @param B - Exponential function argument bias
 * @param n - Number of elements to process
 * @returns The sum of exponentials
 *
 * Calculate `exp(beta * (x[i] - B))`.  Keep and return a sum of
 * those exponentials.  If E is not NULL, then store those
 * exponentials to it (i.e. if only the sum of exponentials is
 * desired, pass NULL for E).
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the exponentials.
 */
float skl_softmax_expsum_f32_xsfvfexpa(float *E, const float *x, float beta,
                                       float B, size_t n);

/**
 * @brief F32 Reduce Maximum and Sum Exponentials
 *
 * @param B - Pointer to output array maximum
 * @param x - Array of input elements
 * @param beta - exponential function argument scaling factor
 * @param n - Number of elements to process
 * @returns The sum of exponentials
 *
 * Stores to B the maximum value in x.  Returns the sum of `exp(beta *
 * (x[i] - B))`.  This function makes a single pass over the input x.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the exponentials.
 */
float skl_softmax_redmaxsumexp_f32_xsfvfexpa(float *B, const float *x,
                                             float beta, size_t n);

/**
 * @brief F32 Divide by constant
 *
 * @param y - Array of output elements
 * @param x - Array of input elements
 * @param c - Scalar divisor
 * @param n - Number of elements to process
 *
 * This function computes `y[i] = x[i] / c`.  It uses a
 * multiplication-by-reciprocal strategy.
 */
void skl_softmax_divc_f32_xsfvfexpa(float *y, const float *x, float c,
                                    size_t n);

/**
 * @brief F32 Scaled Exponentials
 *
 * @param y - Array of output elements
 * @param x - Array of input elements
 * @param beta - exponential function argument scaling factor
 * @param B - exponential function argument bias
 * @param c - Scalar divisor, typically the sum of exponentials
 * @param n - Number of elements to process
 *
 * This function computes `y[i] = exp(beta * (x[i] - B)) / c`.
 * It uses a multiplication-by-reciprocal strategy for division.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the exponential.
 */
void skl_softmax_expdiv_f32_xsfvfexpa(float *y, const float *x, float beta,
                                      float B, float c, size_t n);

/**
 * @brief F32 2D stable softmax, reducing rows.
 *
 * @param O - Pointer to output matrix
 * @param rso - Row stride of O (stride between rows) in elements
 * @param A - Pointer to input matrix
 * @param rsa - Row stride of A (stride between rows) in elements
 * @param beta - Scaling factor for exponential function arguments
 * @param m - Number of rows in O and A
 * @param n - Number of columns in O and A
 *
 * Both O and A are unit-stride row-major matrices.
 *
 * Computes row-wise softmax equivalent to:
 * ```
 * for (i = 0; i < m; i++)
 *   skl_softmax_f32_ref(s + i * rss, a + i * rsa, beta, n);
 * ```
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the e^x part of softmax.
 *
 * @note Input A and output O matrices may only overlap if O == A.
 */
void skl_softmax_f32r_xsfvfexpa(float *O, size_t rso, const float *A,
                                size_t rsa, float beta, size_t m, size_t n);

/**
 * @brief F32 2D Reduce Maximum
 *
 * @param B - Pointer to output array of row-wise maximum values
 * @param a - Pointer to input matrix A
 * @param rsa - Row stride of A (stride between rows) in elements.
 * @param beta - Scaling factor for exponential function arguments.
 * @param m - Number of rows in A, and size of array B
 * @param n - Number of columns in A.
 *
 * Finds and returns in B the scalar maximum value for each of M rows
 * in input matrix A.
 */
void skl_softmax_redmax_f32r_xsfvfexpa(float *B, const float *a, size_t rsa,
                                       size_t m, size_t n);

/**
 * @brief F32 2D Exponentials and their Sum
 *
 * @param E - Pointer to output matrix of exponential values
 * @param rse - Row stride of E (stride between rows) in elements
 * @param S - Pointer to output array of exponential sums
 * @param A - Pointer to input matrix A
 * @param rsa - Row stride of A (stride between rows) in elements
 * @param beta - exponential function argument scaling factor
 * @param B - Point to input array of row-wise exponential argument biases
 * @param bs - element stride of array B
 * @param m - Number of rows in A and E, and elements in S
 * @param n - Number of columns in A and E
 *
 * Computes `exp(beta * (A[i][j] - B[i]))` and stores row-wise sums to
 * `S`.  If E is not NULL, then store those exponentials to it.
 *
 * The B array must have size at least `1 + bs*(m-1)`.  Typically `bs
 * == 1`, so B has size `m`, but a constant bias can be provided by
 * passing as B a pointer to a scalar value and `bs == 0`.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the exponentials.
 */
void skl_softmax_expsum_f32r_xsfvfexpa(float *E, size_t rse, float *S,
                                       const float *A, size_t rsa, float beta,
                                       const float *B, size_t bs, size_t m,
                                       size_t n);

/**
 * @brief F32 2D Row-wise Reduce Maximums and Sum Exponential
 *
 * @param B - Pointer to output array of row maximums
 * @param S - Pointer to output array of exponential sums
 * @param A - Pointer to input matrix A
 * @param rsa - Row stride of A (stride between rows) in elements
 * @param beta - exponential function argument scaling factor
 * @param m - Number of rows in A and E, and elements in S
 * @param n - Number of columns in A and E
 *
 * Stores to B the row-wise maximum values in A.  Stores to S the
 * row-wise sum of exponentials `exp(beta * A[i][j] - B[i])`.  This
 * function makes a single pass over the input matrix A.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the e^x part.
 */
void skl_softmax_redmaxsumexp_f32r_xsfvfexpa(float *B, float *S, const float *A,
                                             size_t rsa, float beta, size_t m,
                                             size_t n);

/**
 * @brief F32 2D row-wise divide by constant
 *
 * @param Y - Pointer to output matrix
 * @param rsy - Row stride of Y (stride between rows) in elements
 * @param E - Pointer to input matrix
 * @param rse - Row stride of E (stride between rows) in elements
 * @param S - Pointer to array of row divisors
 * @param m - Number of rows in E and Y, and elements in S
 * @param n - Number of columns in E and Y
 *
 * This function computes `Y[i][j] = E[i][j] / S[i]`.  It uses a
 * multiplication-by-reciprocal strategy.
 */
void skl_softmax_divc_f32r_xsfvfexpa(float *Y, size_t rsy, const float *E,
                                     size_t rse, const float *S, size_t m,
                                     size_t n);

/**
 * @brief F32 2D Scaled Exponentials
 *
 * @param Y - Pointer to output matrix
 * @param rsy - Row stride of Y (stride between rows) in elements
 * @param A - Pointer to input matrix
 * @param rsa - Row stride of A (stride between rows) in elements
 * @param beta - exponential function argument scaling factor
 * @param B - Point to input array of row-wise exponential argument biases
 * @param bs - element stride of array B
 * @param S - Pointer to array of row divisors
 * @param m - Number of rows in E and Y, and elements in S
 * @param n - Number of columns in E and Y
 *
 * This function computes `Y[i][j] = exp(beta * (A[i][j] - B[i])) /
 * S[i]`.  It may choose to use either a multiplication-by-reciprocal
 * approach or a logarithmic approach for division by S, depending on
 * the sizes of the matrices.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the exponential.
 */
void skl_softmax_expdiv_f32r_xsfvfexpa(float *Y, size_t rsy, const float *A,
                                       size_t rsa, float beta, const float *B,
                                       size_t bs, const float *S, size_t m,
                                       size_t n);

/**
 * @brief F32 Softmax Summation Rebias
 *
 * @param E - Output array of exponential terms
 * @param S - Input/output array of prior summations
 * @param s - Array of current summations
 * @param b0 - Array of prior biases
 * @param b1 - Array of current biases
 * @param beta - Exponential function argument scaling factor
 * @param n - Number of elements
 *
 * Accumulate into the partial sum S, calculated using the bias b0,
 * the new sum s, calculated with the bias b1.  The stored sums have
 * inherent bias b1.  If `E` is non-null, then intermediate
 * exponential terms `exp(beta * (b0[i] - b1[i]))` are stored there.
 *
 * Exploits the SiFive vector floating-point exponential approximation
 * instruction to compute the e^x part of the rebias.
 */
void skl_softmax_rebias_f32r_xsfvfexpa(float *E, float *S, const float *s,
                                       const float *b0, const float *b1,
                                       float beta, size_t b);

#if defined(__cplusplus)
} // extern "C"
#endif
