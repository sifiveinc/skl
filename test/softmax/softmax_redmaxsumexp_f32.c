// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "softmax/softmax_redmaxsumexp_f32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <math.h>
#include <stdlib.h>

void softmax_f32_init(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;

  // Set default row strides, if necessary
  if (h->rsa == 0)
    h->rsa = h->n;
  if (h->rse == 0)
    h->rse = h->rsa;
  if (h->m == 0 || h->n == 0) {
    h->a.len = 0;
  } else {
    h->a.len = (h->m - 1) * h->rsa + h->n;
  }

  // Allocate and initialize input buffer
  SKL_TEST_BUF_CREATE(t, float, &h->a);
  // Allocate output buffers, avoiding malloc(0)
  if (h->m) {
    h->ctx.b = malloc(h->m * sizeof(float));
    h->ctx.s = malloc(h->m * sizeof(float));
  } else
    h->ctx.b = NULL, h->ctx.s = NULL;
}

typedef float (*skl_softmax_f32_t)(float *B, const float *a, float beta,
                                   const size_t n);

void softmax_f32_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32_t fn = (skl_softmax_f32_t)(h->func);
  h->ctx.s[0] = fn(h->ctx.b, h->a.data, h->beta, h->n);
}

typedef void (*skl_softmax_f32r_t)(float *B, float *S, const float *a,
                                   size_t rsa, float beta, size_t m, size_t n);

void softmax_f32r_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32r_t fn = (skl_softmax_f32r_t)(h->func);
  fn(h->ctx.b, h->ctx.s, h->a.data, h->rsa, h->beta, h->m, h->n);
}

/** Reference redmaxsumexp producing FP64 results for high accuracy */
static double redmaxsumexp_f32_f64(float *B, const float *in, float beta,
                                   size_t n) {
  // Two-pass implementation is fine for reference
  float max = NAN;
  for (size_t i = 0; i < n; i++)
    max = fmaxf(max, in[i]);
  double sum = 0;
  for (size_t i = 0; i < n; i++)
    sum += exp(beta * ((double)in[i] - max));
  *B = max;
  return sum;
}

static double relative_tolerance(double tol) { return tol / (1 + tol); }

void softmax_f32_verify(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;
  const size_t M = h->m, N = h->n;
  const float min = h->a.min, max = h->a.max;
  const float beta = h->beta;
  size_t errs = 0;

  for (size_t m = 0; m < M; m++) {
    // Calculate reference results
    float B;
    double S = redmaxsumexp_f32_f64(&B, h->a.data + m * h->rsa, beta, h->n);

    // Check for exact match of maximum
    if (!(isnan(h->ctx.b[m]) && isnan(B)) && (h->ctx.b[m] != B)) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR, "[%4zd] : %16.a != ref %a\n", m,
                   h->ctx.b[m], B);
      errs++;
    }

    // The expected summation error is what is typically expected of
    // an N-element summation (`N u`) but must also account for errors
    // in the exponentials themselves (c.f. softmax_expsum_f32.c).
    float s = h->ctx.s[m];
    double err = fabs(s - S) / S;
    SKL_TEST_LOG(t, SKL_TEST_LOG_DEBUG,
                 "[%4zd] : s = %16.6a, S = %a (%.2a rel err)\n", m, s, S, err);
    double u = 0x1p-24; // float round-off unit
    double tol = relative_tolerance(
        (4.5 * fmax(beta * fabsf(max - min), 1) + (double)N) * u);
    h->ctx.max_sum_err = (float)fmax(h->ctx.max_sum_err, err);
    if ((isnan(s) != isnan(S)) || err > tol) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "[%4zd] : sum %16.6a !~ ref %a (%.2a rel err > %.2a)\n", m,
                   s, S, err, tol);
      errs++;
    }
    if (errs >= 10)
      break;
  }
  t->status.verify_status = errs ? SKL_TEST_FAIL : SKL_TEST_PASS;
}

void softmax_f32_report(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;

#define INFO(fmt, ...) SKL_TEST_LOG(t, SKL_TEST_LOG_INFO, fmt, __VA_ARGS__)

  INFO("Function: %s\n", h->name);
  INFO("M: %zd, N: %zd\n", h->m, h->n);
  if (h->rse != h->n || h->rsa != h->n)
    INFO("RSE: %zd, RSA: %zd\n", h->rse, h->rsa);
  INFO("Beta: %g\n", h->beta);
  if (h->steps.verify != NULL) {
    INFO("Domain: [%g ; %g]\n", h->a.min, h->a.max);
    INFO("Max sum rel: %.3a\n", h->ctx.max_sum_err);
  } else {
    INFO("Cycles: %zd\n", t->counters.cycles);
    INFO("Instructions: %zd\n", t->counters.instret);
    INFO("Elements/Cycle: %f\n", (float)(h->m * h->n) / t->counters.cycles);
  }
#undef INFO
}

void softmax_f32_cleanup(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;

  // Free buffers
  SKL_TEST_BUF_FREE(t, &h->a);
  free(h->ctx.b);
  free(h->ctx.s);
}
