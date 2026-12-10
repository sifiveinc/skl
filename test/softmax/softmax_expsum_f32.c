// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "softmax/softmax_expsum_f32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <math.h>
#include <stdlib.h>

void softmax_f32_init(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;
  size_t elen = 0;

  // Set default row strides, if necessary
  if (h->rsa == 0)
    h->rsa = h->n;
  if (h->rse == 0)
    h->rse = h->rsa;
  if (h->m == 0 || h->n == 0) {
    h->a.len = 0;
  } else {
    h->a.len = (h->m - 1) * h->rsa + h->n;
    elen = (h->m - 1) * h->rse + h->n;
  }

  // Allocate and initialize input buffer
  SKL_TEST_BUF_CREATE(t, float, &h->a);
  // Allocate output buffers, avoiding malloc(0)
  h->ctx.e = elen ? malloc(elen * sizeof(float)) : NULL;
  h->ctx.s = h->m ? malloc(h->m * sizeof(float)) : NULL;
  // Allocate and calculate exponential bias
  h->ctx.bias = h->m ? malloc(h->m * sizeof(float)) : NULL;
  skl_softmax_redmax_f32r_ref(h->ctx.bias, h->a.data, h->n, h->m, h->n);

  if (h->steps.verify) {
    // Allocate reference buffers
    h->ctx.E = h->n ? malloc(h->n * sizeof(double)) : NULL;
  }
}

typedef float (*skl_softmax_f32_t)(float *E, const float *a, float beta,
                                   float bias, const size_t n);

void softmax_f32_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32_t fn = (skl_softmax_f32_t)(h->func);
  h->ctx.s[0] = fn(h->ctx.e, h->a.data, h->beta, h->ctx.bias[0], h->n);
}

typedef void (*skl_softmax_f32r_t)(float *E, size_t rse, float *S,
                                   const float *a, size_t rsa, float beta,
                                   const float *B, size_t bs, size_t m,
                                   size_t n);

void softmax_f32r_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32r_t fn = (skl_softmax_f32r_t)(h->func);
  fn(h->ctx.e, h->rse, h->ctx.s, h->a.data, h->rsa, h->beta, h->ctx.bias, 1,
     h->m, h->n);
}

/** Reference expsum producing FP64 results for high accuracy */
static double expsum_f32_f64(double *E, const float *in, float beta, float bias,
                             size_t n) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) {
    E[i] = exp(beta * ((double)in[i] - bias));
    sum += E[i];
  }
  return sum;
}

static double relative_tolerance(double tol) { return tol / (1 + tol); }

void softmax_f32_verify(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;
  const size_t M = h->m, N = h->n;
  const float min = h->a.min, max = h->a.max;
  const float beta = h->beta;
  size_t errs = 0;

  // Biasing and scaling introduces roughly `1.5 u` error to the
  // input, which is inflated to `1.5β(max-min)` when passed through
  // the exponential, which itself may have up to roughly `3 u` error.
  double u = 0x1p-24; // "unit round-off"
  double tol = relative_tolerance((4.5 * fmax(beta * fabsf(max - min), 1)) * u);

  for (size_t m = 0; m < M; m++) {
    // Calculate reference result
    double S = expsum_f32_f64(h->ctx.E, h->a.data + m * h->rsa, beta,
                              h->ctx.bias[m], h->n);

    // Check error of summation first.  The expected error is what is
    // typically expected of an N-element summation (`N u`) but must
    // also account for errors in the exponentials themselves.
    float s = h->ctx.s[m];
    double serr = fabs(s - S) / S;
    double stol = relative_tolerance(
        (4.5 * fmax(beta * fabsf(max - min), 1) + (double)N) * u);
    h->ctx.max_sum_err = (float)fmax(h->ctx.max_sum_err, serr);
    if (serr > stol) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                   "[%4zd] : sum %16.6a !~ ref %a (%.2a rel err > %.2a)\n", m,
                   s, S, serr, stol);
      errs++;
    }
    // Now check exponentials
    for (size_t n = 0; n < N; n++) {
      float inp = h->a.data[m * h->rsa + n];
      float val = h->ctx.e[m * h->rse + n];
      double ref = h->ctx.E[n];
      double err = 0;

      if (isnan(val) != isnan(ref)) {
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "[%4zd,%4zd : %-16.6a]: %16.6a != ref %a (NaN mismatch)\n",
                     m, n, inp, val, ref);
        h->ctx.max_exp_err = INFINITY;
        errs++;
      } else if (isnan(ref)) {
        continue; // both are NaN, no error
      } else if (ref > 0x1p-126) {
        err = fabs(val - ref); // absolute error
        err /= ref;            // relative error, ref always unsigned
        if (err > tol) {
          SKL_TEST_LOG(
              t, SKL_TEST_LOG_ERROR,
              "[%4zd,%4zd : %-16.6a]: %16.6a !~ ref %a (%.2a rel err > %.2a)\n",
              m, n, inp, val, ref, err, tol);
          errs++;
        }
        h->ctx.max_exp_err = (float)fmax(h->ctx.max_exp_err, err);
      } // else don't bother.  Many Softmax flush tiny results to
        // zero, and relative error is problematic in the tiny realm.
      if (errs >= 10)
        break;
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
    INFO("Max exp rel: %.3a\n", h->ctx.max_exp_err);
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
  free(h->ctx.e);
  free(h->ctx.s);
  free(h->ctx.bias);
  if (h->steps.verify) {
    free(h->ctx.E);
  }
}
