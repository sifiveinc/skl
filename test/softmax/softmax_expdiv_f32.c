// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "softmax/softmax_expdiv_f32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <math.h>
#include <stdlib.h>

void softmax_f32_init(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;
  size_t ylen = 0;

  // Set default row strides, if necessary
  if (h->rsa == 0)
    h->rsa = h->n;
  if (h->rsy == 0)
    h->rsy = h->rsa;
  if (h->m == 0 || h->n == 0) {
    h->a.len = 0;
  } else {
    h->a.len = (h->m - 1) * h->rsa + h->n;
    ylen = (h->m - 1) * h->rsy + h->n;
  }

  // Allocate and initialize input buffer
  SKL_TEST_BUF_CREATE(t, float, &h->a);
  // Allocate buffers, avoiding malloc(0)
  h->ctx.y = ylen ? malloc(ylen * sizeof(float)) : NULL;
  // Allocate exponential bias
  h->ctx.bias = h->m ? malloc(h->m * sizeof(float)) : NULL;
  /* Allocate exponential sums */
  h->ctx.s = h->m ? malloc(h->m * sizeof(float)) : NULL;

  if (h->steps.verify) {
    // Allocate reference buffer
    h->ctx.Y = h->n ? malloc(h->n * sizeof(double)) : NULL;
    // Calculate exponential bias
    skl_softmax_redmax_f32r_ref(h->ctx.bias, h->a.data, h->n, h->m, h->n);
    // Calculate exponential sums
    skl_softmax_expsum_f32r_ref(NULL, 0, h->ctx.s, h->a.data, h->rsa, h->beta,
                                h->ctx.bias, 1, h->m, h->n);
  }
}

typedef float (*skl_softmax_f32_t)(float *y, const float *a, float beta,
                                   float bias, float s, const size_t n);

void softmax_f32_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32_t fn = (skl_softmax_f32_t)(h->func);
  fn(h->ctx.y, h->a.data, h->beta, h->ctx.bias[0], h->ctx.s[0], h->n);
}

typedef void (*skl_softmax_f32r_t)(float *Y, size_t rsy, const float *A,
                                   size_t rsa, float beta, const float *B,
                                   size_t bs, const float *S, size_t m,
                                   size_t n);

void softmax_f32r_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32r_t fn = (skl_softmax_f32r_t)(h->func);
  fn(h->ctx.y, h->rsy, h->a.data, h->rsa, h->beta, h->ctx.bias, 1, h->ctx.s,
     h->m, h->n);
}

/** Reference expdiv producing FP64 results for high accuracy */
static void expdiv_f32_f64(double *y, const float *in, float beta, float bias,
                           float s, size_t n) {
  for (size_t i = 0; i < n; i++)
    y[i] = exp(beta * ((double)in[i] - bias)) / s;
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
    expdiv_f32_f64(h->ctx.Y, h->a.data + m * h->rsa, beta, h->ctx.bias[m],
                   h->ctx.s[m], h->n);

    // Now check exponentials
    for (size_t n = 0; n < N; n++) {
      float inp = h->a.data[m * h->rsa + n];
      float val = h->ctx.y[m * h->rsy + n];
      double ref = h->ctx.Y[n];
      double err = 0;

      if (isnan(val) != isnan(ref)) {
        SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR,
                     "[%4zd,%4zd : %-16.6a]: %16.6a != ref %a (NaN mismatch)\n",
                     m, n, inp, val, ref);
        h->ctx.max_err = INFINITY;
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
        h->ctx.max_err = (float)fmax(h->ctx.max_err, err);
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
  if (h->rsy != h->n || h->rsa != h->n)
    INFO("RSY: %zd, RSA: %zd\n", h->rsy, h->rsa);
  INFO("Beta: %g\n", h->beta);
  if (h->steps.verify != NULL) {
    INFO("Domain: [%g ; %g]\n", h->a.min, h->a.max);
    INFO("Max rel: %.3a\n", h->ctx.max_err);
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
  free(h->ctx.y);
  free(h->ctx.bias);
  free(h->ctx.s);
  if (h->steps.verify)
    free(h->ctx.Y);
}
