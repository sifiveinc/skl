// Copyright (c) 2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#include "softmax/softmax_redmax_f32.h"
#include "skl-ref.h"
#include "skl-test-driver.h"
#include <math.h>
#include <stdlib.h>

void softmax_f32_init(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;

  // Set default row strides, if necessary
  if (h->rsa == 0)
    h->rsa = h->n;
  if (h->rss == 0)
    h->rss = h->rsa;
  if (h->m == 0 || h->n == 0) {
    h->a.len = 0;
  } else {
    h->a.len = (h->m - 1) * h->rsa + h->n;
  }

  // Allocate and initialize input buffer
  SKL_TEST_BUF_CREATE(t, float, &h->a);
  // Allocate output buffer, avoiding malloc(0)
  h->s = h->m ? malloc(h->m * sizeof(float)) : NULL;
}

typedef float (*skl_softmax_f32_t)(const float *, const size_t);

void softmax_f32_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32_t fn = (skl_softmax_f32_t)(h->func);
  h->s[0] = fn(h->a.data, h->n);
}

typedef void (*skl_softmax_f32r_t)(float *, const float *, size_t, size_t,
                                   size_t);

void softmax_f32r_execute(skl_test_t *t) {
  const softmax_f32_t *h = (softmax_f32_t *)t->harness;
  skl_softmax_f32r_t fn = (skl_softmax_f32r_t)(h->func);
  fn(h->s, h->a.data, h->rsa, h->m, h->n);
}

void softmax_f32_verify(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;
  const size_t M = h->m, N = h->n;
  size_t errs = 0;

  /* Check each row for exact match with reference kernel */
  for (size_t m = 0; m < M; m++) {
    // Calculate reference result
    float max = skl_softmax_redmax_f32_ref(h->a.data + m * h->rsa, N);
    if (!(isnan(h->s[m]) && isnan(max)) && (h->s[m] != max)) {
      SKL_TEST_LOG(t, SKL_TEST_LOG_ERROR, "[%4zd] : %16.a != ref %a\n", m,
                   h->s[m], max);
      errs++;
    }
    if (errs >= 10)
      break;
  }
  t->status.verify_status = (errs == 0) ? SKL_TEST_PASS : SKL_TEST_FAIL;
}

void softmax_f32_report(skl_test_t *t) {
  softmax_f32_t *h = (softmax_f32_t *)t->harness;

#define INFO(fmt, ...) SKL_TEST_LOG(t, SKL_TEST_LOG_INFO, fmt, __VA_ARGS__)

  INFO("Function: %s\n", h->name);
  INFO("M: %zd, N: %zd\n", h->m, h->n);
  if (h->rss != h->n || h->rsa != h->n)
    INFO("RSS: %zd, RSA: %zd\n", h->rss, h->rsa);
  if (h->steps.verify != NULL) {
    INFO("Domain: [%g ; %g]\n", h->a.min, h->a.max);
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
  free(h->s);
}
