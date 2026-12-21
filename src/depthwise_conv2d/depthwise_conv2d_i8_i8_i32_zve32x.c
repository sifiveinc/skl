// Copyright (c) 2025-2026 SiFive, Inc. All rights reserved.
// Licensed under the MIT License.
// See LICENSE file in the project root for full license information.
// SPDX-License-Identifier: MIT

#if !defined(__riscv_zve32x)
#error This file requires the Zve32x extension
#endif

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "skl-common.h"

SKL_FUNC void skl_depthwise_conv2d_i8hwc_i8hwim_i32hwc_zve32x(
    int32_t *output, const int8_t *input, const int8_t *filter,
    size_t input_height, size_t input_width, size_t input_channel,
    size_t filter_height, size_t filter_width, size_t output_height,
    size_t output_width, size_t output_channel, size_t depth_multiplier,
    size_t stride_height, size_t stride_width, size_t dilation_height_factor,
    size_t dilation_width_factor, size_t input_row_stride,
    size_t input_col_stride, size_t filter_row_stride, size_t filter_col_stride,
    size_t output_row_stride, size_t output_col_stride,
    int32_t input_zero_point) {
  (void)input_height;
  (void)input_width;

  int8_t input_zero_point_i8 = (int8_t)input_zero_point;

  size_t input_next_col_offset = stride_width * input_col_stride;
  size_t input_next_row_remaining_offset =
      stride_height * input_row_stride - output_width * input_next_col_offset;

  size_t output_next_row_remaining_offset =
      output_row_stride - output_width * output_col_stride;

  if (depth_multiplier == 1) {
    for (size_t output_c_avl = output_channel, vl; output_c_avl > 0;
         output_c_avl -= vl) {
      vl = __riscv_vsetvl_e8m2(output_c_avl);

      const int8_t *input_ptr = input;
      int32_t *output_ptr = output;
      for (size_t output_h = 0; output_h < output_height; output_h++) {
        for (size_t output_w = 0; output_w < output_width; output_w++) {
          vint32m8_t v_output_i32 = __riscv_vmv_v_x_i32m8(0, vl);

          for (size_t filter_h = 0; filter_h < filter_height; filter_h++) {
            for (size_t filter_w = 0; filter_w < filter_width; filter_w++) {
              vint8m2_t v_input_i8 = __riscv_vle8_v_i8m2(
                  input_ptr +
                      filter_h * dilation_height_factor * input_row_stride +
                      filter_w * dilation_width_factor * input_col_stride,
                  vl);
              vint8m2_t v_filter_i8 =
                  __riscv_vle8_v_i8m2(filter + filter_h * filter_row_stride +
                                          filter_w * filter_col_stride,
                                      vl);

              vint16m4_t v_input_i16 =
                  __riscv_vwsub_vx_i16m4(v_input_i8, input_zero_point_i8, vl);
              vint16m4_t v_filter_i16 =
                  __riscv_vwadd_vx_i16m4(v_filter_i8, 0, vl);
              v_output_i32 = __riscv_vwmacc_vv_i32m8(v_output_i32, v_input_i16,
                                                     v_filter_i16, vl);
            }
          }

          __riscv_vse32_v_i32m8(output_ptr, v_output_i32, vl);

          input_ptr += input_next_col_offset;
          output_ptr += output_col_stride;
        }

        input_ptr += input_next_row_remaining_offset;
        output_ptr += output_next_row_remaining_offset;
      }
      input += vl;
      filter += vl;
      output += vl;
    }
  } else {
    if (input_channel == 1) {
      for (size_t output_c_avl = output_channel, vl; output_c_avl > 0;
           output_c_avl -= vl) {
        vl = __riscv_vsetvl_e8m2(output_c_avl);

        const int8_t *input_ptr = input;
        int32_t *output_ptr = output;
        for (size_t output_h = 0; output_h < output_height; output_h++) {
          for (size_t output_w = 0; output_w < output_width; output_w++) {
            vint32m8_t v_output_i32 = __riscv_vmv_v_x_i32m8(0, vl);

            for (size_t filter_h = 0; filter_h < filter_height; filter_h++) {
              for (size_t filter_w = 0; filter_w < filter_width; filter_w++) {
                vint8m2_t v_input_i8 = __riscv_vlse8_v_i8m2(
                    input_ptr +
                        filter_h * dilation_height_factor * input_row_stride +
                        filter_w * dilation_width_factor * input_col_stride,
                    0, vl);
                vint8m2_t v_filter_i8 =
                    __riscv_vle8_v_i8m2(filter + filter_h * filter_row_stride +
                                            filter_w * filter_col_stride,
                                        vl);

                vint16m4_t v_input_i16 =
                    __riscv_vwsub_vx_i16m4(v_input_i8, input_zero_point_i8, vl);
                vint16m4_t v_filter_i16 =
                    __riscv_vwadd_vx_i16m4(v_filter_i8, 0, vl);
                v_output_i32 = __riscv_vwmacc_vv_i32m8(
                    v_output_i32, v_input_i16, v_filter_i16, vl);
              }
            }

            __riscv_vse32_v_i32m8(output_ptr, v_output_i32, vl);

            input_ptr += input_next_col_offset;
            output_ptr += output_col_stride;
          }

          input_ptr += input_next_row_remaining_offset;
          output_ptr += output_next_row_remaining_offset;
        }
        filter += vl;
        output += vl;
      }
    } else {
      size_t filter_stride = depth_multiplier * sizeof(int8_t);
      size_t output_stride = depth_multiplier * sizeof(int32_t);

      for (size_t input_c_avl = input_channel, vl; input_c_avl > 0;
           input_c_avl -= vl) {
        vl = __riscv_vsetvl_e8m2(input_c_avl);

        for (size_t m = 0; m < depth_multiplier; m++) {
          const int8_t *input_ptr = input;
          int32_t *output_ptr = output;
          for (size_t output_h = 0; output_h < output_height; output_h++) {
            for (size_t output_w = 0; output_w < output_width; output_w++) {
              vint32m8_t v_output_i32 = __riscv_vmv_v_x_i32m8(0, vl);

              for (size_t filter_h = 0; filter_h < filter_height; filter_h++) {
                for (size_t filter_w = 0; filter_w < filter_width; filter_w++) {
                  vint8m2_t v_input_i8 = __riscv_vle8_v_i8m2(
                      input_ptr +
                          filter_h * dilation_height_factor * input_row_stride +
                          filter_w * dilation_width_factor * input_col_stride,
                      vl);
                  vint8m2_t v_filter_i8 = __riscv_vlse8_v_i8m2(
                      filter + filter_h * filter_row_stride +
                          filter_w * filter_col_stride,
                      (ptrdiff_t)filter_stride, vl);

                  vint16m4_t v_input_i16 = __riscv_vwsub_vx_i16m4(
                      v_input_i8, input_zero_point_i8, vl);
                  vint16m4_t v_filter_i16 =
                      __riscv_vwadd_vx_i16m4(v_filter_i8, 0, vl);
                  v_output_i32 = __riscv_vwmacc_vv_i32m8(
                      v_output_i32, v_input_i16, v_filter_i16, vl);
                }
              }

              __riscv_vsse32_v_i32m8(output_ptr, (ptrdiff_t)output_stride,
                                     v_output_i32, vl);

              input_ptr += input_next_col_offset;
              output_ptr += output_col_stride;
            }

            input_ptr += input_next_row_remaining_offset;
            output_ptr += output_next_row_remaining_offset;
          }

          filter++;
          output++;
        }

        input += vl;
        filter += (vl - 1) * depth_multiplier;
        output += (vl - 1) * depth_multiplier;
      }
    }
  }
}

// Dot product `vl` elements for input and 3x3 filter using RVV intrinsics
// so the compiler tracks live vector registers across calls and loop iterations.
SKL_FUNC_PRIVATE void skl_depthwise_conv2d_f3x3_dot_product_i8_i32(
    const int8_t *input[3][3], const int8_t *filter[3][3],
    int32_t *output, // NOLINT(readability-non-const-parameter)
    size_t vl) {
  vint8m2_t v_in0 = __riscv_vle8_v_i8m2(input[0][0], vl);
  vint8m2_t v_flt0 = __riscv_vle8_v_i8m2(filter[0][0], vl);
  vint16m4_t v_prod0 = __riscv_vwmul_vv_i16m4(v_in0, v_flt0, vl);

  vint8m2_t v_in1 = __riscv_vle8_v_i8m2(input[0][1], vl);
  vint8m2_t v_flt1 = __riscv_vle8_v_i8m2(filter[0][1], vl);
  vint16m4_t v_prod1 = __riscv_vwmul_vv_i16m4(v_in1, v_flt1, vl);

  vint32m8_t v_acc = __riscv_vwadd_vv_i32m8(v_prod0, v_prod1, vl);

  for (size_t i = 0; i < 3; i++) {
    for (size_t j = (i == 0 ? 2 : 0); j < 3; j++) {
      vint8m2_t v_in = __riscv_vle8_v_i8m2(input[i][j], vl);
      vint8m2_t v_flt = __riscv_vle8_v_i8m2(filter[i][j], vl);
      vint16m4_t v_prod = __riscv_vwmul_vv_i16m4(v_in, v_flt, vl);
      v_acc = __riscv_vwadd_wv_i32m8(v_acc, v_prod, vl);
    }
  }

  __riscv_vse32_v_i32m8(output, v_acc, vl);
}

typedef struct {
  size_t *output_h, *output_w;
  size_t output_height, output_width;
  size_t input_next_col_offset;
  size_t input_next_row_remaining_offset;
} VcF3x3PostProcessArgs;

SKL_FUNC_PRIVATE size_t skl_depthwise_conv2d_vc_f3x3_post_processing_input_i8(
    const int8_t *kernel_input_ptrs[3][3], size_t vl, const void *args) {
  const VcF3x3PostProcessArgs *decoded_args =
      (const VcF3x3PostProcessArgs *)args;
  size_t output_h = *decoded_args->output_h;
  size_t output_w = *decoded_args->output_w;
  size_t output_height = decoded_args->output_height;
  size_t output_width = decoded_args->output_width;
  size_t input_next_col_offset = decoded_args->input_next_col_offset;
  size_t input_next_row_remaining_offset =
      decoded_args->input_next_row_remaining_offset;

  if (output_h == output_height - 1 && output_w == output_width - 1) {
    return 0;
  }

  if (output_w + 1 < output_width) {
#pragma unroll 3
    for (size_t filter_i = 0; filter_i < 3; filter_i++) {
#pragma unroll 3
      for (size_t filter_j = 0; filter_j < 3; filter_j++) {
        kernel_input_ptrs[filter_i][filter_j] += input_next_col_offset;
      }
    }
  } else {
#pragma unroll 3
    for (size_t filter_i = 0; filter_i < 3; filter_i++) {
#pragma unroll 3
      for (size_t filter_j = 0; filter_j < 3; filter_j++) {
        kernel_input_ptrs[filter_i][filter_j] +=
            input_next_row_remaining_offset;
      }
    }
  }
  return vl;
}

// Make `output` subtract sum {z_in * f_i}
SKL_FUNC_PRIVATE void skl_depthwise_conv2d_vc_f3x3_apply_input_zp(
    const int8_t *filter, int32_t *output, size_t output_height,
    size_t output_width, size_t output_channel, size_t filter_row_stride,
    size_t filter_col_stride, size_t output_row_stride,
    size_t output_col_stride, int32_t input_zero_point) {
  size_t output_next_row_remaining_offset =
      output_row_stride - output_width * output_col_stride;

  int8_t input_zero_point_i8 = (int8_t)input_zero_point;

  for (size_t output_c_avl = output_channel, vl; output_c_avl > 0;
       output_c_avl -= vl) {
    vl = __riscv_vsetvl_e8m2(output_c_avl);

    vint32m8_t v_input_zp_mul_filter_sum_i32 = __riscv_vmv_v_x_i32m8(0, vl);
#pragma unroll 3
    for (size_t filter_i = 0; filter_i < 3; filter_i++) {
#pragma unroll 3
      for (size_t filter_j = 0; filter_j < 3; filter_j++) {
        vint8m2_t v_filter_i8 =
            __riscv_vle8_v_i8m2(filter + filter_j * filter_col_stride +
                                    filter_i * filter_row_stride,
                                vl);
        vint16m4_t v_input_zp_mul_filter_i16 =
            __riscv_vwmul_vx_i16m4(v_filter_i8, input_zero_point_i8, vl);
        v_input_zp_mul_filter_sum_i32 = __riscv_vwadd_wv_i32m8(
            v_input_zp_mul_filter_sum_i32, v_input_zp_mul_filter_i16, vl);
      }
    }

    int32_t *output_ptr = output;
    for (size_t output_h = 0; output_h < output_height; output_h++) {
      for (size_t output_w = 0; output_w < output_width; output_w++) {
        vint32m8_t v_output_i32 = __riscv_vle32_v_i32m8(output_ptr, vl);
        v_output_i32 = __riscv_vsub_vv_i32m8(v_output_i32,
                                             v_input_zp_mul_filter_sum_i32, vl);
        __riscv_vse32_v_i32m8(output_ptr, v_output_i32, vl);

        output_ptr += output_col_stride;
      }
      output_ptr += output_next_row_remaining_offset;
    }

    filter += vl;
    output += vl;
  }
}

SKL_FUNC void skl_depthwise_conv2d_f3x3m1_i8hwc_i8hwim_i32hwc_zve32x(
    int32_t *output, const int8_t *input, const int8_t *filter,
    size_t input_height, size_t input_width, size_t input_channel,
    size_t output_height, size_t output_width, size_t output_channel,
    size_t stride_height, size_t stride_width, size_t dilation_height_factor,
    size_t dilation_width_factor, size_t input_row_stride,
    size_t input_col_stride, size_t filter_row_stride, size_t filter_col_stride,
    size_t output_row_stride, size_t output_col_stride,
    int32_t input_zero_point) {
  (void)input_height;
  (void)input_width;
  (void)input_channel;

  size_t input_next_col_offset = stride_width * input_col_stride;
  size_t input_next_row_remaining_offset =
      stride_height * input_row_stride -
      (output_width - 1) * input_next_col_offset;

  size_t output_next_row_remaining_offset =
      output_row_stride - output_width * output_col_stride;

  size_t e8m2_vlmax = __riscv_v_min_vlen >> 2; // VLEN * 2 / 8

  for (size_t output_c_avl = output_channel, vl; output_c_avl > 0;
       output_c_avl -= vl) {
    vl = (output_c_avl < e8m2_vlmax) ? output_c_avl : e8m2_vlmax;

    const int8_t *kernel_input_ptrs[3][3];
    const int8_t *kernel_filter_ptrs[3][3];

#pragma unroll 3
    for (size_t i = 0; i < 3; i++) {
#pragma unroll 3
      for (size_t j = 0; j < 3; j++) {
        kernel_input_ptrs[i][j] = input +
                                  j * dilation_width_factor * input_col_stride +
                                  i * dilation_height_factor * input_row_stride;
        kernel_filter_ptrs[i][j] =
            filter + j * filter_col_stride + i * filter_row_stride;
      }
    }

    int32_t *output_ptr = output;
    size_t output_h;
    size_t output_w;

    VcF3x3PostProcessArgs vc_f3x3_post_process_args;
    vc_f3x3_post_process_args.output_h = &output_h;
    vc_f3x3_post_process_args.output_w = &output_w;
    vc_f3x3_post_process_args.output_height = output_height;
    vc_f3x3_post_process_args.output_width = output_width;
    vc_f3x3_post_process_args.input_next_col_offset = input_next_col_offset;
    vc_f3x3_post_process_args.input_next_row_remaining_offset =
        input_next_row_remaining_offset;

    for (output_h = 0; output_h < output_height; output_h++) {
      for (output_w = 0; output_w < output_width; output_w++) {
        skl_depthwise_conv2d_f3x3_dot_product_i8_i32(
            kernel_input_ptrs, kernel_filter_ptrs, output_ptr, vl);
        skl_depthwise_conv2d_vc_f3x3_post_processing_input_i8(
            kernel_input_ptrs, vl,
            (const void *)(&vc_f3x3_post_process_args));
        output_ptr += output_col_stride;
      }
      output_ptr += output_next_row_remaining_offset;
    }

    input += vl;
    filter += vl;
    output += vl;
  }

  // `F3x3DotProductI8I32` doesn't include calculation about input_zero_point
  output -= output_channel;
  filter -= output_channel;
  skl_depthwise_conv2d_vc_f3x3_apply_input_zp(
      filter, output, output_height, output_width, output_channel,
      filter_row_stride, filter_col_stride, output_row_stride,
      output_col_stride, input_zero_point);
}
