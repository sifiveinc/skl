# Copyright (c) 2025-2026 SiFive, Inc. All rights reserved.
# Licensed under the MIT License.
# See LICENSE file in the project root for full license information.
# SPDX-License-Identifier: MIT

# Build the reference library

add_library(${SKL_REF}
  STATIC
  EXCLUDE_FROM_ALL
    cvt/cvt_ofp4.c
    cvt/cvt_ofp8.c
    depthwise_conv2d/depthwise_conv2d_f16_f16_f16.c
    depthwise_conv2d/depthwise_conv2d_f32_f32_f32.c
    depthwise_conv2d/depthwise_conv2d_f64_f64_f64.c
    depthwise_conv2d/depthwise_conv2d_i8_i8_i32.c
    exp/exp_bf16.c
    exp/exp_f16.c
    exp/exp_f32.c
    gelu/gelu_f32.c
    gemm/gemm_qi8b32sf32_qi4b32sf16_f32.c
    gemm/gemm_bf16rc_bf16rc_f32rc.c
    gemm/gemm_bf16rcprc_bf16rcprc_f32rcprc.c
    gemm/gemm_f8e4m3rc_f8e4m3rc_f32rc.c
    gemm/gemm_f8e4m3rcprc_f8e4m3rcprc_f32rcprc.c
    gemm/gemm_f8e5m2rc_f8e5m2rc_f32rc.c
    gemm/gemm_f8e5m2rcprc_f8e5m2rcprc_f32rcprc.c
    gemm/gemm_f16rc_f16rc_f16rc.c
    gemm/gemm_f16rcprc_f16rcprc_f16rcprc.c
    gemm/gemm_f16rc_f16rc_f32rc.c
    gemm/gemm_f16rcprc_f16rcprc_f32rcprc.c
    gemm/gemm_f32rc_f32rc_f32rc.c
    gemm/gemm_f32rcprc_f32rcprc_f32rcprc.c
    gemm/gemm_f64rc_f64rc_f64rc.c
    gemm/gemm_f64rcprc_f64rcprc_f64rcprc.c
    gemm/gemm_i8rc_i8rc_i32rc.c
    gemm/gemm_i8rcprc_i8rcprc_i32rcprc.c
    pack/pack_e16rc_e16rcprc.c
    pack/pack_e32rc_e32rcprc.c
    pack/pack_e8rc_e8rcprc.c
    pack/pack_f32_qi8b32sf32.c
    pack/pack_qu4b32sf16z8_qi4b32sf16.c
    pack/transpose_e16.c
    pack/transpose_e32.c
    pack/transpose_e8.c
    pack/unpack_e16rcprc_e16rc.c
    pack/unpack_e32rcprc_e32rc.c
    pack/unpack_e8rcprc_e8rc.c
    sigmoid/sigmoid_bf16.c
    sigmoid/sigmoid_f16.c
    sigmoid/sigmoid_f32.c
    softmax/softmax_bf16.c
    softmax/softmax_f16.c
    softmax/softmax_f32.c
)

target_include_directories(${SKL_REF} PUBLIC ../include ..)
target_compile_options(${SKL_REF} PRIVATE ${SKL_COMPILE_OPTIONS})
target_link_libraries(${SKL_REF} PUBLIC m)

if(SKL_CLANG_TIDY_CMD)
  set_target_properties(${SKL_REF} PROPERTIES
    C_CLANG_TIDY ${SKL_CLANG_TIDY_CMD}
  )
endif()
