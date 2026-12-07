> [!NOTE]
> This API is still under development.
> Any functions marked with `SKL_FUNC_PRIVATE` are subject to backward-incompatible changes at any time.

# Xsfmm Fused Kernel API
In applications, users might want to perform an operation such as alpha/beta scaling, adding a bias, applying an activation function, etc. after computing a matrix product.
The simplest approach is to have distinct GEMM and post-GEMM kernels.
The former compute a GEMM and store the result to memory, while the latter operate on matrices in memory.
An alternate approach for GEMM kernels using SiFive's Xsfmm extension is to leave the matrix product in the tile state and pass it directly to the post-GEMM operator, which avoids storing and reloading the matrix.
This document describes an API for post-GEMM kernels that allows them to be "fused" in this way to the Xsfmm GEMM kernels.
Such an API is only possible due to the existence of [C ABI attributes for Xsfmm functions](https://www.sifive.com/document-file/xsfmm-matrix-extensions-specification).
It is assumed that readers are familiar with [SKL's packed GEMM API](packed-gemm.md) and SiFive's Xsfmm extension.

## Inner Loop Functions
We first describe the Xsfmm GEMM inner loop functions, which accumulate a partial matrix product `A * B` into the current tile state for a specific matrix register tiling, and return this result in matrix registers.
The number of available tiles in the matrix engine state determines the possible register tilings, and thus the number of inner loop functions for a given datatype.
For example, when `TEW` = 32, there are four available tiles (`mt0`, `mt4`, `mt8`, and `mt12`), which can support 1 x 1, 1 x 2, 1 x 3, 1 x 4, 2 x 1, 3 x 1, 4 x 1, and 2 x 2 tilings.
When `TEW = 8`, there are 16 tiles (`mt0` to `mt15`), which can support tilings of shape `m1` x `n1`, where `m1 * n1 <= 16`.
SKL's underlying GEMM implementation combines these tilings to handle problems of any size.

SKL provides an inner loop function for each `m1` x `n1` tiling with `m1 <= n1`.
If `m1 > n1`, the `n1` x `m1` inner loop function can be used by swapping `A` and `B` to compute `B^T * A^T`.
The fused kernel must then operate on the transpose of each tile of the result; more details are given in [Applying a Tiling to `C`](#applying-a-tiling-to-c).

The inner loop functions have the following API:
```
SKL_FUNC_PRIVATE void
skl_gemm_inner_loop_m1xn1_<a type>rcptex1c_<b type>rcp1xte_<accum type>_<isa>(
    size_t m, size_t n, size_t k, const <a type> *a, size_t rsa1, size_t csa1,
    const <b type> *b, size_t rsb1, size_t csb1) __riscv_inout("xsfmm");
```
Since the inner loop functions use Xsfmm instructions to compute `A * B`, they assume `A` is packed into `ETE` x 1 column-major blocks and `B` into 1 x `ETE` row-major blocks.
`rsa1` and `csa1` denote the inter-block row and column strides for `A`, and `rsb1` and `csb1` are the corresponding strides for `B`.
`m`, `n`, and `k` denote the problem dimensions, and it is the caller's responsibility to ensure that `0 <= m <= m1 * ETE` and `0 <= n <= n1 * ETE`.
If `m` or `n` is not a multiple of `ETE`, the function will only compute partial tiles along the bottom or right edges, as illustrated below for a 2 x 2 tiling.
```
 ┌─────────────n──────────────┐
┌┌────────────────┬───────────┬────┐┐
││                │           │    ││
││                │           │    ││
││      mt0       │      mt4  │    │ETE
││                │           │    ││
m│                │           │    ││
│├────────────────┼───────────┼────┤┤
││                │           │    ││
││                │           │    ││
││      mt8       │      mt12 │    │ETE
└├────────────────┼───────────┘    ││
 │                │                ││
 └────────────────┴────────────────┘┘
 └──────ETE───────┴──────ETE───────┘
```

Other functions which initialize the tile state for or consume the output of an inner loop function must know the tile register allocation it uses.
The inner loop functions use the following allocation scheme: if `m1 == n1`, tiles are arranged by increasing index in row-major order; otherwise, if `m1 < n1`, tiles are arranged by increasing index in column-major order.
Some examples are given below:

`TEW` = 32
```
1 x 1     1 x 4
mt0       mt0 mt4 mt8 mt12

2 x 2
mt0  mt4
mt8 mt12
```
`TEW` = 8
```
1 x 16
mt0 mt1 mt2 ... mt14 m15

2 x 2       2 x 5
mt0 mt1     mt0 mt2 mt4 mt6 mt8
mt2 mt3     mt1 mt3 mt5 mt7 mt9


3 x 3           3 x 4
mt0 mt1 mt2     mt0 mt3 mt6  mt9
mt3 mt4 mt5     mt1 mt4 mt7 mt10
mt6 mt7 mt8     mt2 mt5 mt8 mt11

4 x 4
 mt0  mt1  mt2  mt3
 mt4  mt5  mt6  mt7
 mt8  mt9 mt10 mt11
mt12 mt13 mt14 mt15
```

## The Fused Kernel API
Fused kernels operate on a single tile in the Xsfmm tile state and a single block of `C`.
Once a fused kernel has been implemented, the output of any inner loop function can be processed by applying it to each tile of the output.
This single-tile API avoids the need for kernel authors to know how each inner loop function arranges data in matrix registers.

A fused kernel must have the following function signature:
```
void kernel(size_t tm, size_t tn, size_t tss, void *c, size_t rsc0,
            size_t csc0, size_t rsc1, size_t csc1, size_t row1, size_t col1,
            void *params) __riscv_in("xsfmm");
```
where
- `tss` is the tile subset specifier for the first row (column) of the subtile to be operated on
- `tn` is the length of the row (resp. column) `tss` specifies
- `tm` is the number of rows (resp. columns) in the subtile, i.e. the kernel operates on rows (resp. columns) `tss` to `tss + tm - 1`
- `c + row1 * rsc1 + col1 * csc1` points to the block of `C` to be operated on.
Kernels should cast `c` to the appropriate type.
- `rsc0` and `csc0` are the block's row and column strides
- `params` points to a struct containing any other parameters the kernel needs.

Let `tss[i, j]` denote the `j`th entry of the row or column specified by `tss + i`, and let `c_block = c + row1 * rsc1 + col1 * csc1`.
Then `tss[i, j]` should correspond to `c_block[i * rsc0 + j * csc0]` under the kernel's operation.
Note that if `tss` has a column pattern, then the operation is effectively applied to the *transpose* of the subtile.
This column pattern case can be used when applying a fused kernel after an inner loop function computes `B^T * A^T`.
Fused kernels will be called once for each block of `C`, and there is no guaranteed order in which the blocks of `C` are computed.

### Examples
We give some examples below of fused kernels for the `float` type.
Pseudocode is given to illustrate the operation each kernel performs.
In real code, elements `tss[i, j]` of the tile state are either stored directly to memory with `sf.vste*` or moved to the vector register file with `sf.vtmv.v.t`, where additional arithmetic operations can be applied to them.

#### Alpha/beta scaling
To compute a GEMM `C = alpha * A * B + beta * C`, the user can apply an alpha/beta scaling kernel:
```
typedef struct {
  float alpha;
  float beta;
} skl_gemm_alpha_beta_scaling_params_f32_f32_f32rcptexterc_xsfmmbase_t;

void skl_gemm_alpha_beta_scaling_f32_f32_f32rcptexterc_xsfmmbase(
    size_t tm, size_t tn, size_t tss, void *c, size_t rsc0, size_t csc0,
    size_t rsc1, size_t csc1, size_t row1, size_t col1, void *params)
    __riscv_in("xsfmm") {
  skl_gemm_alpha_beta_scaling_params_f32_f32_f32rcptexterc_xsfmmbase_t
      *params_cast =
          (skl_gemm_alpha_beta_scaling_params_f32_f32_f32rcptexterc_xsfmmbase_t
               *)params;
  float alpha = params_cast->alpha;
  float beta = params_cast->beta;

  float *c_block = (float *)c + row1 * rsc1 + col1 * csc1;
  for (size_t i = 0; i < tm; ++i)
    for (size_t j = 0; j < tn; ++j)
      c_block[i * rsc0 + j * csc0] =
          alpha * tss[i, j] + beta * c_block[i * rsc0 + j * csc0];
}
```
This kernel is already provided by SKL.
In actual code, `sf.vtmv.v.t` instructions are used in the inner loop to move rows or columns of the tile state to the vector register file.
An unoptimized implementation of this kernel in inline assembly might look like:
```
if (tm == 0 || tn == 0) {
  return;
}

const size_t kRowInc = 1;
__asm__ volatile(
    "sf.vsettnt x0, %[tn], e32, w1\n"

    "0:\n"
    "sf.vtmv.v.t v0, %[tss]\n"
    "add %[tss], %[tss], %[kRowInc]\n"
    "vlse32.v v16, (%[c]), %[csc0]\n"
    "vfmul.vf v16, v16, %[beta]\n"
    "vfmacc.vf v16, %[alpha], v0\n"
    "vsse32.v v16, (%[c]), %[csc0]\n"
    "add %[c], %[c], %[rsc0]\n"
    "addi %[i], %[i], -1\n"
    "bnez %[i], 0b"
    : [tss] "+&r"(tss), [c] "+&r"(c), [i] "+&r"(i)
    : [alpha] "f"(alpha), [beta] "f"(beta), [kRowInc] "rI"(kRowInc),
      [rsc0] "r"(rsc0 * sizeof(float)), [csc0] "r"(csc0 * sizeof(float)),
      [tn] "r"(tn)
    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18",
      "v19", "v20", "v21", "v22", "v23", "vtype", "vl", "memory");
```
High-performance implementations may need to unroll and software pipeline this loop to hide the latency of the `sf.vtmv.v.t` instructions.

#### Adding a bias
The following kernel can be used to compute `C = A * B + bias`, where `bias` is a row vector that is added to each row of `A * B`.
Since this kernel requires only one pointer, `float *bias`, we can pass it directly as `params` to avoid defining an extra struct.
```
void skl_gemm_add_bias_f32_f32_f32rcptexterc_xsfmmbase(
    size_t tm, size_t tn, size_t tss, void *c, size_t rsc0, size_t csc0,
    size_t rsc1, size_t csc1, size_t row1, size_t col1, void *params)
    __riscv_in("xsfmm") {
  float *bias = (float *)params;

  float *c_block = (float *)c + row1 * rsc1 + col1 * csc1;
  float *bias_block = bias + col1 * ETE;
  for (size_t i = 0; i < tm; ++i)
    for (size_t j = 0; j < tn; ++j)
      c_block[i * rsc0 + j * csc0] = tss[i, j] + bias_block[j];
}
```
Note that if `tss` specifies a column, then the bias is added to the *columns* of the subtile.

#### Computing a global maximum
To compute the maximum value of a matrix product, the following kernel can be used tile-by-tile to update the current maximum.
As with the bias GEMM example, we can simply pass `float *max` directly as `params`.
```
void skl_gemm_matrix_max_f32_f32_f32rcptexterc_xsfmmbase(
    size_t tm, size_t tn, size_t tss, void *c, size_t rsc0, size_t csc0,
    size_t rsc1, size_t csc1, size_t row1, size_t col1, void *params)
    __riscv_in("xsfmm") {
  float *max = (float *)params;

  float *c_block = (float *)c + row1 * rsc1 + col1 * csc1;
  for (size_t i = 0; i < tm; ++i)
    for (size_t j = 0; j < tn; ++j) {
      if (tss[i, j] > *max)
        *max = tss[i, j];
      c_block[i * rsc0 + j * csc0] = tss[i, j];
    }
}
```

### Fused Kernel Application Functions
SKL provides (private) functions that apply a fused kernel to multiple tiles:
```
typedef void (
    *skl_gemm_fused_kernel_<a/b type>_<accum type>_rcptexterc_xsfmmbase_t)(
    size_t tm, size_t tn, size_t tss, void *c, size_t rsc0, size_t csc0,
    size_t rsc1, size_t csc1, size_t row1, size_t col1, void *params)
    __riscv_in("xsfmm");

SKL_FUNC_PRIVATE
void skl_gemm_apply_fused_<a/b type>_<accum type>_rcptexterc_xsfmmbase(
    size_t m, size_t n, size_t tss, size_t rstss, size_t cstss, void *c,
    size_t rsc0, size_t csc0, size_t rsc1, size_t csc1, size_t row1,
    size_t col1,
    skl_gemm_fused_kernel_<a/b type>_<accum type>_rcptexterc_xsfmmbase_t kernel,
    void *params) __riscv_in("xsfmm");
```
`tss`, `rstss`, and `cstss` determine a tile layout analogous to the packed layout for matrices.
The tile specifier of `tss` indicates the upper leftmost tile, while `rstss` and `cstss` are the row and column strides for the tile index.
Examples:
```
tss = 0, rstss = 8, cstss = 4
mt0 mt4
mt8 mt12

tss = 3 << 27, rstss = 1, cstss = 3
mt3 mt6 ... mt12
mt4 mt7 ... mt13
mt5 mt8 ... mt14
```
When `tss` has a row pattern, the application functions apply the kernel to the leading `m` x `n` portion of the tile layout.
Below is an illustration of this for the first tile layout above (`tss = 0`, `rstss = 8`, `cstss = 4`) when `m` and `n` are between `ETE` and `2 * ETE`:
```
 ┌─────────────n──────────────┐
┌┌────────────────┬───────────┬────┐┐
││                │           │    ││
││                │           │    ││
││      mt0       │      mt4  │    │ETE
││                │           │    ││
m│                │           │    ││
│├────────────────┼───────────┼────┤┤
││                │           │    ││
││                │           │    ││
││      mt8       │      mt12 │    │ETE
└├────────────────┼───────────┘    ││
 │                │                ││
 └────────────────┴────────────────┘┘
 └──────ETE───────┴──────ETE───────┘
```
The pseudocode below illustrates the application functions' operation:
```
const size_t kShiftTile = 27;
rstss <<= kShiftTile;
cstss <<= kShiftTile;

size_t m1 = (m + ETE - 1) / ETE; // ceil(m / ETE)
size_t n1 = (n + ETE - 1) / ETE; // ceil(n / ETE)

size_t m_avl = m;
for (size_t i1 = 0; i1 < m1; ++i1) {
  size_t tm = m_avl > ETE ? ETE : m_avl;
  size_t n_avl = n;
  for (size_t j1 = 0; j1 < n1; ++j1) {
    size_t tn = n_avl > ETE ? ETE : n_avl;
    (*kernel)(tm, tn, tss + i1 * rstss + j1 * cstss, c, rsc0, csc0, rsc1, csc1,
              row1 + i1, col1 + j1, params);
    n_avl -= tn;
  }
  m_avl -= tm;
}
```
If `tss` has a column pattern, the kernel is applied to the transpose of each subtile and stored to the leading `m` x `n` portion of `C`.
Continuing the example above, the tile state would look like:
```
   ┌──────ETE───────┬──────ETE───────┐
  ┌┌────────────────┬────────────────┐┐
  ││                │                ││
  ││                │                │n - ETE
ETE│      mt0       │      mt4       ││
  ││                ├────────────────┤┘
  ││                │                │
  ├├──────────┬─────┼───────────┬────┤┐
  ││          │     │           │    ││
  ││          │     │           │    │n - ETE
ETE│      mt8 │     │      mt12 │    ││
  ││          │     ├───────────┘    │┘
  ││          │     │                │
  └└──────────┴─────┴────────────────┘
   └─m - ETE──┘     └──m - ETE──┘
```
It may be easier to visualize by interpreting `rstss` as the column stride and `cstss` as the row stride:
```
 ┌─────────────m──────────────┐
┌┌────────────────┬───────────┬────┐
││                │           │    │
││                │           │    │
││      mt0       │      mt8  │    │
││                │           │    │
n│                │           │    │
│├────────────────┼───────────┼────┤
││                │           │    │
││                │           │    │
││      mt4       │      mt12 │    │
└├────────────────┼───────────┘    │
 │                │                │
 └────────────────┴────────────────┘
```
So, if `tss` has a column pattern, then the application function transposes this region of the tile state (implicitly, by moving columns rather than rows to the vector register file), applies the kernel to each subtile, and then stores them to the leading `m` x `n` portion of `C`.

## Tile State Initialization
Before accumulating a matrix product into the tile state, the tile state must be initialized either by zeroing it out or loading a matrix in from memory.

SKL provides the following (private) functions for zeroing out a portion of the tile state:
```
SKL_FUNC_PRIVATE
void skl_gemm_tile_zero_<a/b type>_<accum type>_xsfmmbase(size_t m, size_t n,
                                                          size_t tss,
                                                          size_t rstss,
                                                          size_t cstss)
    __riscv_out("xsfmm");
```
These functions zero out the leading `m` x `n` portion of the tile layout determined by `tss`, `rstss`, and `cstss`.
Unlike the fused kernel application functions, these ones ignore the pattern and index of `tss` and only uses its tile specifier.

SKL provides the following (private) functions for loading a packed matrix into the tile state:
```
SKL_FUNC_PRIVATE
void skl_gemm_tile_load_<a/b type>_<c type>rcptexterc_<accum type>_xsfmmbase(
    size_t m, size_t n, const void *c, size_t rsc0, size_t csc0, size_t rsc1,
    size_t csc1, size_t row1, size_t col1, size_t tss, size_t rstss,
    size_t cstss) __riscv_out("xsfmm");
```
These functions load the leading `m` x `n` portion of `C` starting at block (`row1`, `col1`) block-by-block into the tile layout determined by `tss`, `rstss`, and `cstss`.
The following pseudocode illustrates their operation:
```
const size_t kShiftTile = 27;
rstss <<= kShiftTile;
cstss <<= kShiftTile;

size_t m1 = (m + ETE - 1) / ETE; // ceil(m / ETE)
size_t n1 = (n + ETE - 1) / ETE; // ceil(n / ETE)

size_t m_avl = m;
for (size_t i1 = 0; i1 < m1; ++i1) {
  size_t tm = m_avl > ETE ? ETE : m_avl;
  size_t n_avl = n;
  for (size_t j1 = 0; j1 < n1; ++j1) {
    const <c type> *c_block =
        (<c type> *)c + (row1 + i1) * rsc1 + (col1 + j1) * csc1;
    size_t tss_tile = tss + i1 * rstss + j1 * cstss;
    size_t tn = n_avl > ETE ? ETE : n_avl;
    for (size_t i0 = 0; i0 < tm; ++i0) {
      for (size_t j0 = 0; j0 < tn; ++j0)
        tss_tile[i0, j0] = c_block[i0 * rsc0 + j0 * csc0];
    }
    n_avl -= tn;
  }
  m_avl -= tm;
}
```
Note that if `tss` has a column pattern, then the transpose of `C` is loaded into the tile layout with `rstss` interpreted as the column stride and `cstss` as the row stride, similar to the column pattern case for the fused kernel application functions.

## Applying a Tiling to `C`
This section explains how the tile state initialization functions, inner loop functions, and fused kernels are combined to process parts of `C`.
Note that SKL's GEMM tiling application functions `skl_gemm_apply_tiling_<a type>rcptex1c_<b type>rcp1xte_<accum type>_rcptexterc_<isa>` already provide this functionality; it is described in detail here for illustrative purposes.
We will first initialize the tile state with zeros or by loading from `C`, then accumulate `A * B` into the tile state, and finally apply a fused kernel to the tile state.
Applying an `m1` x `n1` tiling when `m1 <= n1` is relatively straightforward since transposition is not required.
We can illustrate with a 1 x 2 tiling when `A`, `B`, and `C` are `float` matrices.
The tile allocation is just `mt0 mt4`.
Initialize the tile state by
```
skl_gemm_tile_zero_f32_f32_xsfmmbase(m, n, 0, 0, 4);
```
or
```
skl_gemm_tile_load_f32_f32rcptexterc_f32_xsfmmbase(
    m, n, c, rsc0, csc0, rsc1, csc1, row1, col1, 0, 0, 4);
```
`rstss` is set to 0 since the tiling has only one row and hence it is unused.
Then accumulate `A * B` into the tile state:
```
skl_gemm_inner_loop_1x2_f32rcptex1c_f32rcp1xte_f32_xsfmm32a32f(m, n, k, a, rsa1,
                                                               csa1, b, rsb1,
                                                               csb1);
```
And finally apply the fused kernel:
```
skl_gemm_apply_fused_f32_f32_rcptexterc_xsfmmbase(m, n, 0, 0, 4, c, rsc0, csc0,
                                                  rsc1, csc1, row1, col1,
                                                  kernel, params);
```

Tilings with `m1 > n1` are slightly more complicated because they involve transposition.
Suppose we now want to apply a 2 x 1 tiling to `C`.
To use the 1 x 2 inner loop function, we need to transpose the 2 x 1 GEMM tiling `A * B` into the 1 x 2 tiling `B^T * A^T`.
The latter is an `n` x `m` x `k` GEMM problem.
Since we are using the 1 x 2 inner loop function, the tile allocation is still `mt0 mt4`.
We can zero out the tile state using
```
skl_gemm_tile_zero_f32_f32_xsfmmbase(n, m, 0, 0, 4);
```
On the other hand, if we wish to initialize the tile state with values from `C`, we need to load its transpose `C^T`.
The tile state should look like:
```
 ┌─────────────m──────────────┐
┌┌────────────────┬───────────┬────┐
││                │           │    │
n│                │           │    │
││      mt0       │      mt4  │    │
└├────────────────┼───────────┘    │
 │                │                │
 └────────────────┴────────────────┘
```
Recall that we can load the transpose of `C` by using a `tss` with a column pattern and interpreting `rstss` as the column stride and `cstss` as the row stride.
So, we would call:
```
skl_gemm_tile_load_f32_f32rcptexterc_f32_xsfmmbase(
    m, n, c, rsc0, csc0, rsc1, csc1, row1, col1,
    1 << 24 /* mt0 with column pattern */, 4, 0);
```
The inner loop function is called with `A` and `B` swapped and transposed:
```
skl_gemm_inner_loop_1x2_f32rcptex1c_f32rc1xtep_f32_xsfmm32a32f(n, m, k, b, csb1,
                                                               rsb1, a, csa1,
                                                               rsa1);
```
Finally, we apply the fused kernel with a column pattern:
```
skl_gemm_apply_fused_f32_f32_rcptexterc_xsfmmbase(m, n, 1 << 24, 4, 0, c,
                                                  rsc0, csc0, rsc1, csc1,
                                                  row1, col1, kernel,
                                                  params);
```
