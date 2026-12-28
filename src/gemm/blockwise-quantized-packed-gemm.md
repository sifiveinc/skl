# SKL Blockwise-Quantized Packed GEMM kernels

This document describes the proposed blockwise-quantized GEMM APIs for SKL. It extends the packed GEMM concepts in [`packed-gemm.md`](packed-gemm.md) to matrices whose logical values are quantized and whose physical buffers contain both sub-byte or integer values and floating-point scale metadata.

The quantization schemas and physical layouts are defined in [`blockwise-quantized-pack.md`](../pack/blockwise-quantized-pack.md). This document focuses on multiplication semantics, public interfaces, and the differences from existing homogeneous packed GEMM APIs.

## Matrix convention

The APIs use SKL's convention:

```text
C = A * B
A: [M, K]
B: [K, N]
C: [M, N]
```

For the motivating llama.cpp Q4_0 case, the source weight matrix is stored by llama.cpp as a row-major `[N, K]` buffer. The same bytes represent a column-major logical weight matrix `W[K, N]`. The packing API repacks `W` into `B`, while FP32 activations are dynamically quantized and packed into `A`.

## Quantized GEMM semantics

The quantized operands use blockwise dequantization during the dot product:

```text
B[k, n] = scale_B[floor(k / L), n] * (q_B[k, n] - z)
A[m, k] = scale_A[m, floor(k / L)] * q_A[m, k]
```

The block length `L` is 32 for the formats in this proposal. The public GEMM computes the corresponding real-valued product and writes FP32 output. Quantization scales are stored in the operand buffers and are not passed as separate arrays.

The proposed formats are:

| Matrix | Quantization schema | Layout | Complete datatype field |
| --- | --- | --- | --- |
| GGML Q4_0 weights `W[K,N]` | `qu4b32sf16z8` | `cp32x1cshnirh` | `qu4b32sf16z8cp32x1cshnirh` |
| Repacked weights `B[K,N]` | `qi4b32sf16` | `cp8x1cstp4xe8m1cnich` | `qi4b32sf16cp8x1cstp4xe8m1cnich` |
| Quantized activations `A[M,K]` | `qi8b32sf32` | `p1x32st` | `qi8b32sf32p1x32st` |

The `qu4` source stores unsigned values in `[0,15]` with a fixed zero point of 8. The repacked `qi4` values are signed two's-complement values in `[-8,7]`, obtained with `q_B = q_W - 8`.

## Pointer and stride convention

Existing SKL packed GEMM APIs operate on homogeneous scalar buffers. One pointer element and one stride unit therefore have the same meaning. Blockwise quantized buffers do not have that property: a record may combine 32 integer values with a floating-point scale, and 4-bit values may occupy half a byte.

Accordingly:

- Quantized `A`, `B`, and source `W` buffers use `const void *` or `void *`.
- Their exposed strides are byte strides with a `_bytes` suffix.
- Homogeneous FP32 `C` retains `float *` and strides in float elements.
- Strides fixed by a layout are omitted according to the normal SKL naming convention.
- Callers must use the same target VLEN for layout queries, packing, and GEMM dispatch.

The minimum dense strides for the proposed GEMM are:

| Buffer (complete datatype field) | Exposed stride | Minimum dense stride |
| --- | --- | --- |
| `A` (`qi8b32sf32p1x32st`) | `rsa1_bytes` | `(K / 32) * 36` bytes |
| `B` (`qi4b32sf16cp8x1cstp4xe8m1cnich`) | `csb2_bytes` | `(K / 32) * 18 * n0` bytes |
| `C` (`f32`) | `rsc` | `N` elements |

Here `n0 = VLMAX(e8m1) = VLEN_bits / 8` is queried at runtime. The complete layout metadata and all fixed inner strides are described in the [packing document](../pack/blockwise-quantized-pack.md).

## GEMM API

One public entry point handles all logical row counts, including `m == 1`:

```c
void skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    size_t m, size_t n, size_t k,
    const void *a, size_t rsa1_bytes,
    const void *b, size_t csb2_bytes,
    float *c, size_t rsc,
    bool accum);
```

This computes `C = A * B` when `accum` is false and `C += A * B` when `accum` is true. The `a1b01` specialization fixes alpha to 1 and restricts beta to 0 or 1, represented by the boolean `accum` parameter.

### Arguments and constraints

- `m`, `n`, and `k` are logical dimensions. `k` must be a multiple of 32.
- `n` is the logical output width; it may be smaller than the physical tail panel width.
- `rsa1_bytes` is the byte stride between activation rows at the top exposed packing level.
- `csb2_bytes` is the byte stride between weight panels at the top exposed packing level.
- `rsc` is the output row stride in FP32 elements.
- `a`, `b`, and `c` must not overlap.
- The target-dependent panel width is hidden from the caller and selected inside the public dispatch function.

When `k == 0`, `accum == false` zero-fills `C` without reading it, which makes the operation safe when `C` contains NaNs or infinities. When `accum == true`, the operation is a no-op.

The implementation may dispatch to private register-tiled specializations for small `m`, including 3-row, 2-row, and 1-row kernels. These are internal optimizations and do not define separate public GEMV APIs. The accumulation path adds only an epilogue load/add/store branch; the inner K loop is unchanged.

## K-tiling

Callers may tile K externally in multiples of 32 using the full matrix strides. The first tile uses `accum = false`; later tiles use `accum = true`:

```c
for (size_t k0 = 0; k0 < K; k0 += K_TILE) {
  const size_t kt = (K - k0) < K_TILE ? (K - k0) : K_TILE;
  const size_t kb = k0 / 32;

  skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
      M, N, kt,
      (const uint8_t *)a_quant + kb * layout_a.cs_bytes,
      layout_a.rs_bytes,
      (const uint8_t *)b_pack + kb * layout_b.rs_bytes,
      layout_b.cs_bytes,
      c_f32, N, k0 != 0);
}
```

Full-K reduction is preferred. K-tiling adds C read-modify-write traffic and repeated dispatch and epilogue overhead.

For external N-panel parallelism, split the top-level panel grid and offset `b` by the panel's `cs_bytes`. The logical output width for the final panel is clipped to the remaining `n` values, while `rsc` continues to describe the complete output row.

## Test-harness layout metadata

The layout metadata structure and query helpers used by the examples are
currently implemented only in the test harness at
[`test/skl-test-layout.h`](../../test/skl-test-layout.h). They are test
utilities, not public APIs provided by the `src` library. Production callers
must calculate the metadata themselves or use a future public layout-query API.

The test harness queries layouts rather than hardcoding `n0`, record sizes, or
alignment requirements. The shared structure is:

```c
typedef struct {
  size_t bytes;
  size_t alignment;
  size_t block_m;
  size_t block_n;
  size_t grid_m;
  size_t grid_n;
  size_t rs_bytes;
  size_t cs_bytes;
} skl_matrix_layout_t;
```

The layout formulas and test-helper signatures are documented in
[`blockwise-quantized-pack.md`](../pack/blockwise-quantized-pack.md). For a
dense full-K operation, the metadata calculated by the test helpers provides
the activation row stride and weight panel stride passed as `rsa1_bytes` and
`csb2_bytes`.

## End-to-end usage

The following is test-harness-oriented pseudocode. The layout-query calls are
test helpers; the packing and GEMM calls are the proposed library APIs.

```c
skl_matrix_layout_t layout_w, layout_b, layout_a;

skl_layout_qu4b32sf16z8cp32x1cshnirh(K, N, &layout_w);
skl_layout_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(K, N, &layout_b);
skl_layout_qi8b32sf32p1x32st(M, K, &layout_a);

void *b_pack = aligned_alloc_bytes(layout_b.alignment, layout_b.bytes);
void *a_quant = aligned_alloc_bytes(layout_a.alignment, layout_a.bytes);

skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
    K, N, w_q4_0, layout_w.cs_bytes, b_pack, layout_b.cs_bytes);

skl_pack_f32_qi8b32sf32p1x32st_zve32f(
    M, K, a_f32, K, a_quant, layout_a.rs_bytes);

skl_gemm_a1b01_qi8b32sf32p1x32st_qi4b32sf16cp8x1cstp4xe8m1cnich_f32_zvdot4a8i(
    M, N, K, a_quant, layout_a.rs_bytes,
    b_pack, layout_b.cs_bytes, c_f32, N, false);
```

The packing operations are explicit so that offline weights can be repacked once, already-packed inputs can be used directly, and cache tiling remains under the caller's control.
