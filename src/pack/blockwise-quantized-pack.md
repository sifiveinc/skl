# SKL Blockwise-Quantized Packing Kernels

This document describes packing and quantization formats for the blockwise-quantized GEMM APIs. It extends the ordinary packing conventions in [`README.md`](README.md) with recursive layouts, sub-byte values, and colocated scale metadata.

The corresponding multiplication API is documented in [`../gemm/blockwise-quantized-packed-gemm.md`](../gemm/blockwise-quantized-packed-gemm.md).

## New packing semantics

These operations are not necessarily byte reorders. They may simultaneously:

- Quantize FP32 values to a blockwise integer representation.
- Convert unsigned Q4_0 values to signed values by applying a fixed zero point.
- Move scale metadata from the head of a record to its tail.
- Reorder nibble pairs for the target instruction.
- Pad logical N tails with zero values and zero scales.

Logical matrix axes remain visible in the datatype field, but the physical buffer may contain records, panels, scales, and sub-byte values. Quantized buffers therefore use byte strides and are passed as `void *` in the public APIs.

## Blockwise quantization schema

A blockwise quantized datatype is written as:

```text
q<qvalue-type>b<block-length>s<scale-type>[z[n]<magnitude>]
```

- `qvalue-type`: stored encoding, such as `u4`, `i4`, or `i8`.
- `block-length`: consecutive values along the reduction axis sharing one scale.
- `scale-type`: stored scale precision, `f16` or `f32`.
- `z[n]<magnitude>`: optional fixed zero point. A leading `n` denotes a negative value. The zero point is a format constant, not a per-block field.

For weights, dequantization is:

```text
B[k, n] = float(scale_B[floor(k / L), n]) * (q_B[k, n] - z)
```

The schemas used here are:

| Matrix | Schema | Value type | Block | Scale | Zero point | Notes |
| --- | --- | --- | ---: | --- | ---: | --- |
| GGML Q4_0 `W[K,N]` | `qu4b32sf16z8` | unsigned 4-bit `[0,15]` | 32 | `f16` | 8 | Centered values in `[-8,7]` |
| Repacked `B[K,N]` | `qi4b32sf16` | signed 4-bit `[-8,7]` | 32 | `f16` | 0 | `q_B = q_W - 8` |
| Quantized `A[M,K]` | `qi8b32sf32` | signed 8-bit | 32 | `f32` | 0 | FP32 scale for 4-byte alignment |

## Layout terminology

- **Layer:** One level of recursive packing. Layer 0 contains scalar
  quantized values; each higher layer contains blocks from the previous layer.

- **Quantization block:** A fixed number of consecutive values along K that
  share one scale. In the formats described here, the quantization block length
  is 32. A quantization block is distinct from a recursive packing block.

- **Record:** A contiguous physical storage unit for one K-range associated
  with one logical row, column, or panel, as appropriate for the format. It
  contains quantized values and, when the format places scales in the record,
  the associated scale metadata. Its exact contents depend on the format. For
  example, a GGML Q4_0 record contains one FP16 scale and one 32-value
  quantization block.

- **Strip:** An inner sub-block of a record. In the repacked Zvdot4a8i layout, a
  strip contains 4 K rows and `n0` N columns of 4-bit values. Eight strips make
  one 32-row record.

- **Panel:** A group of columns stored and processed together. In the repacked
  Zvdot4a8i layout, one panel contains `n0` logical N columns and spans the K
  dimension. A matrix with N columns has `ceil(N / n0)` panels.

In the repacked Zvdot4a8i layout, the physical hierarchy is:

```text
panel -> records along K -> eight strips per record -> packed values
```

## Recursive packing notation

Each packing layer is written from outermost to innermost:

```text
[block-grid-order]p<m_ixn_i>[within-block-order][attributes_i]
```

Layer 0 counts scalar quantized values. Each higher layer counts blocks of the previous layer. An unpacked axis has dimension 1, such as `p4x1`.

Order markers are:

- No marker: row-major.
- `c`: column-major.
- `rc`: either row-major or column-major.

The marker before `p` orders the block grid. The marker after the shape orders values or child blocks inside the block. A parent's within-block order also sets the child block-grid order, so it is written once after the parent shape.

The expanded scalar shape is the product of row dimensions and column dimensions across all layers. For example, `cp32x1c` is a column-major record grid containing column-major 32-by-1 records.

### Scale and nibble modifiers

Layer attributes follow the layer shape and optional order marker:

| Attribute | Meaning |
| --- | --- |
| `sh` | Scale-head: the scale array precedes the payload |
| `st` | Scale-tail: the scale array follows the payload |
| `nich` | Nibble-wise interleaving of logical column halves |
| `nirh` | Nibble-wise interleaving of logical row halves |

One packing layer specifies where the quantization scales are stored, using `sh` for scale-head or `st` for scale-tail. That layer must group complete quantization blocks along K. The scale precision is already specified by the quantization schema, such as `f16` in `qi4b32sf16`, so it is not repeated in the layout suffix.

For `i4p1x8nich`, columns are split into two halves and matching positions are packed into `(high | low)` nibbles:

```text
Logical columns: 0 1 2 3 | 4 5 6 7
Physical bytes:  (q4|q0) (q5|q1) (q6|q2) (q7|q3)
```

`nirh` applies the same pairing along rows, for example pairing row `t` with row `t + 4` in an 8-row block. Nibble modifiers apply only to 4-bit values, never to scales.

## Layout examples

### GGML Q4_0 source layout

GGML stores Q4_0 weights as row-major `[N,K]` records:

```c
typedef struct {
  ggml_half d;  // FP16 scale
  uint8_t qs[16]; // 32 unsigned 4-bit values
} block_q4_0;
```

Each 18-byte record contains one 32-element K block for one N column:

```text
offset 0..1:   FP16 scale
offset 2..17:  16 packed bytes
```

For byte `t`, the low nibble is `q_W[32*b+t,n]` and the high nibble is `q_W[32*b+16+t,n]`. The record offset is:

```text
record_offset(b, n) = (n * (K / 32) + b) * 18
buffer_bytes = N * (K / 32) * 18
```

As a logical `[K,N]` matrix this is column-major record storage, giving the layout `cp32x1cshnirh`.

### Repacked Zvdot4a8i weight layout

The target layout groups `n0 = VLMAX(e8m1) = VLEN_bits / 8` logical columns into panels. For each record in a panel, the 32-row K-range is stored as eight 4-row strips followed by `n0` FP16 scales:

```text
record = strip[0] ... strip[7] scale[0] ... scale[n0-1]
```

Each strip contains `4 x n0` signed 4-bit values, stored as `2 * n0` bytes. Within a strip, values are column-major and `nich` pairs columns `j` and `j + n0/2` into `(high | low)` nibbles. The 4-row groups keep consecutive K values contiguous for `zvdot4a8i`.

The two packing layers are:

| Layer | Unit counted | Shape | Expanded shape |
| --- | --- | --- | --- |
| 0, strip | One signed 4-bit value | `4 x e8m1` | `4 x e8m1` |
| 1, record | One layer-0 strip | `8 x 1` | `32 x e8m1` |

The complete layout is:

```text
cp8x1cstp4xe8m1cnich
```

The `st` scales are stored after all eight strips. A record is `18 * n0` bytes: `16 * n0` bytes of values plus `2 * n0` bytes of FP16 scales. The total buffer size is:

```text
ceil(N / n0) * (K / 32) * 18 * n0
```

The final panel is padded to `n0` columns. Invalid nibbles and their scales are zero.

### Quantized activation layout

FP32 activations are dynamically quantized along K into signed int8 quantization blocks. Each 32-value quantization block is stored as one record:

```text
record = q_A[m, 32*b .. 32*b+31] : 32 bytes
         scale_A[m,b]              : FP32, 4 bytes
```

For each block:

```text
d = max_abs / 127.0f
q = round_ties_away(x / d)
```

An all-zero quantization block has `d = 0.0f` and all quantized values equal to zero. The record layout is `p1x32st`, with record offset:

```text
record_offset(m, b) = (m * (K / 32) + b) * 36
row_stride_bytes = (K / 32) * 36
buffer_bytes = M * (K / 32) * 36
```

## Complete datatype fields

The quantization schema is the prefix and the packing layout is the suffix:

```text
<datatype-field> = <quantization-schema><layout>
```

Non-quantized operands continue to use existing SKL specifiers such as `f32`.

| Matrix | Complete field |
| --- | --- |
| GGML Q4_0 weights | `qu4b32sf16z8cp32x1cshnirh` |
| Repacked weights | `qi4b32sf16cp8x1cstp4xe8m1cnich` |
| Quantized activations | `qi8b32sf32p1x32st` |

## Packing APIs

These routines use full blockwise datatype fields because they transform numeric representation and scale placement, not just element order.

### Weight repacking

```c
void skl_pack_qu4b32sf16z8cp32x1cshnirh_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
    size_t k, size_t n,
    const void *src, size_t src_cs1_bytes,
    void *dst, size_t dst_cs2_bytes);
```

The logical dimensions are `(k,n)` and `k` must be a multiple of 32. The routine converts `q_B = q_W - 8`, changes `nirh` to `nich`, moves FP16 scales from head to tail bit-for-bit, and zero-pads N-tail values and scales. `n0` is queried internally. The source and destination must not overlap.

The minimum dense strides are 18 bytes between source records and `18 * n0` bytes between destination panels. Source alignment is 2 bytes; destination alignment is 4 bytes. The `zve32x` suffix is the minimum ISA needed by the packer.

### Activation quantization

```c
void skl_pack_f32_qi8b32sf32p1x32st_zve32f(
    size_t m, size_t k,
    const float *src, size_t rs,
    void *dst, size_t dst_rs1_bytes);
```

The logical dimensions are `(m,k)` and `k` must be a multiple of 32. The source and destination must not overlap. The source row stride is in FP32 elements; the destination row stride is in bytes. The destination alignment is 4 bytes.

## Layout query helpers used by the test harness

The layout metadata structure and query helpers below are currently implemented
only in the test harness at [`test/skl-test-layout.h`](../../test/skl-test-layout.h).
They are test utilities, not public APIs provided by the `src` library. The
structure and formulas document the layout contract exercised by the tests.

The test harness uses these helpers to calculate target-dependent sizes and
strides instead of hardcoding record sizes or VLEN-derived widths:

```c
typedef struct {
  size_t bytes;       // Total dense buffer size, including padding
  size_t alignment;   // Minimum buffer alignment
  size_t block_m;     // Logical rows in one top-level block
  size_t block_n;     // Logical columns in one top-level block
  size_t grid_m;      // Top-level block rows
  size_t grid_n;      // Top-level block columns
  size_t rs_bytes;    // Dense byte stride between top-level rows
  size_t cs_bytes;    // Dense byte stride between top-level columns
} skl_matrix_layout_t;
```

Each function returns false for invalid dimensions or `size_t` overflow:

```c
bool skl_layout_qu4b32sf16z8cp32x1cshnirh(
    size_t k, size_t n, skl_matrix_layout_t *out);
bool skl_layout_qi8b32sf32p1x32st(
    size_t m, size_t k, skl_matrix_layout_t *out);
bool skl_layout_qi4b32sf16cp8x1cstp4xe8m1cnich_zve32x(
    size_t k, size_t n, skl_matrix_layout_t *out);
```

The generic packed-weight helper takes an explicit positive, even `n0`. The
`_zve32x` wrapper derives `n0 = VLMAX(e8m1)` from the target at runtime and
delegates to the generic helper.

For `kb = k / 32`, `p = ceil(n / n0)`, the returned metadata is:

| Format | `(block_m, block_n)` | `(grid_m, grid_n)` | `bytes` | `rs_bytes` | `cs_bytes` |
| --- | --- | --- | --- | --- | --- |
| `qu4b32sf16z8cp32x1cshnirh` | `(32,1)` | `(kb,n)` | `n * kb * 18` | `18` | `kb * 18` |
| `qi4b32sf16cp8x1cstp4xe8m1cnich` | `(32,n0)` | `(kb,p)` | `p * kb * 18 * n0` | `18 * n0` | `kb * 18 * n0` |
| `qi8b32sf32p1x32st` | `(1,32)` | `(m,kb)` | `m * kb * 36` | `kb * 36` | `36` |

The top-level block and grid metadata describe the outermost packing level. Inner levels remain fixed by the format. For quantized APIs, byte strides pass directly to packing and GEMM functions.
