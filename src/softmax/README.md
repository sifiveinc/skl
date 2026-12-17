# Softmax Kernels

The Softmax function computes the following normalization:

```
softmax(x) = exp(xᵢ) / sum(exp(xⱼ))
```

Output values are between zero and one, inclusive, and sum to one[^1].

The implementations here use a "stable" algorithm to avoid spurious over- and underflow,
and support a `beta` parameter to control the base of the exponentiation:

```
softmax(x,β) = exp(β(xᵢ- B)) / sum(exp(β(xⱼ- B)))
  where
    B = max(x),
    exp(β*a) ~ pow(γ,a), β = log(γ)
```

Numerical reproducibility is not guaranteed between ISA kernels or different array/matrix sizes.

[^1]: Or, with the occurence of floating-point rounding, close to one.

## Kernel Naming Convention

The kernel names follow the pattern: `skl_softmax_<datatype>_<isa>`

where:

- `<datatype>`: further decomposed as `<type>[<axis-major>]`,
  where `<type>` is one of the [type specifiers](../README.md#type-specifier-convention) defined in the SKL API design document and denotes the floating-point type of the inputs and outputs,
  and `<axis-major>` is an optional specification denoting a 2D Softmax.
  It can be `r` for row-major storage, `c` for column-major storage, or absent for a 1D Softmax.
- `<isa>`: denotes the instruction set architecture extension(s) the kernel requires.


## Constraints

- Input and output arrays may overlap only for in-place computation, that is, when the output array is exactly the input array.
- For maximum performance, input and output arrays should be naturally aligned.
- The `beta` parameter must be greater than or equal to zero.


## Kernel List

### One-dimensional Softmax

- F32 APIs

```c
void skl_softmax_f32_zve32f(float *y, const float *x, float beta, size_t n);
void skl_softmax_f32_xsfvfexpa(float *y, const float *x, float beta, size_t n);
void skl_softmax_f32_xsfvfexp32e(float *y, const float *x, float beta, size_t n);
```

- F16 APIs

```c
void skl_softmax_f16_zvfh(_Float16 *y, const _Float16 *x,
                          _Float16 beta, size_t n);
void skl_softmax_f16_xsfvfexpa_zvfh(_Float16 *y, const _Float16 *x,
                                    _Float16 beta, size_t n);
void skl_softmax_f16_xsfvfexp16e(_Float16 *y, const _Float16 *x,
                                 _Float16 beta, size_t n);
```

- BF16 APIs

```c
void skl_softmax_bf16_zve32f(__bf16 *y, const __bf16 *x, __bf16 beta, size_t n);
void skl_softmax_bf16_zvfbfmin(__bf16 *y, const __bf16 *x, __bf16 beta, size_t n);
void skl_softmax_bf16_xsfvfbfa(__bf16 *y, const __bf16 *x, __bf16 beta, size_t n);
void skl_softmax_bf16_xsfvfexpa_zvfbfmin(__bf16 *y, const __bf16 *x,
                                         __bf16 beta, size_t n);`
void skl_softmax_bf16_xsfvfexpa_xsfvfbfa(__bf16 *y, const __bf16 *x,
                                         __bf16 beta, size_t n);
void skl_softmax_bf16_xsfvfbfexp16e_zvfbfmin(__bf16 *y, const __bf16 *x,
                                             __bf16 beta, size_t n);`
void skl_softmax_bf16_xsfvfbfexp16e_xsfvfbfa(__bf16 *y, const __bf16 *x,
                                             __bf16 beta, size_t n);
void skl_softmax_bf16_xsfvfexp32e_zvfbfmin(__bf16 *y, const __bf16 *x,
                                           __bf16 beta, size_t n);`
```

### Two-dimensional Softmax

The two-dimensional kernels add function parameters for row stride of the row-major input and output matrices and for the number of rows.

- F32 APIs

```c
void skl_softmax_f32r_zve32f(float *O, size_t rso, const float *A, size_t rsa,
                             float beta, size_t m, size_t n);
void skl_softmax_f32r_xsfvfexpa(float *O, size_t rso, const float *A, size_t rsa,
                                float beta, size_t m, size_t n);
void skl_softmax_f32r_xsfvfexp32e(float *O, size_t rso, const float *A, size_t rsa,
                                  float beta, size_t m, size_t n);
```

Two-dimensional kernels are not yet defined for F16 or BF16 datatypes or column-major storage.


### Phase-separation Kernels

For additional control over the computation of a Softmax, kernels are
defined for performing separate pieces of the overall computation,
sometimes called "phases":

- Phase 1: Determine input bias `B`,
- Phase 2: Compute exponentials and sum, `Eᵢ= exp(β(xᵢ-B)), S = sum(E)`
- Phase 3: Compute outputs `yᵢ = Eᵢ/ S`

In the kernels above, all three phases are executed as a whole, in one
form or another.  But in some situations it's necessary to have access
to internal values `B`, `S`, or possibly `E`, e.g. when the input is
partitioned.

To support such uses, additional kernels are provided that compute a
subset of internal/result values based on a subset of internal/input
values:

#### Computing `B`

```c
float skl_softmax_redmax_f32_zve32f (const float *x, size_t n);
```

This function computes the scalar maximum of the array `x`.  When used
as the input bias, the softmax is often described as "stable", in
that, for finite inputs, overflow of the intermediate exponentials is
avoided and underflow will be minimized.

It is possible to use other values for the input bias.  For example,
if a comfortable upper bound is known in advance, that value may be
used as a constant input bias instead.

#### Computing `S` and `E` from `B`

```c
float skl_softmax_expsum_f32_zve32f (float *E, const float *x,
                                     float beta, float B, size_t n);
```

This function computes `Eᵢ= exp(beta * (xᵢ- B))`, stores those values
to `E`, and returns their sum `S`.  The bias `B` may be a value
computed by `skl_softmax_redmax_f32_zve32f` etc, or some other value,
as desired.

If the exponential values themselves are not needed, NULL can be
passed for the `E` parameter.

#### Computing `S` and `B`

Alternatively, `S` and `B = max(x)` can be computed simultaneously.
This can be useful for reducing memory traffic, since both are
computed in a single traversal of the input.

```c
float skl_softmax_redmaxsumexp_f32_zve32f (float *B, const float *x,
                                           float beta, size_t n);
```

This function stores to `B` the maximum value of the input array and
returns the sum of exponentials `S = exp(beta * (xᵢ- B))`.

While the same could be computed using `skl_softmax_redmax_f32_zve32f`
followed by `skl_softmax_sumexp_f32_zve32f`, this function ensures
that the input array is traversed just once.  The downside is that
this function _cannot_ also compute `E`, the intermediate
exponentials.

#### Computing `y` from `E` and `S`

If intermediate values `E` are available, it's possible to compute
results with a bit less work, since these just need to be divided
by the exponential sum `S`:

```c
void skl_softmax_divc_f32_zve32f (float *y, const float *x,
                                  float c, size_t n);
```

Division here is done via multiplication by the reciprocal `1 / c`.

#### Computing `y` from `S` and `B`

If no intermediate `E` values are on hand, the result `y` can be
calculated from `S` and `B` directly:

```c
void skl_softmax_expdiv_f32_zve32f (float *y, const float *x,
                                    float beta, float B,
                                    float sum, size_t n);
```

This function computes `yᵢ = exp(beta * (xᵢ- B)) / sum`.

Because it requires computing exponentials, it would typically be
combined with `redmaxsumexp` in an effort to reduce memory traffic,
since otherwise the simple scaling of intermediate `E` values with
`divc` would be preferred.

#### Computing `E` from `B`

```c
void skl_softmax_exp_f32_zve32f (float *E, const float *x,
                                 float beta, float B, size_t n);
```

This function computes `Eᵢ = exp(beta * (xᵢ- B))`.

This is useful if `redmaxsumexp` is used in a tiling context, where
those intermediate exponentials are not available, but where the
exponentials `E` are desired rather than normalized results `y`.  In
that case this function allows for a two-pass implementation.

The exponentials `E` can be had from `expsum` in two passes also,
however, those `E` would need to be fixed up in a third pass once the
global input bias is determined.


#### Examples

A standard "three-pass" softmax can be computed with the following,
while allowing for caching of `B` and `S` values for later use:

```c
float B = skl_softmax_redmax_f32_zve32f (x, n);
float S = skl_softmax_expsum_f32_zve32f (y, x, beta, B, n);
skl_softmax_divc_f32_zve32f (y, y, S, n);
```

Or, with recomputing, as:

```c
float B = skl_softmax_redmax_f32_zve32f (x, n);
float S = skl_softmax_expsum_f32_zve32f (NULL, x, beta, B, n);
skl_softmax_expdiv_f32_zve32f (y, x, beta, B, S, n);
```

A "two-pass" softmax can be computed with the following:

```c
float B, S = skl_softmax_redmaxsumexp_f32_zve32f (&B, x, beta, n);
skl_softmax_expdiv_f32_zve32f (y, x, beta, B, S, n);
```

### Input Decomposition Kernels

It may sometime be desirable to split the inputs to a Softmax into
multiple pieces, blocks, or "tiles", either literally or conceptually.
For example, literally partitioning inputs to a Softmax amongst
processing threads, or conceptually as in a FlashAttention algorithm,
where inputs are never wholly materialized.

```c
void
skl_softmax_rebias_f32_zve32f (float *E, float *S, const float *s,
                               const float *b0, const float *b1,
                               float beta, size_t n);
```

This function accumulates into the partial sum `S`, calculated using the
bias `b0`, the new tile sum `s`, calculated with the bias `b1`.  The
returned sum has inherent bias `b1`.  It optionally stores the
exponential term used for scaling.

### Two-dimensional Phase-Separation Kernels

Similarly to the 1-dimensional APIs outlined above, extended to the
2-dimensional case:

1. Phase 1: Determine array of input biases `Bᵢ`.
2. Phase 2: Compute exponentials and sums, `Eᵢⱼ = exp(β(xᵢⱼ-Bᵢ)), S = sum(E)`
3. Phase 3: Compute output `yᵢⱼ = Eᵢⱼ/ Sᵢ`

The standard 2D row-wise softmax kernels above execute all phases as a
whole, outputting just `y`.  In some situations it's necessary to have
access to internal values `B`, `S`, or possibly `E`, e.g. when the
input is partitioned or the softmax operation is fused with other
operations.

To support such uses, additional kernels are provided that compute a
subset of internal/result values based on a subset of internal/input
values:

#### Computing `B`

When maximums are used as the input bias, the softmax is often
described as "stable", in that, for finite inputs, overflow of the
intermediate exponentials is avoided and underflow will be minimzed.

```c
void skl_softmax_redmax_f32r_zve32f (float *B, const float *A,
                                     size_t rsa, size_t m, size_t n);
```

This function computes row-wise maximums of the input matrix `A`.  The
input `A` has `m` rows, `n` columns, and row stride `rsa`.


#### Computing `S` and `E` from `B`

```c
void skl_softmax_expsum_f32r_zve32f (float *E, float *S,
                                     const float *A, size_t rsa,
                                     float beta,
                                     const float *B, size_t bs,
                                     size_t m, size_t n);
```

This function computes `Eᵢⱼ = exp(beta * (Aᵢⱼ - Bᵢ))`, stores those
values to `E`, and write row-wise sums to `S`.  The bias `B` may be
computed by `skl_softmax_redmax_f32r_zve32f` etc, or some other
values, as desired.

#### Computing `S` and `B`

Alternatively, `S` and `B = max(a)` can be computed simultaneously.
This can be useful for reducing memory traffic, since both are computed
in a single traversal of the input.

```c
void skl_softmax_redmaxsumexp_f32r_zve32f (float *B, float *S,
                                           const float *A, size_t rsa,
                                           float beta,
                                           size_t m, size_t n);
```

This function stores to `B` the row-wise maximum values of the input
matrix and stores the row-wise sums of exponentials `Sᵢ = exp(beta *
(Aᵢⱼ - Bᵢ))`.

While the same could be computed using `skl_softmax_redmax_f32r_zve32f`
followed by `skl_softmax_sumexp_f32r_zve32f`, this function ensures the
input array is traversed just once.  The downside is that this function
_cannot_ also compute `E`, the intermediate exponentials.

#### Computing `y` from `E` and `S`

If intermediate values E` are available, it's possible to compute
results with a bit less work, since these just need to be row-wise
divided by corresponding `S`.

```c
void skl_softmax_divc_f32r_zve32f (float *Y, size_t rsy,
                                   const float *E, size_t rse,
                                   const float *S,
                                   size_t m, size_t n);
```

This divides, via multiplication-by-reciprocal, row-wise elements of `E`
by the corresponding sum in `S`.

#### Computing `y` from `S` and `B`

If no intermediate exponential values are on hand, the result `y` can be
calculated from `S` and `B` directly:

```c
void skl_softmax_expdiv_f32r_zve32f (float *Y, size_t rsy,
                                     const float *A, size_t rsa,
                                     float beta,
                                     const float *B, size_t bs,
                                     const float *S,
                                     size_t m, size_t n);
```

The function computes the equivalent of `yᵢⱼ = exp(beta * (aᵢⱼ - Bᵢ)) /
Sᵢ`.  It may choose to to use either a multiplication-by-reciprocal
approach or a logarithmic approach, depending on the sizes of the input,
and output, matrix.

Because it requires computing exponentials, it would typically be used
following `redmaxsumexp`, since otherwise the simple scaling of
intermediate `E` values from `expsum` with `divc` would be preferred.

#### Examples

A standard "three-pass" 2D softmax can be computed with the following,
while allowing for caching of `B` and `S` values for later use:

```c
float *B = malloc (m * sizeof(float));
float *S = malloc (m * sizeof(float));
skl_softmax_redmax_f32r_zve32f (B, a, rsa, m, n);
skl_softmax_expsum_f32r_zve32f (y, S, a, beta, B, 1, rsa, m, n);
skl_softmax_divc_f32r_zve32f (y, y, S, rsa, m, n);
```

Or, with recomputing, as:

```c
skl_softmax_redmax_f32r_zve32f (B, a, rsa, m, n);
skl_softmax_expsum_f32r_zve32f (NULL, S, a, beta, B, 1, rsa, m, n);
skl_softmax_expdiv_f32r_zve32f (y, a, beta, B, 1, rsa, m, n);
```

An "unstable" two-pass softmax can be accomplished with:

```c
float b = 0.0f;
skl_softmax_expsum_f32r_zve32f (y, S, a, beta, &b, 0, rsa, m, n);
skl_softmax_divc_f32r_zve32f (y, y, S, rsa, m, n);
```

A "two-pass" softmax can be computed with the following:

```c
skl_softmax_redmaxsumexp_f32r_zve32f (B, S, a, beta, rsa, m, n);
skl_softmax_expdiv_f32r_zve32f (y, a, beta, B, S, rsa, m, n);
```
