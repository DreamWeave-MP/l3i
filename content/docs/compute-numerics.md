+++
title = "The numbers of @dream/compute"
description = "The specification of every result @dream/compute gives: formats and rounding, strict and fast execution, the order of every sum, NaN, zero, infinity and subnormal values, the accuracy of softmax and normalization, and what the tests must prove."
weight = 91

[extra]
kind = "guide"
+++

This page decides what a correct result is. Where a kernel, the reference interpreter, a comment or
a test disagrees with it, that is the bug, and being faster or closer to the true value does not
excuse it. A change to this page is a change of behavior, and needs its own reason.

## Formats and rounding

A tensor's elements are IEEE 754 binary32 (`f32`), stored little-endian. Some operations compute in
binary64 (`f64`) and say so. "Rounded" always means to the nearest value, ties to even. Every `+`,
`-`, `*`, `/` and `sqrt` below is one IEEE operation with one rounding, in the format named. Nothing
is computed in a wider format, fused or reordered unless this page says so.

`u` is `2^-24`, the largest relative error of one `f32` rounding that stays in the normal range. A
rounding into the subnormal range is instead off by at most `2^-150`, half the smallest subnormal.

The engine needs the floating-point environment Rust assumes: rounding to nearest, with subnormals
kept. A host thread that turns on flush-to-zero or denormals-are-zero must turn them off around a
run. With them on, nothing on this page is promised.

## Strict and fast

`compile` (`Numeric::Strict`) gives the one result this page defines, the same bits on every CPU, in
every memory layout, with prepared weights or without, and however many workers share the work. The
engine may compute anything in any way that gives those bits. Each output of a strict program of
several has the bits its expression's own program gives.

`compileFast` (`Numeric::Fast`) may do two more things, and no others:

1. **Fuse.** `a * b + c`, between elements or inside a matrix product, may round once, as
   `fma(a, b, c)`. `a:mul(b):sub(constant(c))` may too, as `fma(a, b, -c)`, for a constant or an operand that folds to one. No other subtraction may.
2. **Reorder a long dot product.** An element of a matrix product whose inner dimension is at least
   64 may add its terms in another fixed order.

A value that is an output of the program is rounded where it is given, and what reads it reads it
rounded, so a product that is one is not fused into a sum.

Which it does depends on the CPU, the shapes, the layout, whether weights were prepared and how the
work was shared. The same call with the same inputs, layouts and workers on the same CPU gives the
same bits again. Row operations (the row reductions, `squaredDistances`, `softmax`, `rmsNorm` and `layerNorm`) and
everything said here about NaN are the same in both modes.

## Operations

`x[i, j]` is row `i`, column `j`. Broadcasting comes first: a dimension of one repeats to the other
operand's size, and each output element is then computed from its own pair as if the repeated
elements were stored. It changes no value.

| Operation | Each element of a strict result |
|---|---|
| `constant(c)` | `c`, rounded to `f32` |
| `a:add(b)` | `a + b`, in `f32` |
| `a:mul(b)` | `a * b`, in `f32` |
| `a:sub(b)`, `a:div(b)` | `a - b` and `a / b`, in `f32` |
| `x:scale(k)` | `x * k`, in `f32`, with `k` rounded to `f32` first |
| `x:relu()` | `+0` if `x <= 0`, otherwise `x` |
| `a:min(b)`, `a:max(b)` | NaN if either is, otherwise the lesser or the greater. `min` takes `-0` to be less than `+0`, and `max` agrees |
| `x:clamp(least, most)` | `min(max(x, least), most)`, so `most` where the bounds cross |
| `x:abs()` | `x` with its sign bit cleared |
| `x:sqrt()` | `sqrt(x)`, in `f32` |
| `x:rsqrt()` | `1 / sqrt(x)`, two roundings in `f32` |
| `a:where(c, b)` | `a` where `c > 0`, otherwise `b`: for a zero of either sign and for NaN |
| `x:exp()`, `x:log()`, `x:sigmoid()`, `x:tanh()`, `x:silu()`, `x:gelu()` | [below](#the-approximated-operations) |
| `a:matmul(b)` | `s = +0`, then `s = s + a[i, k] * b[k, j]` for `k` in increasing order: the product rounded, then the sum |
| `a:matmulEach(b, n)` | what `matmul` gives for the pair of matrices its row is in |
| `x:squaredDistances(y)` | `s = +0`, then `d = x[i, k] - y[j, k]` and `s = s + d * d` for `k` in increasing order: three roundings in `f32` |
| `x:sumRows()` | `s = +0`, then `s = s + x[i, j]` for `j` in increasing order, in `f32` |
| `x:meanRows()` | `x:sumRows()` divided by the number of columns, in `f32`: one more rounding |
| `x:maxRows()`, `x:minRows()` | NaN if the row has one, otherwise the greatest or the least, with `-0` less than `+0` |
| `x:argmaxRows()`, `x:argminRows()` | the column, from 0, of the first NaN, or with none of the first greatest or least element, with the two zeros equal |
| `x:topRows(n)` | the `n` foremost of the row: NaN first, then from the greatest down, with equal elements, the two zeros among them, in column order |
| `x:logSumExpRows()` | [below](#the-logarithm-of-a-sum-of-exponentials) |
| `x:softmax()` | [below](#softmax) |
| `x:rmsNorm(e)`, `x:layerNorm(e)` | [below](#normalization) |
| `x:transpose()` | the bits of `x[j, i]` |
| `t:gather(n)` | the bits of `t[n[i], j]` |
| `a:concatRows(b)`, `x:sliceRows(f, c)` | the bits of `a`'s rows and then `b`'s, and of `x[f + i, j]` |
| `x:scatterAdd(n, rows)` | `s = +0`, then `s = s + x[r, j]` for each `r` with `n[r] = i`, in increasing order, in `f32` |

A row number names a row if it is a whole number from 0 to one less than the number of rows, `-0`
among them. Any other, NaN included, fails the run, which is an error and not a value.

An empty sum or product is `+0`. No term is skipped because a factor is zero: `0 * inf` is NaN.

### Four-lane sums

Softmax, normalization and `logSumExpRows` add `f64` values in four lanes. `sum4(t)` is:

```text
lane[0..4] = +0
for j in increasing order: lane[j mod 4] = lane[j mod 4] + t[j]
((lane[0] + lane[1]) + lane[2]) + lane[3]
```

### Softmax

For each row, in this order:

1. If any element is NaN, every result is NaN.
2. If `c` elements are `+inf`, each of those gives `1 / c`, divided in `f64` and rounded to `f32`.
   The others give `+0`.
3. If every element is `-inf`, every result is `+0`.
4. Otherwise `m` is the row's largest element, and in `f64`:

```text
e[j] = exp(x[j] - m)
d    = sum4(e)
p[j] = e[j] / d, rounded to f32
```

`exp` is the function [below](#the-exponential), not the platform's. The division is a division.
Multiplying by `1 / d` rounds twice where this rounds once, and gives other bits for some inputs.

### Normalization

`n` is the row's width, and `e` is a finite `f64` above zero. In `f64`:

```text
mean = sum4(x) / n         for layerNorm, and +0 for rmsNorm
v    = sum4((x[j] - mean) * (x[j] - mean)) / n
y[j] = (x[j] - mean) / sqrt(v + e), rounded to f32
```

### The exponential

For `-708 <= x <= 708`, every step is `f64`, in the order written:

```text
q = x * 0x1.71547652b82fep+0 + 6755399441055744
k = q - 6755399441055744
r = (x - k * 0x1.62e42feep-1) - k * 0x1.a39ef35793c76p-33
r2 = r * r,  r4 = r2 * r2
low    = (1/2!  + r * 1/3!)  + r2 * (1/4!  + r * 1/5!)
middle = (1/6!  + r * 1/7!)  + r2 * (1/8!  + r * 1/9!)
high   = (1/10! + r * 1/11!) + r2 * (1/12! + r * 1/13!)
tail(x)  = r + r2 * (low + r4 * (middle + r4 * high))
scale(x) = 2^k
exp(x)   = (1 + tail(x)) * scale(x)
```

Each `1/n!` is that quotient rounded to `f64`, and no step is fused. Softmax takes `exp(x)` as `+0`
for `x` below `-104`.

### The approximated operations

Each is computed in `f64` from the element `x` and rounded to `f32` once, at the end. `hold(x, l)` is
`l` where `x > l`, `-l` where `x < -l`, and otherwise `x`. `E(x)` is `exp(x)`, `T(x)` is `tail(x)` and
`S(x)` is `scale(x)`, from above.

| Operation | Result, before it is rounded |
|---|---|
| `exp` | `E(hold(x, 104))` |
| `sigmoid` | `1 / (1 + E(hold(-x, 104)))` |
| `tanh` | `x` where `x` is a zero. Otherwise `t / (t + 2)`, where `t = S(w) * T(w) + (S(w) - 1)` and `w = 2 * hold(x, 20)` |
| `silu` | `-0` where `x < -120`. Otherwise `x / (1 + E(hold(-x, 120)))` |
| `gelu` | `-0` where `w > 120`. Otherwise `x / (1 + E(hold(w, 120)))`, where `w = -0x1.9884533d43651p+0 * (x + 0x1.6e4e26d4801f7p-5 * ((x * x) * x))` |

`log` is `-inf` at either zero, NaN below zero and `+inf` at `+inf`. Otherwise `x = m * 2^e` exactly,
with `e` an integer and `m` at least `0x1.6a09ep-1` and less than twice that, and:

```text
s = (m - 1) / (m + 1),  z = s * s,  z2 = z * z,  z4 = z2 * z2
low    = (1/3  + z * 1/5)  + z2 * (1/7  + z * 1/9)
middle = (1/11 + z * 1/13) + z2 * (1/15 + z * 1/17)
high   = 1/19 + z * 1/21
p      = 2 * s + (2 * s) * (z * (low + z4 * (middle + z4 * high)))
log(x) = e * 0x1.62e42feep-1 + (p + e * 0x1.a39ef35793c76p-33)
```

`gelu` is the tanh approximation, `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`, written so that
nothing cancels below zero.

### The logarithm of a sum of exponentials

`m` is what `maxRows` gives. If it is NaN or an infinity, that is the result. Otherwise, in `f64`:

```text
e[j] = exp(x[j] - m), or +0 where x[j] - m is below -104
m + log(sum4(e)), rounded to f32
```

`log` is the function above, before its rounding to `f32`.

## Gradients

A gradient is an expression, so its bits are whatever the operations below give it under the rules
above. There is nothing else to its arithmetic, and these rules are as much the specification as a
kernel's.

The operations that the value is made of are numbered depth first, each after what it reads, its
operands in the order they are written. Each has an adjoint. The value's is the seed, or `1`. From the
last number to the first, each operation adds a part to the adjoint of each operand, in the order of
the table. An adjoint is the first part it is given, and then `adjoint:add(part)` for each part after.

In the table `y` is the operation and `g` its adjoint, repeated to the shape of `y` wherever a row
needs whole rows: in `matmul`, `matmulEach` and `squaredDistances`, and where rows are moved. The part
of an elementwise operand that was itself repeated is repeated the same way before it is summed, as
below the table. Anywhere else an adjoint of one column is used as it is, so in `layerNorm` its mean is
that column. Arithmetic groups from the left unless it is written otherwise. `0` and `1` are constants.

| Operation | Part given to each operand |
|---|---|
| `a + b` | `g` to each |
| `a - b` | `g` to `a`, `g * -1` to `b` |
| `a * b` | `g * b` to `a`, `g * a` to `b` |
| `a / b` | `g / b` to `a`, `g * y / b * -1` to `b` |
| `min(a, b)` | with `f = b - a`: `g:where(f, 0)` to `a`, `0:where(f, g)` to `b`. `max` has `f = a - b` |
| `relu(a)` | `g:where(a, 0)` |
| `clamp(a, l, h)` | `0:where(l - a, 0:where(a - h, g))` |
| `abs(a)` | `g:where(a, (g * -1):where(a * -1, 0))` |
| `a:where(c, b)` | `g:where(c, 0)` to `a`, `0:where(c, g)` to `b`, nothing to `c` |
| `sqrt(a)` | `g * 0.5 / y` |
| `rsqrt(a)` | `g * y * y * y * -0.5` |
| `exp(a)`, `log(a)` | `g * y`, and `g / a` |
| `sigmoid(a)` | `g * y * (1 - y)` |
| `tanh(a)` | `g * (1 - y * y)` |
| `silu(a)` | `g * s * (1 + a * (1 - s))`, where `s = sigmoid(a)` |
| `gelu(a)` | `g * (s + a * s * (1 - s) * ((1 + q * T) * C))`, where `q = a * a`, `s = sigmoid((a + a * q * K) * C)`, `C` is `0x3fcc422a` as bits, `K` is `0.044715` in `f32` and `T` is `3 * K` in `f32` |
| `matmul(a, b)` | `g:matmul(b:transpose())` to `a`, `a:transpose():matmul(g)` to `b` |
| `matmulEach` | as `matmul`, pair by pair, the parts one above another |
| `squaredDistances(a, b)` | `(a * g:sumRows() - g:matmul(b)) * 2` to `a`. The same to `b` with `a` and `b` exchanged and `g` transposed |
| `sumRows(a)` | `g` |
| `meanRows(a)` | `g / k`, for `k` columns |
| `maxRows(a)` | with `t = 0:where(y - a, 1)`: `g * t / t:sumRows()`. `minRows` has `t = 0:where(a - y, 1)` |
| `logSumExpRows(a)` | `g * a:softmax()` |
| `softmax(a)` | with `w = g * y`: `w - y * w:sumRows()` |
| `rmsNorm(a, e)` | `(g - y * (g * y):meanRows()) / s`, where `s = sqrt((a * a):meanRows() + e)` and `e` is rounded to `f32` |
| `layerNorm(a, e)` | `(g - y * (g * y):meanRows() - g:meanRows()) / s`, where `d = a - a:meanRows()` and `s = sqrt((d * d):meanRows() + e)` |
| `transpose(a)` | `g:transpose()` |
| `t:gather(n)` | `g:scatterAdd(n, rows)` to `t` |
| `x:scatterAdd(n, rows)` | `g:gather(n)` to `x` |
| `a:concatRows(b)` | the rows of `g` that each had |
| `x:sliceRows(f, c)` | `g`, with rows of `+0` above and below it |
| `argmaxRows`, `argminRows`, and any row number | nothing |
| `topRows` | refused: it has no gradient |

An elementwise operand that was repeated to the shape of `y` is given the sum of its part over what
was repeated, as `sumRows` adds: over the columns first, and then over the rows. What the value is not
made of has a gradient of `+0`.

No bound is promised for a gradient beyond those of the operations it is made of. The tests hold each
rule to the slope of the exact function.

## Losses and optimizer steps

These are expressions too. Each is the operations here, in this order, and `mean(v)` is
`v:meanRows():transpose():meanRows()`: a matrix of one row needs only the first of those, a matrix of
one column is turned first and needs only the last, and one element is its own mean.

| Call | Operations |
|---|---|
| `x:softplus()` | `(x * 0.5 + m * 0.5) + log(1 + exp(m * -1))`, where `m = abs(x)` |
| `x:crossEntropy(t)` | `mean((t * (x:logSumExpRows() - x)):sumRows())` |
| `x:logisticLoss(t)` | `mean(x:softplus() - x * t)` |
| `x:meanSquaredError(t)` | `mean(d * d)`, where `d = x - t` |
| `w:sgd(g, rate)` | `w - g * rate` |
| `w:momentum(g, v, rate, m)` | `v' = v * m + g`, and `w - v' * rate` |
| `w:adamw(g, f, s, step, rate, decay, b1, b2, e)` | below |

`adamw` gives `f'`, `s'` and the next weight:

```
f' = f * b1 + g * (1 - b1)
s' = s * b2 + g * g * (1 - b2)
d  = f' / short(b1) / (sqrt(s' / short(b2)) + e)
w' = w - (d + w * decay) * rate

short(b) = t * -2 / (1 - t)        where t = tanh(step * h)
short(0) = 1
```

`1 - b1`, `1 - b2` and `h` are worked once, when the expression is made. The first two are differences
in `f32`. `h` is half of the natural logarithm of `b`, which is worked in `f64` by the sequence `log`
uses and rounded to `f32` once, after it is halved. The host's own logarithm is never used, because
nothing says which bits it gives. With a `decay` of zero `w * decay` is not added.

## Integer products

`dotInt8`, `dotInt4`, `matvecInt8`, `matvecInt4` and a prepared matrix's `matvecInto` have the same bits
on every machine. They are not
operations of a program, and strict and fast modes do not apply to them.

A sum of products is exact, in whole numbers, whatever its length. Each element of `matvecInt8` and
`matvecInt4` is then worked in `f64`, and `matvecInto` gives the bits of whichever its matrix was prepared
for:

```text
sum * (scale * inputScale), rounded to f32
```

The two scales are multiplied first. Both are positive and finite, and so is their product unless it
rounds to zero, or the call is refused. Nothing here is therefore a NaN. An element is an infinity where
it is past the largest `f32`. A sum of zero gives `+0`, and a negative sum whose element rounds to zero
gives `-0`.

With `s` and `i` the scales given, an element is within `0.50001` ulp of `sum * s * i`, where that and
`s * i` are normal. That says nothing about what quantizing the weights and the input lost.

## Spectra

`rfft` and `magnitudes` have the same bits on every machine. They are not operations of a program, and
strict and fast modes do not apply to them.

A row of `n` samples `x[0]` to `x[n-1]` is transformed in `f64`, every operation rounded, none fused:

1. `z[r(t)] = (x[t], +0)`, where `r(t)` is the `log2(n)` bits of `t` in reverse order.
2. For `h = 1, 2, 4, ... n/2`, for every `s` that is a multiple of `2h` and every `j` from `0` to
   `h - 1`, do the three assignments below, with `a = z[s + j]`, `b = z[s + j + h]` and
   `w = (c(j, 2h), -s(j, 2h))`, each written as its real and imaginary part.
3. Bin `k`, from `0` to `n/2`, is `z[k]`, each part rounded to `f32`.

```text
t            = (b.re * w.re - b.im * w.im, b.re * w.im + b.im * w.re)
z[s + j]     = (a.re + t.re, a.im + t.im)
z[s + j + h] = (a.re - t.re, a.im - t.im)
```

`c(k, n)` and `s(k, n)` are the cosine and sine of `2 pi k / n`. The first of these that fits gives them,
where `q` is `n/4`:

| Where | `c(k, n)` | `s(k, n)` |
|---|---|---|
| `k = 0` | `1` | `0` |
| `k = q` | `0` | `1` |
| `k = q/2` | `0x1.6a09e667f3bcdp-1` | the same |
| `k > q` | `-s(k - q, n)` | `c(k - q, n)` |
| `k > q/2` | `s(q - k, n)` | `c(q - k, n)` |
| elsewhere | `C(a * a)` | `a * S(a * a)` |

Here `a = 0x1.921fb54442d18p+2 * (k / n)`. `S` has the ten coefficients `u[0] = 1`,
`u[i+1] = -u[i] / ((2i + 2) * (2i + 3))`, and `C` the eleven `v[0] = 1`,
`v[i+1] = -v[i] / ((2i + 1) * (2i + 2))`. Both are worked by Horner's rule from the highest power,
beginning from zero.

**A row with a NaN or an infinity among its samples gives the one NaN in both parts of every bin.** No bin
of it is known. The other rows are not touched by it. A row of finite samples never gives a NaN. It can
give an infinity, where a bin is past the largest `f32`.

`magnitudes` gives `sqrt(re * re + im * im)`, in `f64` and rounded to `f32` once. A NaN in either part
gives the one NaN, whatever the other part is. Otherwise an infinity gives `+inf`.

A part of a bin is within `(log2(n) + 2) * 2^-50 * sum(|x|)` of the exact transform before it is rounded
to `f32`.

## Random fills

A fill has the same bits on every machine. It is not an operation of a program, and strict and fast
modes do not apply to it.

Element `i` of a fill takes word `i % 4` of block `counter + floor(i / 4)`. The block is
Philox4x32-10, as its authors publish it, of the 128-bit counter whose words from the least are the low
and the high half of the block's number, then `0` for `uniform` or `1` for `normal`, then `0`. The key's
words are the low and the high half of the seed. All that follows is in `f64`, with the arguments
converted from `f32`, and the element is the result rounded to `f32` once.

`uniform` gives `least + (most - least) * (floor(word / 256) * 2^-24)`.

`normal` gives `mean + deviation * z`. With `p = (word + 0.5) * 2^-32` and `q = p - 0.5`:

```text
z = q * A(r) / B(r)            where |q| <= 0.425, with r = 0.180625 - q * q
z = C(r) / D(r), or its negation where q < 0, and otherwise, with r = sqrt(-ln(t)) - 1.6
                               and t = p where q < 0, and 1 - p elsewhere
```

`A` and `B` are the first pair of polynomials of Wichura's algorithm AS 241, routine PPND16, and `C` and
`D` the second, with the coefficients as published. Each is worked by Horner's rule from the highest
power and begins from zero. `ln(x)` writes `x = m * 2^e` with `m` from `1` up to `2`, and where `m`
exceeds `sqrt(2)`, rounded to `f64`, halves it and raises `e` by one. Then, with `s = (m - 1) / (m + 1)`:

```text
ln(x) = e * 0x1.62e42fefa39efp-1 + (2 * s) * (1 + 1/3 s^2 + 1/5 s^4 + ... + 1/19 s^18)
```

where the sum is worked by Horner's rule in `s * s` in the same way. This is not the function `log` uses.

A fill never gives a NaN. One whose mean or deviation is near the limit of `f32` may give an infinity,
where the exact value rounds to one.

## Special values

### NaN

There is one arithmetic NaN: quiet, positive, with an empty payload. Its bits are `0x7fc00000`, and
in memory its bytes are `00 00 c0 7f`.

**An operation that computes gives that NaN and no other**, whether the NaN came from an input or
from the arithmetic, and whatever the sign, payload or signaling bit of the one that came in. That is
every operation except the next group, in both modes. `constant` is one that computes, and so is
every operation that looks at a value to choose one: `abs`, `min`, `max`, `clamp`, `where`, `maxRows`,
`minRows` and `topRows` give the one NaN even where what they chose was another.

**An operation that moves elements keeps their bits**, signaling NaNs included: `transpose`,
`gather`, `concatRows`, `sliceRows`, a view,
a program that returns a slot, importing a tensor, `prepareLeft`, `prepareRight` and `read`.
A checkpoint keeps them too, when it is saved and when it is loaded.

CPUs disagree about the NaN they make: `inf - inf` is `0xffc00000` on x86-64 and `0x7fc00000` on
AArch64, and which operand's payload survives depends on the order they were given in. Whether a
result *is* NaN never depends on a payload, so the engine may leave other NaNs in values no one can
see.

### Zero, infinity and subnormals

- Zeros keep the sign IEEE 754 gives them. A sum starts at `+0`, so a sum of zeros is `+0`, whatever
  their signs. `relu(-0)` is `+0`.
- `x / 0` is an infinity with the sign IEEE 754 gives it, and `0 / 0` is NaN. `sqrt(-0)` is `-0`, so
  `rsqrt(-0)` is `-inf`. Either root of anything less than zero is NaN.
- `exp` is `+0` at `-inf`, `+inf` at `+inf` and `1` at either zero. `sigmoid` is `+0` and `1` at the
  infinities. `tanh` is `-1` and `1` there and gives a zero back with its sign. `silu` and `gelu` are
  `-0` at `-inf`, `+inf` at `+inf`, and give a zero back with its sign.
- Infinities follow IEEE 754. An `f32` result past the largest finite value is an infinity. It is
  not an error, and neither is NaN.
- Subnormal inputs and results are kept and never flushed. A product or sum that falls below the
  smallest normal value rounds to a subnormal or to zero.

## Accuracy

These bounds are against exact arithmetic on the given inputs, never against the other mode.
Everything in this section is for finite inputs.

**One operation.** `add`, `sub`, `mul`, `div`, `scale`, `sqrt` and the fused `a * b + c` are the exact
result rounded once: within half an ulp, which is at most `u` times the result plus `2^-150`, unless
it overflows. `rsqrt` rounds twice and is within 1.5 ulp. `min`, `max`, `clamp`, `abs`, `relu` and
`where` are exact.

**The approximated operations.** Each is within `0.500001` ulp of the exact function of `x`, so it is
the nearest `f32` unless the exact value lies within a few parts in `2^29` of a rounding midpoint.
That is relative to the function in the table, so `gelu`'s is not a bound on its distance from the
error function it stands for. The `f64` steps are a few `f64` ulps off at most. The tests check the
bound against another library's `f64` functions, over random bit patterns and every `f32` near one.

**A sum of products.** For one element of a matrix product with inner dimension `k`, let
`A` be the exact sum of `|a[i] * b[i]|` and `g = k * u / (1 - k * u)`. While `k * u < 1` and
`(1 + g) * (A + k * 2^-150)` is at most the largest finite `f32`, the result is finite, and

```text
|result - exact| <= g * A + (1 + g) * k * 2^-150
```

in **both** modes: strict order is one of the orders this covers. `sumRows` over `k` columns has the
same bound with `A` the sum of `|x[j]|`, and needs no second term, because adding two `f32` values
never loses a bit below the smallest subnormal. So does each element of a `scatterAdd`, with `k` the
number of updates its row is given.

**A squared distance.** No term is negative, so nothing cancels. With `k` columns, `D` the exact squared
distance and `h = (k + 2) * u / (1 - (k + 2) * u)`, the result is within `h * D + (1 + h) * k * 2^-150`
of `D`, while `(1 + h) * (D + k * 2^-150)` is at most the largest finite `f32`. The first part is
relative to the distance itself.

**A mean.** `meanRows` over `k` columns is within `((1 + g) * (1 + u) - 1) * A / k + 2^-150` of the
exact mean, with `A` and the condition of `sumRows`. The sum can overflow where the mean would not.

The bounds of sums, products and means are absolute. When terms cancel, the exact sum can be far smaller than `A`, and the
relative error can then be anything. The second term is underflow: the smallest subnormal times `0.5`
is exactly `2^-150` and rounds to zero, which no multiple of `A` allows for.

A strict and a fast result are each this close to the exact one, so they can be twice that apart.

**Softmax.** For a row of up to `2^20` finite elements, each probability is within one `f32` ulp of
the exact one. The steps in `f64` add less than `2^-10` ulp to the half ulp of the last rounding, so
nearly every result is the correctly rounded one. The strict result is what the steps give, even
where the correctly rounded value is its neighbor. The limit follows from the number of roundings;
the tests check widths up to 257.

**Normalization.** For finite rows and `e` in the normal `f64` range, each result is within one `f32`
ulp of the exact one, or within `1e-9` of it where the row's mean cancels almost all of `x[j]`. The
tests check this for widths up to 257.

**The logarithm of a sum of exponentials.** For a row of finite elements of magnitude at most `M`, the
result is within `0.500001` ulp plus `2^-49 * (M + 1)` of the exact one. The second part only matters
where the greatest element and the logarithm nearly cancel. The tests check widths up to 65.

`maxRows`, `minRows`, `argmaxRows`, `argminRows` and `topRows` are exact.

**The exponential.** On `[-104, 0]` it is within one `f64` ulp of `e^x`.

### Fast mode outside the bound

Fast mode always gives a defined kind of result, even where the bound does not apply:

- If a term is NaN (a NaN factor, or zero times an infinity), or terms include both infinities, the
  result is NaN.
- If terms include one kind of infinity, and the finite terms alone meet the bound's condition, the
  result is that infinity.
- If only the bound's condition fails, partial sums can overflow, and where they do depends on the
  order. The result is what its own order gives: a finite value, an infinity or NaN. For 64 terms of
  `f32::MAX` with alternating signs, the strict result is `0`, because each pair cancels, and a fast
  result can be NaN, because lanes overflow apart.
- The sign of a zero result is only promised when every term is exactly zero, and it is then `+0`.

A fast run reads and writes the same memory, raises the same errors and has the same limits as a
strict one, whatever the values.

## What the tests must prove

Three kinds of test answer three questions. None of them stands in for another.

1. **Specification.** Fixtures with their results written out as bits, worked out from this page.
   They include rounding midpoints, every special value and sums whose order shows.
2. **Equivalence.** Every strict path gives the reference interpreter's bits: baseline, AVX2 and
   AArch64, contiguous and strided, prepared or not, at every tail length, with one worker or many,
   by a kept route or the general one. NaN is compared by its bits like anything else. The reference
   interpreter follows this page step by step and is never an optimized path.
3. **Accuracy.** Oracles that share no arithmetic with the engine, exact or in double-double, check
   the bounds above. They never decide which bits are right.

A kernel that agrees with the reference has passed the second and neither of the others. A result
closer to the true value than the one defined here is still wrong in a strict program.

## Adding an operation

An operation is not finished until this page says:

- its formula, with the format of every step, the order of every sum, and where it rounds
- whether it computes or moves elements, which decides its NaN
- its results for zeros of each sign, infinities, NaN, subnormals and empty shapes
- how far it can be from the exact result, and against what that is measured
- what fast mode may change, which is nothing unless it says so

It also needs fixtures of all three kinds. Code generated from a program, and an expression folded to
a constant, must give the strict bits. Luau from `Program::native_source` is one of those paths, and it
refuses by name what it cannot give them for. The shader is not: it refuses any program whose values
could leave the integers `f32` holds exactly.
