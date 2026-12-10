//! Rows moved by number: the kernels of `gather` and `scatterAdd`. A row number is an f32 like any
//! other element. Nothing here allocates, and all of it is copies and f32 additions in a fixed order.
use crate::compute::kernels::Element;

/// The row of `rows` that an index names: a whole number from zero to one less than `rows`, a zero
/// of either sign among them. A NaN, a fraction, a negative number and one past the last row name
/// none.
#[inline]
#[must_use]
pub fn named(index: f32, rows: usize) -> Option<usize> {
    // Whatever `rows` rounds to, no f32 lies from `rows` up to it, so an index under it is under
    // `rows`. A whole number that small converts exactly.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    (index >= 0.0 && index < rows as f32 && index.trunc() == index).then_some(index as usize)
}

/// Each `cols`-wide row of `out` is the row of a table of `rows` rows that its index names, copied by
/// `row`, or NaNs where its index names none. Index `n` is `indices(n)`.
pub(crate) fn gather(
    indices: impl Fn(usize) -> f32,
    rows: usize,
    cols: usize,
    mut row: impl FnMut(usize, &mut [Element]),
    out: &mut [Element],
) {
    // No columns is no elements, and a chunk has to have some.
    if cols == 0 {
        return;
    }
    for (n, out) in out.chunks_exact_mut(cols).enumerate() {
        match named(indices(n), rows) {
            Some(from) => row(from, out),
            None => out.fill(f32::NAN.to_le_bytes()),
        }
    }
}

/// Adds each element of `update` to the element of `sums` in its column, rounded. A plain loop: eight
/// columns at once in a block of their own measured slower on a row of twelve, as the row reductions'
/// blocks did.
#[inline(always)]
pub(crate) fn add_row(sums: &mut [Element], update: &[Element]) {
    for (sum, update) in sums.iter_mut().zip(update) {
        *sum = (f32::from_le_bytes(*sum) + f32::from_le_bytes(*update)).to_le_bytes();
    }
}

/// `out`, of `rows` rows of `cols` columns, is every row of `count` updates added to the row its index
/// names: from `+0`, one update after another in the updates' own order, each addition rounded.
/// `add(n, sums)` adds update `n` to the row of sums it is given, a column at a time. If any index
/// names no row, every element is NaN.
pub(crate) fn scatter_add(
    indices: impl Fn(usize) -> f32,
    count: usize,
    rows: usize,
    cols: usize,
    mut add: impl FnMut(usize, &mut [Element]),
    out: &mut [Element],
) {
    if (0..count).any(|n| named(indices(n), rows).is_none()) {
        out.fill(f32::NAN.to_le_bytes());
        return;
    }
    out.fill(0.0f32.to_le_bytes());
    for n in 0..count {
        let Some(to) = named(indices(n), rows) else { continue };
        add(n, &mut out[to * cols..][..cols]);
    }
}
