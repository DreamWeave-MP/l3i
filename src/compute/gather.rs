//! Rows moved by number: the kernels of `gather` and `scatterAdd`. A row number is an f32 like any
//! other element. Nothing here allocates, and all of it is copies and f32 additions in a fixed order.
//! A number that names no row fails the run, and each kernel checks every number before it writes.
use crate::Result;
use crate::compute::error;
use crate::compute::kernels::Element;

/// What a run raises when a row number names no row, having written nothing to its output.
pub(crate) const NO_ROW: &str = "a row number names no row";

/// Nothing, if each of `count` numbers names a row of `rows`, and otherwise the refusal a run gives.
pub(crate) fn all_named(indices: impl Fn(usize) -> f32, count: usize, rows: usize) -> Result<()> {
    if (0..count).all(|n| named(indices(n), rows).is_some()) { Ok(()) } else { Err(error(NO_ROW)) }
}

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
/// `row`. Index `n` of `count` is `indices(n)`. If any names no row, nothing is written.
pub(crate) fn gather(
    indices: impl Fn(usize) -> f32,
    count: usize,
    rows: usize,
    cols: usize,
    mut row: impl FnMut(usize, &mut [Element]),
    out: &mut [Element],
) -> Result<()> {
    all_named(&indices, count, rows)?;
    // No columns is no elements, and a chunk has to have some.
    if cols == 0 {
        return Ok(());
    }
    for (n, out) in out.chunks_exact_mut(cols).enumerate() {
        // Every number was just found to name a row.
        if let Some(from) = named(indices(n), rows) {
            row(from, out);
        }
    }
    Ok(())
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
/// names no row, nothing is written.
pub(crate) fn scatter_add(
    indices: impl Fn(usize) -> f32,
    count: usize,
    rows: usize,
    cols: usize,
    mut add: impl FnMut(usize, &mut [Element]),
    out: &mut [Element],
) -> Result<()> {
    all_named(&indices, count, rows)?;
    out.fill(0.0f32.to_le_bytes());
    for n in 0..count {
        let Some(to) = named(indices(n), rows) else { continue };
        add(n, &mut out[to * cols..][..cols]);
    }
    Ok(())
}
