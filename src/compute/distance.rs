//! Squared distances between every row of one matrix and every row of another, and many small
//! products in one stage.
//!
//! A squared distance is the sum, over the columns in increasing order from `+0`, of the square of
//! the difference of the two rows' elements: each difference, each square and each addition rounded to
//! f32. Those are the bits a program gets that subtracts one row from the other, multiplies the
//! difference by itself and takes `sumRows`, and every instantiation gives them: no multiplication is
//! fused with an addition here under either numerical mode. The sum is never negative and is `+0` for
//! two equal rows, which the form `|x|^2 + |y|^2 - 2xy` promises of neither: its error is a rounding of
//! the squared lengths, however near each other the rows are.
use crate::compute::kernels::{Element, Isa};

/// Rows of `y` whose distances from one row of `x` are summed at once. Each sum is a chain of
/// additions that wait for each other, and independent chains overlap, as the row sums' do.
const ACROSS: usize = 8;
/// The most columns a group of `y`'s rows is turned on the stack for: a column of the group side by
/// side, which every row of `x` then reads as one vector where it would gather the group's rows from
/// where they lie, once for each of its own.
const TURNED: usize = 64;

/// The squared distance between two rows of as many columns.
#[inline(always)]
fn apart(from: &[Element], to: &[Element]) -> f32 {
    let mut sum = 0.0f32;
    for (a, b) in from.iter().zip(to) {
        let apart = f32::from_le_bytes(*a) - f32::from_le_bytes(*b);
        sum += apart * apart;
    }
    sum
}

/// Writes to `out` the squared distance from each `cols`-wide row of `x` to each of `y`: a row of
/// `out` for each row of `x`, a column for each row of `y`.
#[inline(always)]
fn squared_distances_body(x: &[Element], y: &[Element], cols: usize, out: &mut [Element]) {
    // Rows of no columns are no distance apart, and how many there are is not theirs to say.
    if cols == 0 {
        out.fill(0.0f32.to_le_bytes());
        return;
    }
    let others = y.len() / cols;
    if others == 0 {
        return;
    }
    if cols <= TURNED {
        let mut turned = [[0.0f32; ACROSS]; TURNED];
        let turned = &mut turned[..cols];
        let mut first = 0;
        while first < others {
            // Lanes past the last row repeat it: their sums are worked out and dropped.
            let width = ACROSS.min(others - first);
            let to: [&[Element]; ACROSS] =
                std::array::from_fn(|lane| &y[(first + lane.min(width - 1)) * cols..][..cols]);
            // A row at a time, so that no column is looked for past a row's end.
            for (lane, row) in to.iter().enumerate() {
                for (side, value) in turned.iter_mut().zip(*row) {
                    side[lane] = f32::from_le_bytes(*value);
                }
            }
            for (row, from) in x.chunks_exact(cols).enumerate() {
                let mut sums = [0.0f32; ACROSS];
                for (here, side) in from.iter().zip(turned.iter()) {
                    let here = f32::from_le_bytes(*here);
                    for lane in 0..ACROSS {
                        let apart = here - side[lane];
                        sums[lane] += apart * apart;
                    }
                }
                for (slot, sum) in out[row * others + first..][..width].iter_mut().zip(sums) {
                    *slot = sum.to_le_bytes();
                }
            }
            first += width;
        }
        return;
    }
    for (from, out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(others)) {
        let (groups, rest) = out.as_chunks_mut::<ACROSS>();
        let mut first = 0;
        for group in groups {
            let to: [&[Element]; ACROSS] = std::array::from_fn(|lane| &y[(first + lane) * cols..][..cols]);
            let mut sums = [0.0f32; ACROSS];
            #[allow(clippy::needless_range_loop)] // The same column of every lane, in increasing order.
            for col in 0..cols {
                let here = f32::from_le_bytes(from[col]);
                for lane in 0..ACROSS {
                    let apart = here - f32::from_le_bytes(to[lane][col]);
                    sums[lane] += apart * apart;
                }
            }
            for (slot, sum) in group.iter_mut().zip(sums) {
                *slot = sum.to_le_bytes();
            }
            first += ACROSS;
        }
        for (slot, index) in rest.iter_mut().zip(first..) {
            *slot = apart(from, &y[index * cols..][..cols]).to_le_bytes();
        }
    }
}

fn squared_distances_baseline(x: &[Element], y: &[Element], cols: usize, out: &mut [Element]) {
    squared_distances_body(x, y, cols, out);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Element, squared_distances_body};
    #[target_feature(enable = "avx2")]
    pub(super) fn squared_distances(x: &[Element], y: &[Element], cols: usize, out: &mut [Element]) {
        squared_distances_body(x, y, cols, out);
    }
}

/// The squared distances from each row of `x` to each row of `y` on `isa`, both lying whole and in
/// order. FMA is never used here, so all instantiations agree bit for bit.
pub(crate) fn squared_distances(x: &[Element], y: &[Element], cols: usize, out: &mut [Element], isa: Isa) {
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: availability was just asserted, and both x86 instantiations include AVX2.
        Isa::Avx2 | Isa::Fma => unsafe { x86::squared_distances(x, y, cols, out) },
        _ => squared_distances_baseline(x, y, cols, out),
    }
}
