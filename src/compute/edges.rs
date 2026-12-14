//! Tiny programs against memory they may not touch. Every operand here ends at a page that can't be read, or
//! starts just after one, and every output likewise, so a vector that reaches one element too far is a crash
//! and not a lucky read. Each size runs with numbers alone and then with a NaN made or given in every lane.
#![allow(clippy::cast_precision_loss)]
use crate::compute::kernels::ARITHMETIC_NAN;
use crate::compute::*;
use std::sync::Arc;

/// Pages with one that can't be touched on each side.
struct Walled {
    start: *mut u8,
    page: usize,
    pages: usize,
}
impl Walled {
    fn new(bytes: usize) -> Self {
        // SAFETY: asks for a number and nothing else.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let pages = bytes.div_ceil(page).max(1);
        let (length, flags) = ((pages + 2) * page, libc::MAP_PRIVATE | libc::MAP_ANON);
        // SAFETY: a new private mapping, wherever the system puts it.
        let whole = unsafe { libc::mmap(std::ptr::null_mut(), length, libc::PROT_NONE, flags, -1, 0) };
        assert_ne!(whole, libc::MAP_FAILED);
        // SAFETY: the pages between the first and the last are inside the mapping, and nothing else has them.
        let start = unsafe { whole.cast::<u8>().add(page) };
        // SAFETY: as above.
        assert_eq!(unsafe { libc::mprotect(start.cast(), pages * page, libc::PROT_READ | libc::PROT_WRITE) }, 0);
        Self { start, page, pages }
    }
    /// The last `bytes` of the pages if `last`, or the first.
    fn slice(&mut self, bytes: usize, last: bool) -> &mut [u8] {
        let room = self.pages * self.page;
        assert!(bytes <= room);
        // SAFETY: inside the pages that can be read and written, which came zeroed and which this borrows.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(if last { room - bytes } else { 0 }), bytes) }
    }
    fn holding(values: &[f32], last: bool) -> Self {
        let mut made = Self::new(values.len() * 4);
        for (slot, value) in made.slice(values.len() * 4, last).as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *slot = value.to_le_bytes();
        }
        made
    }
}
impl Drop for Walled {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made, which nothing borrows any more.
        unsafe { libc::munmap(self.start.sub(self.page).cast(), (self.pages + 2) * self.page) };
    }
}

fn domain() -> Arc<Domain> {
    Domain::new(1 << 12, 1 << 12)
}
fn bits(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|element| u32::from_le_bytes(*element)).collect()
}
/// `program` over `inputs` by each way in, each output walled: views, whole buffers, and the general path
/// with each instantiation that gives this mode's bits.
fn every_way(program: &Program, shapes: &[Shape], inputs: &[Vec<f32>], want: &[f32], label: &str) {
    let want: Vec<u32> = want.iter().map(|value| value.to_bits()).collect();
    let (budget, bytes) = (Budget::new(1 << 24), want.len() * 4);
    for last in [false, true] {
        let mut held: Vec<Walled> = inputs.iter().map(|values| Walled::holding(values, last)).collect();
        let slices: Vec<&[u8]> =
            held.iter_mut().zip(inputs).map(|(walled, values)| &*walled.slice(values.len() * 4, last)).collect();
        let views: Vec<View<'_>> =
            slices.iter().zip(shapes).map(|(slice, shape)| View::contiguous(slice, *shape).unwrap()).collect();
        let mut out = Walled::new(bytes);
        program.run_into(&views, out.slice(bytes, last), &budget).unwrap();
        assert_eq!(bits(out.slice(bytes, last)), want, "{label}, walled last: {last}");
        let mut out = Walled::new(bytes);
        if let Some(ran) = program.run_whole(&slices, out.slice(bytes, last), &budget) {
            ran.unwrap();
            assert_eq!(bits(out.slice(bytes, last)), want, "{label} from buffers, walled last: {last}");
        }
    }
}
fn fuses(numeric: Numeric) -> bool {
    numeric == Numeric::Fast && Isa::detect_fast() == Isa::Fma
}
fn step(sum: f32, a: f32, b: f32, fused: bool) -> f32 {
    if fused { a.mul_add(b, sum) } else { sum + a * b }
}
fn one_nan(value: f32) -> f32 {
    if value.is_nan() { ARITHMETIC_NAN } else { value }
}
fn numbers(count: usize, seed: usize) -> Vec<f32> {
    (0..count).map(|i| ((i * 37 + seed * 11) % 97) as f32 * 0.043 - 2.1).collect()
}

#[test]
fn every_short_loop_stays_inside_its_operands_and_settles_a_nan_in_every_lane() {
    type Scalar = fn([f32; 3], bool) -> f32;
    let domain = domain();
    for count in 1..=40usize {
        let shape = Shape::Matrix(1, count);
        let slot = |id| Expr::slot(id, shape, domain.clone()).unwrap();
        let number = |value| Expr::constant(value, domain.clone()).unwrap();
        let (x, y, z) = (slot(0), slot(1), slot(2));
        let cases: [(&str, Expr, usize, Scalar); 6] = [
            ("a sum", x.add(&y).unwrap(), 2, |[x, y, _], _| x + y),
            ("a rectified sum", x.add(&y).unwrap().relu().unwrap(), 2, |[x, y, _], _| {
                let sum = x + y;
                if sum <= 0.0 { 0.0 } else { sum }
            }),
            ("a scale", x.mul(&number(0.75)).unwrap(), 1, |[x, ..], _| x * 0.75),
            ("a product and a sum", x.mul(&y).unwrap().add(&z).unwrap(), 3, |[x, y, z], fused| step(z, x, y, fused)),
            ("three steps", x.add(&y).unwrap().relu().unwrap().mul(&z).unwrap(), 3, |[x, y, z], _| {
                let sum = x + y;
                (if sum <= 0.0 { 0.0 } else { sum }) * z
            }),
            (
                "a polynomial",
                x.mul(&number(0.5)).unwrap().add(&number(-0.25)).unwrap().mul(&x).unwrap().add(&number(0.125)).unwrap(),
                1,
                |[x, ..], fused| step(0.125, step(-0.25, x, 0.5, fused), x, fused),
            ),
        ];
        for (name, graph, slots, scalar) in cases {
            for numeric in [Numeric::Strict, Numeric::Fast] {
                let program = graph.compile_with(numeric).unwrap();
                assert!(program.keeps_its_loop() || program.keeps_its_stages().is_some(), "{name} of {count}");
                let clean: Vec<Vec<f32>> = (0..slots).map(|slot| numbers(count, slot + 1)).collect();
                // A NaN with a sign and a payload in each place of each input in turn, after none at all.
                for at in std::iter::once(None).chain((0..slots * count).map(Some)) {
                    let mut inputs = clean.clone();
                    if let Some(at) = at {
                        inputs[at / count][at % count] = f32::from_bits(0xffc1_2345);
                    }
                    let read = |slot: usize, i: usize| inputs.get(slot).map_or(0.0, |values| values[i]);
                    let want: Vec<f32> = (0..count)
                        .map(|i| one_nan(scalar([read(0, i), read(1, i), read(2, i)], fuses(numeric))))
                        .collect();
                    let label = format!("{name} of {count} {numeric:?}, a NaN at {at:?}");
                    every_way(&program, &vec![shape; slots], &inputs, &want, &label);
                }
            }
        }
    }
}

#[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
fn product(m: usize, k: usize, n: usize) {
    let domain = domain();
    let shapes = [Shape::Matrix(m, k), Shape::Matrix(k, n)];
    let slot = |id: usize| Expr::slot(id, shapes[id], domain.clone()).unwrap();
    let graph = slot(0).matmul(&slot(1)).unwrap();
    let (a, b) = (numbers(m * k, 1), numbers(k * n, 2));
    for numeric in [Numeric::Strict, Numeric::Fast] {
        let program = graph.compile_with(numeric).unwrap();
        let check = |a: &[f32], b: &[f32], label: &str| {
            let mut want = vec![0.0f32; m * n];
            for (at, slot) in want.iter_mut().enumerate() {
                let (i, j) = (at / n, at % n);
                *slot = one_nan((0..k).fold(0.0, |sum, p| step(sum, a[i * k + p], b[p * n + j], fuses(numeric))));
            }
            let label = format!("{m}x{k}x{n} {numeric:?} {label}");
            every_way(&program, &shapes, &[a.to_vec(), b.to_vec()], &want, &label);
        };
        check(&a, &b, "of numbers");
        // Infinity times zero is a NaN with its sign set, in one element of the product and no other.
        for at in 0..m * n {
            let (mut a, mut b, p) = (a.clone(), b.clone(), at % k);
            a[at / n * k + p] = f32::INFINITY;
            for j in 0..n {
                b[p * n + j] = if j == at % n { 0.0 } else { 1.0 };
            }
            check(&a, &b, &format!("with a NaN made at {at}"));
        }
        for (side, count) in [(0, m * k), (1, k * n)] {
            for at in [0, count / 2, count - 1] {
                let mut operands = [a.clone(), b.clone()];
                operands[side][at] = f32::from_bits(0x7f80_0001);
                check(&operands[0], &operands[1], &format!("with a NaN in operand {side} at {at}"));
            }
        }
    }
}
#[test]
fn every_tiny_product_stays_inside_its_operands_and_settles_a_nan_in_every_element() {
    for m in 1..=5 {
        for k in 1..=5 {
            for n in 1..=5 {
                product(m, k, n);
            }
        }
    }
    for (m, k, n) in [(8, 12, 4), (8, 12, 12), (6, 3, 16), (13, 2, 33), (4, 9, 40), (7, 5, 9), (12, 4, 17), (3, 33, 6)]
    {
        product(m, k, n);
    }
}
#[test]
fn every_row_stays_inside_its_operands_and_settles_a_nan_in_every_element() {
    for n in 1..=74 {
        for k in [1, 2, 3, 12] {
            product(1, k, n);
        }
    }
}
#[test]
fn every_column_stays_inside_its_operands_and_settles_a_nan_in_every_element() {
    for m in 1..=34 {
        for k in [1, 3, 4, 5, 7, 8, 9, 12, 13] {
            product(m, k, 1);
        }
    }
}
/// A product with a row added to each of its rows, rectified, or both: what one kernel does while the sums
/// are in its registers gives the bits that each step over a whole result gives.
#[test]
fn every_tiny_layer_stays_inside_its_operands_and_settles_a_nan_in_every_element() {
    let domain = domain();
    for (m, k) in [(1, 1), (1, 5), (2, 3), (3, 2), (4, 1), (5, 4), (7, 3), (8, 2), (9, 5), (13, 2)] {
        for n in 1..=26 {
            let shapes = [Shape::Matrix(m, k), Shape::Matrix(k, n), Shape::Matrix(1, n)];
            let slot = |id: usize| Expr::slot(id, shapes[id], domain.clone()).unwrap();
            let product = slot(0).matmul(&slot(1)).unwrap();
            let graphs = [
                ("a bias", product.add(&slot(2)).unwrap(), true, false),
                ("a bias, given first", slot(2).add(&product).unwrap(), true, false),
                ("a bias and a rectifier", product.add(&slot(2)).unwrap().relu().unwrap(), true, true),
                ("a rectifier", product.relu().unwrap(), false, true),
            ];
            // About half the sums are negative, and one that is -0 has to come out of a rectifier as +0.
            let clean = [numbers(m * k, 1), numbers(k * n, 2), numbers(n, 3)];
            for (name, graph, biased, rectified) in graphs {
                for numeric in [Numeric::Strict, Numeric::Fast] {
                    let program = graph.compile_with(numeric).unwrap();
                    let inputs = if biased { 3 } else { 2 };
                    for at in std::iter::once(None).chain((0..n).map(Some)) {
                        let mut given = clean.clone();
                        if let Some(at) = at {
                            given[if biased { 2 } else { 1 }][at] = f32::from_bits(0xff81_2345);
                        }
                        let [a, b, bias] = &given;
                        let want: Vec<f32> = (0..m * n)
                            .map(|at| {
                                let (i, j) = (at / n, at % n);
                                let sum =
                                    (0..k).fold(0.0, |sum, p| step(sum, a[i * k + p], b[p * n + j], fuses(numeric)));
                                let sum = if biased { sum + bias[j] } else { sum };
                                one_nan(if rectified && sum <= 0.0 { 0.0 } else { sum })
                            })
                            .collect();
                        let label = format!("{m}x{k}x{n} {numeric:?} and {name}, a NaN at {at:?}");
                        every_way(&program, &shapes[..inputs], &given[..inputs], &want, &label);
                    }
                }
            }
        }
    }
}
/// Rows of every short length, through the kernels that keep a few in registers: the reference's bits, for
/// numbers near and far apart, masked elements, infinities and a NaN in every place.
#[test]
fn every_short_row_is_summed_and_mapped_as_the_reference_does() {
    let domain = domain();
    let special = [f32::NEG_INFINITY, f32::INFINITY, f32::from_bits(0xff81_2345), 0.0, -0.0, 300.0, -300.0, 1e-42];
    for rows in [1, 2, 3, 7, 8, 9] {
        for cols in 1..=34 {
            let shape = Shape::Matrix(rows, cols);
            let x = Expr::slot(0, shape, domain.clone()).unwrap();
            let (near, far) = (numbers(rows * cols, cols), numbers(rows * cols, rows));
            let mut cases = vec![near.clone(), far.iter().map(|value| value * 60.0).collect()];
            cases.extend(special.map(|value| vec![value; rows * cols]));
            for at in 0..cols {
                for value in special {
                    let mut given = near.clone();
                    given[(rows - 1) * cols + at] = value;
                    cases.push(given);
                }
            }
            for (name, graph) in [("softmax", x.softmax().unwrap()), ("sums", x.sum_rows().unwrap())] {
                let program = graph.compile().unwrap();
                for (nth, given) in cases.iter().enumerate() {
                    let want: Vec<f32> = given
                        .chunks(cols)
                        .flat_map(|row| match name {
                            "sums" => vec![one_nan(row.iter().fold(0.0, |sum, value| sum + value))],
                            _ => {
                                let mut out = vec![0.0; cols];
                                let mut scratch = vec![0.0; super::reduction::softmax_scratch(cols)];
                                super::reduction::softmax(row, &mut out, &mut scratch);
                                out
                            }
                        })
                        .collect();
                    every_way(
                        &program,
                        &[shape],
                        std::slice::from_ref(given),
                        &want,
                        &format!("{name} {rows}x{cols}, {nth}"),
                    );
                }
            }
        }
    }
}
/// Whole buffers of any other number or length are left to the checked path, and nothing is written.
#[test]
fn a_route_from_buffers_refuses_every_length_but_its_own() {
    let domain = domain();
    let matrix = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let cases = [
        ("a loop", matrix(0, 2, 3).add(&matrix(1, 2, 3)).unwrap(), vec![6, 6], 6),
        ("a product", matrix(0, 2, 3).matmul(&matrix(1, 3, 4)).unwrap(), vec![6, 12], 8),
        ("stages", matrix(0, 2, 3).matmul(&matrix(1, 3, 4)).unwrap().softmax().unwrap(), vec![6, 12], 8),
        ("sums", matrix(0, 2, 3).sum_rows().unwrap(), vec![6], 2),
    ];
    for (name, graph, sizes, size) in cases {
        let program = graph.compile().unwrap();
        let budget = Budget::new(1 << 20);
        let inputs: Vec<Vec<u8>> = sizes.iter().map(|count| vec![0u8; count * 4]).collect();
        let mut out = vec![0xa5u8; size * 4 + 4];
        let whole: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        let longer: Vec<u8> = vec![0; 64 * 4];
        for at in 0..whole.len() {
            for bytes in [0, sizes[at] * 4 - 4, sizes[at] * 4 - 1, sizes[at] * 4 + 1, sizes[at] * 4 + 4] {
                let mut other = whole.clone();
                other[at] = &longer[..bytes];
                assert!(program.run_whole(&other, &mut out[..size * 4], &budget).is_none(), "{name} {at} {bytes}");
            }
        }
        let more: Vec<&[u8]> = whole.iter().copied().chain([whole[0]]).collect();
        assert!(program.run_whole(&whole[1..], &mut out[..size * 4], &budget).is_none(), "{name}: too few");
        assert!(program.run_whole(&more, &mut out[..size * 4], &budget).is_none(), "{name}: too many");
        assert!(program.run_whole(&whole, &mut out[..size * 4 - 4], &budget).is_none(), "{name}: a short output");
        assert!(program.run_whole(&whole, &mut out, &budget).is_none(), "{name}: a long output");
        assert!(out.iter().all(|byte| *byte == 0xa5), "{name}: a route not taken wrote");
        assert!(program.run_whole(&whole, &mut out[..size * 4], &budget).unwrap().is_ok(), "{name}");
    }
}
