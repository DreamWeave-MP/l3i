//! Losses and the steps of optimizers against their formulas worked in f64, the losses' gradients
//! against the slopes of those formulas, and a network trained to the same bits every way.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
use super::batched::mixed;
use super::outputs::{Given, every_way};
use super::rowwise::{domain, slot};
use super::tests::isas;
use crate::compute::kernels::CHUNK;
use crate::compute::*;

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().map(|value| f64::from(*value)).collect()
}
/// Each of `got` within `bound` of what it is `want`ed to be, taken against one more than its size.
fn close(got: &[f32], want: &[f64], bound: f64, name: &str) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        assert!((f64::from(*got) - want).abs() <= bound * (1.0 + want.abs()), "{name} at {at}: {got} for {want}");
    }
}
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn each_loss_is_its_formula_and_has_its_slope() {
    let domain = domain();
    for (rows, cols) in [(5, 4), (1, 6), (7, 1), (1, 1), (2, 9)] {
        let (count, name) = (rows * cols, format!("{rows}x{cols}"));
        let mut scores = mixed(count, 3);
        // A score of zero, where each piece softplus is made of has its corner, and scores far past
        // where e to them overflows an f32.
        scores[0] = 0.0;
        if count > 3 {
            (scores[1], scores[2]) = (200.0, -200.0);
        }
        // Targets from zero to one, which are weights as much as chances: a row of them sums to
        // anything, and the second row to nothing.
        let mut targets: Vec<f32> = mixed(count, 5).iter().map(|value| value.abs() / 4.0).collect();
        targets[0] = 0.25;
        if rows > 1 {
            targets[cols..2 * cols].fill(0.0);
        }
        let (s, t) = (wide(&scores), wide(&targets));
        let (x, y) = (slot(0, rows, cols, &domain), slot(1, rows, cols, &domain));
        let given: [Given<'_>; 2] = [(&scores, rows, cols), (&targets, rows, cols)];
        let both = |loss: &Expr| every_way(&[loss, &loss.gradient(&x).unwrap()], &given, Numeric::Strict);

        let (mut loss, mut slope) = (0.0, vec![0.0; count]);
        for row in 0..rows {
            let (scores, targets) = (&s[row * cols..][..cols], &t[row * cols..][..cols]);
            let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|score| (score - most).exp()).sum();
            let weight: f64 = targets.iter().sum();
            for col in 0..cols {
                loss += targets[col] * (most + total.ln() - scores[col]) / rows as f64;
                slope[row * cols + col] = ((scores[col] - most).exp() / total * weight - targets[col]) / rows as f64;
            }
        }
        let got = both(&x.cross_entropy(&y).unwrap());
        close(&got[0], &[loss], 1.0e-5, &format!("crossEntropy {name}"));
        close(&got[1], &slope, 1.0e-5, &format!("crossEntropy's gradient {name}"));

        let loss = (0..count).map(|at| softplus(s[at]) - s[at] * t[at]).sum::<f64>() / count as f64;
        let slope: Vec<f64> = (0..count).map(|at| (sigmoid(s[at]) - t[at]) / count as f64).collect();
        let got = both(&x.logistic_loss(&y).unwrap());
        close(&got[0], &[loss], 1.0e-5, &format!("logisticLoss {name}"));
        close(&got[1], &slope, 1.0e-6, &format!("logisticLoss's gradient {name}"));
        // At a score of zero the sigmoid is a half, though the absolute value there passes nothing.
        assert_eq!(got[1][0], (0.25 / count as f64) as f32, "logisticLoss's gradient at zero, {name}");

        let loss = (0..count).map(|at| (s[at] - t[at]).powi(2)).sum::<f64>() / count as f64;
        let slope: Vec<f64> = (0..count).map(|at| 2.0 * (s[at] - t[at]) / count as f64).collect();
        let got = both(&x.mean_squared_error(&y).unwrap());
        close(&got[0], &[loss], 1.0e-5, &format!("meanSquaredError {name}"));
        close(&got[1], &slope, 1.0e-5, &format!("meanSquaredError's gradient {name}"));

        // Softplus itself, and its slope from a seed of ones: the sigmoid.
        let x = slot(0, rows, cols, &domain);
        let soft = x.softplus().unwrap();
        let ones = Expr::constant(1.0, domain.clone()).unwrap();
        let slopes = soft.gradients(&[&x], Some(&ones)).unwrap().pop().unwrap();
        let got = every_way(&[&soft, &slopes], &given[..1], Numeric::Strict);
        close(&got[0], &s.iter().map(|x| softplus(*x)).collect::<Vec<_>>(), 1.0e-6, &format!("softplus {name}"));
        close(&got[1], &s.iter().map(|x| sigmoid(*x)).collect::<Vec<_>>(), 1.0e-6, &format!("softplus's slope {name}"));
        assert_eq!((got[0][0], got[1][0]), (std::f32::consts::LN_2, 0.5), "softplus at zero, {name}");
        if count > 3 {
            assert_eq!(
                (got[0][1], got[0][2], got[1][1], got[1][2]),
                (200.0, 0.0, 1.0, 0.0),
                "softplus far out, {name}"
            );
        }
    }
}

#[test]
fn a_smaller_value_that_takes_an_exponential_is_worked_once() {
    let domain = domain();
    let (x, row, one) = (slot(0, 8, 12, &domain), slot(1, 1, 12, &domain), slot(1, 1, 1, &domain));
    let last = slot(2, 1, 1, &domain);
    let half = Expr::constant(0.5, domain.clone()).unwrap();
    let (whole, across, single) = (mixed(96, 61), mixed(12, 63), [0.75f32]);
    let (with_row, with_one): ([Given<'_>; 2], [Given<'_>; 2]) =
        ([(&whole, 8, 12), (&across, 1, 12)], [(&whole, 8, 12), (&single, 1, 1)]);
    let with_both: [Given<'_>; 3] = [(&whole, 8, 12), (&across, 1, 12), (&single, 1, 1)];
    let tanh = |of: &Expr| of.map(Map::Tanh).unwrap();
    let cases: [(&str, Expr, &[Given<'_>], usize); 6] = [
        // A row's tangent, and what is made of one element's exponential, are stages before the loop
        // that repeats them.
        ("a row's tangent", x.add(&tanh(&row)).unwrap(), &with_row, 2),
        (
            "one element's exponential",
            x.mul(&one.scale(0.5).unwrap().map(Map::Exp).unwrap().add(&half).unwrap()).unwrap(),
            &with_one,
            2,
        ),
        // What costs no more than the loop does is worked in it, as a tangent of the loop's own shape
        // is, and the exponential of a constant is a constant.
        ("a row doubled", x.add(&row.scale(2.0).unwrap().relu().unwrap()).unwrap(), &with_row, 1),
        ("a tangent of the loop's shape", tanh(&x).add(&row).unwrap(), &with_row, 1),
        ("a constant's exponential", x.add(&half.map(Map::Exp).unwrap()).unwrap().mul(&row).unwrap(), &with_row, 1),
        // What reads a stage's result is no dearer for it: the element's tangent is a stage, and the
        // row times it is worked in the loop.
        ("a row times one element's tangent", x.add(&row.mul(&tanh(&last)).unwrap()).unwrap(), &with_both, 2),
    ];
    for (name, graph, given, stages) in cases {
        let program = graph.compile().unwrap();
        assert_eq!(program.dump().lines().filter(|line| line.starts_with("stage ")).count(), stages, "{name}");
        // Where a value is worked changes no bit of it: the reference works each step whole.
        every_way(&[&graph], given, Numeric::Strict);
    }
}

#[test]
fn each_optimizer_follows_its_recurrence() {
    let domain = domain();
    let (rows, cols, count) = (3, 4, 12);
    let matrix = |id| slot(id, rows, cols, &domain);
    let one = |id| slot(id, 1, 1, &domain);
    let rate_at = |step: usize| 0.01 * (1 + step % 3) as f32;

    // Gradient descent, plain and with momentum, over steps whose gradient and rate both change.
    let (w, g, v) = (matrix(0), matrix(1), matrix(2));
    let plain = w.sgd(&g, &one(2)).unwrap();
    let (rolled, velocity) = w.momentum(&g, &v, &one(3), 0.9).unwrap();
    let (mut weights, mut heavy, mut speed) = (mixed(count, 41), mixed(count, 41), vec![0.0f32; count]);
    for step in 1..=12 {
        let (gradient, rate) = (mixed(count, 100 + step as u32), [rate_at(step)]);
        let r = f64::from(rate[0]);
        let want: Vec<f64> = wide(&weights).iter().zip(wide(&gradient)).map(|(w, g)| w - r * g).collect();
        let got =
            every_way(&[&plain], &[(&weights, rows, cols), (&gradient, rows, cols), (&rate, 1, 1)], Numeric::Strict);
        close(&got[0], &want, 1.0e-6, &format!("sgd, step {step}"));
        weights.clone_from(&got[0]);

        let next: Vec<f64> = wide(&speed).iter().zip(wide(&gradient)).map(|(v, g)| f64::from(0.9f32) * v + g).collect();
        let want: Vec<f64> = wide(&heavy).iter().zip(&next).map(|(w, v)| w - r * v).collect();
        let given: [Given<'_>; 4] =
            [(&heavy, rows, cols), (&gradient, rows, cols), (&speed, rows, cols), (&rate, 1, 1)];
        let got = every_way(&[&rolled, &velocity], &given, Numeric::Strict);
        close(&got[0], &want, 1.0e-6, &format!("momentum's weight, step {step}"));
        close(&got[1], &next, 1.0e-6, &format!("momentum's velocity, step {step}"));
        (heavy, speed) = (got[0].clone(), got[1].clone());
    }

    // AdamW as usually set, with nothing kept of the first mean and no decay, and with nothing kept
    // of the second. Each step is worked in f64 from the f32 state the step before left.
    let sets = [
        AdamW::default(),
        AdamW { decay: 0.0, beta1: 0.0, beta2: 0.5, epsilon: 1.0e-3 },
        AdamW { decay: 0.25, beta1: 0.5, beta2: 0.0, epsilon: 1.0e-6 },
    ];
    for set in sets {
        let (w, g, m, s) = (matrix(0), matrix(1), matrix(2), matrix(3));
        let [next, first, second] = w.adamw(&g, &m, &s, &one(4), &one(5), &set).unwrap();
        let (mut weights, mut firsts, mut seconds) = (mixed(count, 43), vec![0.0f32; count], vec![0.0f32; count]);
        let (b1, b2) = (f64::from(set.beta1), f64::from(set.beta2));
        let (keep1, keep2) = (f64::from(1.0 - set.beta1), f64::from(1.0 - set.beta2));
        for step in 1..=30 {
            let (gradient, counted, rate) = (mixed(count, 200 + step as u32), [step as f32], [rate_at(step)]);
            let power = i32::try_from(step).unwrap();
            let (short1, short2) = (1.0 - b1.powi(power), 1.0 - b2.powi(power));
            let (mut want, mut want1, mut want2) = (vec![0.0; count], vec![0.0; count], vec![0.0; count]);
            for at in 0..count {
                let (w, g) = (f64::from(weights[at]), f64::from(gradient[at]));
                want1[at] = b1 * f64::from(firsts[at]) + keep1 * g;
                want2[at] = b2 * f64::from(seconds[at]) + keep2 * g * g;
                let moved = (want1[at] / short1) / ((want2[at] / short2).sqrt() + f64::from(set.epsilon));
                want[at] = w - f64::from(rate[0]) * (moved + f64::from(set.decay) * w);
            }
            let given: [Given<'_>; 6] = [
                (&weights, rows, cols),
                (&gradient, rows, cols),
                (&firsts, rows, cols),
                (&seconds, rows, cols),
                (&counted, 1, 1),
                (&rate, 1, 1),
            ];
            let got = every_way(&[&next, &first, &second], &given, Numeric::Strict);
            let name = format!("adamw {set:?}, step {step}");
            close(&got[0], &want, 2.0e-6, &name);
            close(&got[1], &want1, 1.0e-6, &name);
            close(&got[2], &want2, 1.0e-6, &name);
            (weights, firsts, seconds) = (got[0].clone(), got[1].clone(), got[2].clone());
        }
    }
}

#[test]
fn a_loss_or_a_step_is_refused_where_its_operands_do_not_fit() {
    let domain = domain();
    let (w, row, one) = (slot(0, 3, 4, &domain), slot(1, 1, 4, &domain), slot(2, 1, 1, &domain));
    let refused = |result: crate::Result<Expr>, message: &str| {
        assert!(result.unwrap_err().to_string().contains(message), "{message}");
    };
    // An operand that would only repeat to the other's shape is not taken for it.
    refused(w.cross_entropy(&row), "crossEntropy takes targets in the shape of the scores");
    refused(w.logistic_loss(&one), "logisticLoss takes labels in the shape of the scores");
    refused(w.mean_squared_error(&row), "meanSquaredError takes targets in the shape of the values");
    refused(w.sgd(&row, &one), "sgd takes a gradient in the shape of the weight");
    refused(w.sgd(&w, &row), "sgd takes a rate of one element");
    let velocity = |result: crate::Result<(Expr, Expr)>| result.map(|(weight, _)| weight);
    refused(velocity(w.momentum(&row, &w, &one, 0.9)), "momentum takes a gradient in the shape of the weight");
    refused(velocity(w.momentum(&w, &row, &one, 0.9)), "momentum takes a velocity in the shape of the weight");
    refused(velocity(w.momentum(&w, &w, &w, 0.9)), "momentum takes a rate of one element");
    for kept in [-0.5, f32::NAN, f32::INFINITY] {
        refused(velocity(w.momentum(&w, &w, &one, kept)), "momentum keeps a part of the velocity that is zero or more");
    }
    assert!(w.momentum(&w, &w, &one, 0.0).is_ok() && w.momentum(&w, &w, &one, 1.5).is_ok());
    let set = AdamW::default();
    let adamw = |g: &Expr, m: &Expr, s: &Expr, step: &Expr, rate: &Expr, set: AdamW| {
        w.adamw(g, m, s, step, rate, &set).map(|[weight, ..]| weight)
    };
    refused(adamw(&row, &w, &w, &one, &one, set), "adamw takes a gradient in the shape of the weight");
    refused(adamw(&w, &row, &w, &one, &one, set), "adamw takes its means in the shape of the weight");
    refused(adamw(&w, &w, &row, &one, &one, set), "adamw takes its means in the shape of the weight");
    refused(adamw(&w, &w, &w, &row, &one, set), "adamw takes a step of one element");
    refused(adamw(&w, &w, &w, &one, &row, set), "adamw takes a rate of one element");
    for beta in [1.0, -0.1, 1.5, f32::NAN] {
        let message = "adamw keeps a part of each mean from zero up to one";
        refused(adamw(&w, &w, &w, &one, &one, AdamW { beta1: beta, ..set }), message);
        refused(adamw(&w, &w, &w, &one, &one, AdamW { beta2: beta, ..set }), message);
    }
    for less in [-1.0e-9, f32::NAN, f32::INFINITY] {
        let message = "adamw takes an epsilon and a decay that are zero or more";
        refused(adamw(&w, &w, &w, &one, &one, AdamW { epsilon: less, ..set }), message);
        refused(adamw(&w, &w, &w, &one, &one, AdamW { decay: less, ..set }), message);
    }
    assert!(adamw(&w, &w, &w, &one, &one, AdamW { decay: 0.0, beta1: 0.0, beta2: 0.0, epsilon: 0.0 }).is_ok());
    // A loss of no elements has no mean, and is refused as a mean of no columns is.
    let none = slot(0, 0, 4, &domain);
    assert!(none.mean_squared_error(&none).is_err() && none.cross_entropy(&none).is_err());
    // An expression of another domain is refused as anywhere.
    let other = slot(1, 3, 4, &Domain::new(8, 4));
    assert!(w.cross_entropy(&other).is_err() && w.sgd(&other, &one).is_err());
}

#[test]
fn a_network_trained_by_adamw_is_the_same_bits_everywhere() {
    let domain = domain();
    let (examples, features, hidden, classes) = (8, 4, 6, 3);
    let shapes = [(features, hidden), (1, hidden), (hidden, classes), (1, classes)];
    let x = slot(0, examples, features, &domain);
    let targets = slot(1, examples, classes, &domain);
    // The weights, then a first and a second mean for each, then the step's number and the rate.
    let held: Vec<Expr> = (0..12).map(|nth| slot(2 + nth, shapes[nth % 4].0, shapes[nth % 4].1, &domain)).collect();
    let (step, rate) = (slot(14, 1, 1, &domain), slot(15, 1, 1, &domain));
    let layer = x.matmul(&held[0]).unwrap().add(&held[1]).unwrap().map(Map::Tanh).unwrap();
    let scores = layer.matmul(&held[2]).unwrap().add(&held[3]).unwrap();
    let loss = scores.cross_entropy(&targets).unwrap();
    let gradients = loss.gradients(&held[..4].iter().collect::<Vec<_>>(), None).unwrap();
    let mut next: Vec<Expr> = Vec::new();
    for nth in 0..4 {
        let stepped = held[nth].adamw(&gradients[nth], &held[4 + nth], &held[8 + nth], &step, &rate, &AdamW::default());
        next.extend(stepped.unwrap());
    }
    // Each weight's three in the order the slots are in: the weights, the first means, the second.
    let outputs: Vec<&Expr> = std::iter::once(&loss).chain((0..12).map(|nth| &next[nth % 4 * 3 + nth / 4])).collect();
    let program = Expr::compile_each(&outputs, Numeric::Strict).unwrap();
    // A step is a small program that keeps how its stages run.
    if cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma {
        assert!(program.keeps_its_stages().is_some(), "{}", program.dump());
    }
    let budget = Budget::new(1 << 22);

    let given = mixed(examples * features, 21);
    let mut classed = vec![0.0f32; examples * classes];
    for example in 0..examples {
        let sum = given[example * features] + given[example * features + 1];
        let class = usize::from(sum >= -1.5) + usize::from(sum >= 1.5);
        classed[example * classes + class] = 1.0;
    }
    let bytes = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let begun: Vec<Vec<u8>> = (0..12)
        .map(|nth| {
            let count = shapes[nth % 4].0 * shapes[nth % 4].1;
            // Weights begin small and the means at nothing.
            if nth < 4 {
                bytes(&mixed(count, 31 + nth as u32).iter().map(|v| v / 8.0).collect::<Vec<_>>())
            } else {
                vec![0u8; count * 4]
            }
        })
        .collect();
    let mut trained: Vec<(Vec<u32>, f32, f32)> = Vec::new();
    for isa in isas() {
        let (data, labels, pace) = (bytes(&given), bytes(&classed), bytes(&[0.05]));
        let mut held = begun.clone();
        let (mut first, mut last) = (f32::NAN, f32::NAN);
        for step in 1..=30 {
            let (mut loss, counted) = (vec![0u8; 4], bytes(&[step as f32]));
            let mut next: Vec<Vec<u8>> = held.iter().map(|state| vec![0u8; state.len()]).collect();
            {
                fn view(bytes: &[u8], (rows, cols): (usize, usize)) -> View<'_> {
                    View::contiguous(bytes, Shape::Matrix(rows, cols)).unwrap()
                }
                let mut inputs = vec![view(&data, (examples, features)), view(&labels, (examples, classes))];
                inputs.extend(held.iter().enumerate().map(|(nth, bytes)| view(bytes, shapes[nth % 4])));
                inputs.extend([view(&counted, (1, 1)), view(&pace, (1, 1))]);
                let mut outs: Vec<&mut [u8]> =
                    std::iter::once(loss.as_mut_slice()).chain(next.iter_mut().map(Vec::as_mut_slice)).collect();
                program.run_each_with(&inputs, &mut outs, &budget, isa, CHUNK).unwrap();
            }
            last = f32::from_le_bytes(loss.try_into().unwrap());
            if step == 1 {
                first = last;
            }
            held = next;
        }
        let bits = held.iter().flat_map(|state| super::tests::floats(state)).map(f32::to_bits).collect();
        trained.push((bits, first, last));
    }
    let (bits, first, last) = &trained[0];
    assert!(last < &(first * 0.5), "the loss fell from {first} to {last}");
    for (other, ..) in &trained[1..] {
        assert_eq!(other, bits, "every instantiation trains to the same weights and means");
    }
    // FNV-1a over the bits of the weights and the means, least byte first.
    let hash = bits
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3));
    let pinned = (0xca7b_c6cd_55d3_2b2f_u64, 0x3f90_5a36_u32, 0x3c58_b080_u32);
    assert_eq!((hash, first.to_bits(), last.to_bits()), pinned, "the state's hash, the first loss and the last");
}

/// Every loss and step has the bits of the operations the specification names for it, in its order,
/// written again here from that page.
#[test]
fn losses_and_steps_have_the_bits_of_the_operations_the_specification_names() {
    let domain = domain();
    let one = |value: f32| Expr::constant(value, domain.clone()).unwrap();
    let less = |a: &Expr, b: &Expr| a.pair(Pair::Sub, b).unwrap();
    let over = |a: &Expr, b: &Expr| a.pair(Pair::Div, b).unwrap();
    let mean = |v: &Expr| v.reduce(Reduce::Mean).unwrap().transpose().unwrap().reduce(Reduce::Mean).unwrap();
    let matrix = |id| slot(id, 3, 5, &domain);
    let (x, t, f, s) = (matrix(0), matrix(1), matrix(2), matrix(3));
    let (step, rate) = (slot(4, 1, 1, &domain), slot(5, 1, 1, &domain));
    let (b1, b2, decay, epsilon) = (0.9f32, 0.999f32, 0.01f32, 1.0e-8f32);
    let set = AdamW::default();
    assert_eq!((set.beta1, set.beta2, set.decay, set.epsilon), (b1, b2, decay, epsilon));

    let m = x.map(Map::Abs).unwrap();
    let tail = one(1.0).add(&m.scale(-1.0).unwrap().map(Map::Exp).unwrap()).unwrap().map(Map::Log).unwrap();
    let softplus = x.scale(0.5).unwrap().add(&m.scale(0.5).unwrap()).unwrap().add(&tail).unwrap();
    let short_of = less(&x.reduce(Reduce::LogSumExp).unwrap(), &x);
    let entropies = t.mul(&short_of).unwrap().sum_rows().unwrap();
    let difference = less(&x, &t);
    let velocity = f.scale(0.9).unwrap().add(&t).unwrap();
    let (rolled, rolling) = x.momentum(&t, &f, &rate, 0.9).unwrap();

    // The f32s nearest to half the natural logarithms of 0.9 and 0.999, themselves rounded to f32:
    // -0.052680271... and -0.000500243..., from 21 terms of the series for the inverse hyperbolic tangent.
    const HALF_LOGS: [u32; 2] = [0xbd57_c745, 0xba03_22ca];
    let short = |half: u32| {
        let t = step.scale(f32::from_bits(half)).unwrap().map(Map::Tanh).unwrap();
        over(&t.scale(-2.0).unwrap(), &less(&one(1.0), &t))
    };
    let first = f.scale(b1).unwrap().add(&t.scale(1.0 - b1).unwrap()).unwrap();
    let second = s.scale(b2).unwrap().add(&t.mul(&t).unwrap().scale(1.0 - b2).unwrap()).unwrap();
    let root = over(&second, &short(HALF_LOGS[1])).map(Map::Sqrt).unwrap().add(&one(epsilon)).unwrap();
    let moved = over(&over(&first, &short(HALF_LOGS[0])), &root).add(&x.scale(decay).unwrap()).unwrap();
    let [weight, mean1, mean2] = x.adamw(&t, &f, &s, &step, &rate, &set).unwrap();

    let pairs = [
        ("softplus", x.softplus().unwrap(), softplus.clone()),
        ("crossEntropy", x.cross_entropy(&t).unwrap(), entropies.transpose().unwrap().reduce(Reduce::Mean).unwrap()),
        ("logisticLoss", x.logistic_loss(&t).unwrap(), mean(&less(&softplus, &x.mul(&t).unwrap()))),
        ("meanSquaredError", x.mean_squared_error(&t).unwrap(), mean(&difference.mul(&difference).unwrap())),
        ("sgd", x.sgd(&t, &rate).unwrap(), less(&x, &t.mul(&rate).unwrap())),
        ("momentum's weight", rolled, less(&x, &velocity.mul(&rate).unwrap())),
        ("momentum's velocity", rolling, velocity),
        ("adamw's weight", weight, less(&x, &moved.mul(&rate).unwrap())),
        ("adamw's first mean", mean1, first),
        ("adamw's second mean", mean2, second),
    ];
    // Every slot is read, whichever outputs are asked for.
    let outputs: Vec<&Expr> = pairs.iter().flat_map(|(_, call, named)| [call, named]).collect();
    let mut strange = mixed(15, 3);
    strange[..6].copy_from_slice(&[f32::NAN, f32::INFINITY, -0.0, 1.0e-42, f32::MAX, f32::NEG_INFINITY]);
    for (nth, weights) in [mixed(15, 3), strange].iter().enumerate() {
        let (gradient, firsts) = (mixed(15, 5), mixed(15, 7));
        let seconds: Vec<f32> = mixed(15, 9).iter().map(|value| value.abs() * 0.3).collect();
        for counted in [1.0f32, 2.0, 1000.0] {
            let given: [Given<'_>; 6] = [
                (weights, 3, 5),
                (&gradient, 3, 5),
                (&firsts, 3, 5),
                (&seconds, 3, 5),
                (&[counted], 1, 1),
                (&[0.003], 1, 1),
            ];
            let got = every_way(&outputs, &given, Numeric::Strict);
            for (pair, (name, ..)) in got.as_chunks::<2>().0.iter().zip(&pairs) {
                let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&pair[0]), bits(&pair[1]), "{name}, weights {nth}, step {counted}");
            }
        }
    }
}
