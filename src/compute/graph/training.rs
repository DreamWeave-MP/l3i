//! Losses and the steps of optimizers, as expressions.
//!
//! Each is written from the operations a script already has, so it compiles, fuses, rounds and has a
//! gradient as any other expression does: under [`crate::compute::Numeric::Strict`] a step of
//! training is the same bits on every instantiation. Nothing here holds anything between steps. A
//! step takes the weight and what its optimizer remembers as expressions and gives the next of each,
//! for one program to give as outputs and its caller to give back as inputs.
use super::{Expr, Map, Pair, Reduce};
use crate::Result;
use crate::compute::error;
use crate::compute::math::log_wide;

/// What [`Expr::adamw`] is set by. The default is the usual: a hundredth of the weight decayed, nine
/// tenths of the gradient's mean and 999 thousandths of its square's kept, and an epsilon of `1e-8`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamW {
    /// The part of the weight a step takes away beside what the gradient moves, times the rate.
    pub decay: f32,
    /// How much of the gradient's running mean a step keeps: from 0 up to 1.
    pub beta1: f32,
    /// How much of the squared gradient's running mean a step keeps: from 0 up to 1.
    pub beta2: f32,
    /// Added to the root of the squared gradient's mean before the division by it.
    pub epsilon: f32,
}
impl Default for AdamW {
    fn default() -> Self {
        Self { decay: 0.01, beta1: 0.9, beta2: 0.999, epsilon: 1.0e-8 }
    }
}

impl Expr {
    fn number(&self, value: f32) -> Result<Self> {
        Self::constant(value, self.0.lease.domain.clone())
    }
    /// The mean of every element, as one element: the mean of each row, then the mean of those.
    fn mean_of_all(&self) -> Result<Self> {
        match self.0.shape.dims() {
            (1, 1) => Ok(self.clone()),
            (1, _) => self.reduce(Reduce::Mean),
            (_, 1) => self.transpose()?.reduce(Reduce::Mean),
            _ => self.reduce(Reduce::Mean)?.transpose()?.reduce(Reduce::Mean),
        }
    }
    fn shaped_as(&self, other: &Self, message: &'static str) -> Result<()> {
        if self.0.shape.dims() == other.0.shape.dims() { Ok(()) } else { Err(error(message)) }
    }
    fn one_element(&self, message: &'static str) -> Result<()> {
        if self.0.shape.dims() == (1, 1) { Ok(()) } else { Err(error(message)) }
    }

    /// The log of one more than e to each element: `x / 2 + |x| / 2 + log(1 + e^-|x|)`, which does
    /// not overflow for a large element and whose gradient at zero is the half it should be.
    pub fn softplus(&self) -> Result<Self> {
        let size = self.map(Map::Abs)?;
        let tail = self.number(1.0)?.add(&size.scale(-1.0)?.map(Map::Exp)?)?.map(Map::Log)?;
        self.scale(0.5)?.add(&size.scale(0.5)?)?.add(&tail)
    }

    /// The cross-entropy of each row of these scores against the same row of `targets`, and the mean
    /// of the rows' as one element. A row's is the sum over its columns of the target times what the
    /// score is short of the log of the sum of e to the row's scores, so a row of targets that sum
    /// to one is weighed whole and a row of zeros not at all.
    pub fn cross_entropy(&self, targets: &Self) -> Result<Self> {
        self.shaped_as(targets, "crossEntropy takes targets in the shape of the scores")?;
        let short = self.reduce(Reduce::LogSumExp)?.pair(Pair::Sub, self)?;
        targets.mul(&short)?.sum_rows()?.mean_of_all()
    }

    /// The logistic loss of each of these scores against the same element of `labels`, and the mean
    /// of them all as one element: [`Self::softplus`] of the score, less the score times its label.
    /// A label is the chance, from 0 to 1, that the score's sigmoid should give.
    pub fn logistic_loss(&self, labels: &Self) -> Result<Self> {
        self.shaped_as(labels, "logisticLoss takes labels in the shape of the scores")?;
        self.softplus()?.pair(Pair::Sub, &self.mul(labels)?)?.mean_of_all()
    }

    /// The mean, as one element, of the squared difference of each element from the same element of
    /// `targets`.
    pub fn mean_squared_error(&self, targets: &Self) -> Result<Self> {
        self.shaped_as(targets, "meanSquaredError takes targets in the shape of the values")?;
        let difference = self.pair(Pair::Sub, targets)?;
        difference.mul(&difference)?.mean_of_all()
    }

    /// This weight after a step of gradient descent: less `rate` times `gradient`. The rate is an
    /// expression of one element, a constant or a slot.
    pub fn sgd(&self, gradient: &Self, rate: &Self) -> Result<Self> {
        self.shaped_as(gradient, "sgd takes a gradient in the shape of the weight")?;
        rate.one_element("sgd takes a rate of one element")?;
        self.pair(Pair::Sub, &gradient.mul(rate)?)
    }

    /// This weight and its velocity after a step of gradient descent with momentum: the velocity is
    /// `momentum` times what it was and the gradient, and the weight is less `rate` times that.
    pub fn momentum(&self, gradient: &Self, velocity: &Self, rate: &Self, momentum: f32) -> Result<(Self, Self)> {
        self.shaped_as(gradient, "momentum takes a gradient in the shape of the weight")?;
        self.shaped_as(velocity, "momentum takes a velocity in the shape of the weight")?;
        rate.one_element("momentum takes a rate of one element")?;
        if !(momentum.is_finite() && momentum >= 0.0) {
            return Err(error("momentum keeps a part of the velocity that is zero or more"));
        }
        let next = velocity.scale(momentum)?.add(gradient)?;
        Ok((self.pair(Pair::Sub, &next.mul(rate)?)?, next))
    }

    /// This weight and the two running means `AdamW` keeps for it, after a step:
    ///
    /// ```text
    /// first'  = beta1 first  + (1 - beta1) gradient
    /// second' = beta2 second + (1 - beta2) gradient^2
    /// weight' = weight - rate ((first' / (1 - beta1^step)) / (sqrt(second' / (1 - beta2^step)) + epsilon)
    ///                          + decay weight)
    /// ```
    ///
    /// `step` is the number of this step, counted from one, and `rate` the learning rate: each an
    /// expression of one element. `1 - beta^step` is worked as `-2 t / (1 - t)` for `t` the
    /// hyperbolic tangent of half of `step` times the log of `beta`, which does not cancel where
    /// `beta^step` is near one.
    pub fn adamw(
        &self,
        gradient: &Self,
        first: &Self,
        second: &Self,
        step: &Self,
        rate: &Self,
        set: &AdamW,
    ) -> Result<[Self; 3]> {
        self.shaped_as(gradient, "adamw takes a gradient in the shape of the weight")?;
        self.shaped_as(first, "adamw takes its means in the shape of the weight")?;
        self.shaped_as(second, "adamw takes its means in the shape of the weight")?;
        step.one_element("adamw takes a step of one element")?;
        rate.one_element("adamw takes a rate of one element")?;
        let kept = |beta: f32| (0.0..1.0).contains(&beta);
        if !(kept(set.beta1) && kept(set.beta2)) {
            return Err(error("adamw keeps a part of each mean from zero up to one"));
        }
        if !(set.epsilon.is_finite() && set.epsilon >= 0.0 && set.decay.is_finite() && set.decay >= 0.0) {
            return Err(error("adamw takes an epsilon and a decay that are zero or more"));
        }
        // What a mean of `step` terms, begun from zero, is short of: nothing if none of it is kept.
        let short = |beta: f32| -> Result<Self> {
            if beta == 0.0 {
                return self.number(1.0);
            }
            #[allow(clippy::cast_possible_truncation)]
            // Rounded once, from the engine's own logarithm: no host's is specified.
            let half = (log_wide(f64::from(beta)) / 2.0) as f32;
            let tangent = step.scale(half)?.map(Map::Tanh)?;
            tangent.scale(-2.0)?.pair(Pair::Div, &self.number(1.0)?.pair(Pair::Sub, &tangent)?)
        };
        let first = first.scale(set.beta1)?.add(&gradient.scale(1.0 - set.beta1)?)?;
        let second = second.scale(set.beta2)?.add(&gradient.mul(gradient)?.scale(1.0 - set.beta2)?)?;
        let root = second.pair(Pair::Div, &short(set.beta2)?)?.map(Map::Sqrt)?.add(&self.number(set.epsilon)?)?;
        let mut moved = first.pair(Pair::Div, &short(set.beta1)?)?.pair(Pair::Div, &root)?;
        if set.decay != 0.0 {
            moved = moved.add(&self.scale(set.decay)?)?;
        }
        Ok([self.pair(Pair::Sub, &moved.mul(rate)?)?, first, second])
    }
}
