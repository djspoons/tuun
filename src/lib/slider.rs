use std::fmt::{self, Display};

use std::sync::Arc;

use crate::{expr, waveform};

// This file defines types and functions related to sliders that are platform-independent.

/// How a slider's positions map onto its range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    /// Evenly spaced values from min to max.
    Linear,
    /// Evenly spaced ratios from min to max, as for frequencies.
    Exp,
}

impl Curve {
    /// Returns the curve named `name`, `"linear"` or `"exp"`, or `None` for
    /// any other name.
    pub fn named(name: &str) -> Option<Curve> {
        match name {
            "linear" => Some(Curve::Linear),
            "exp" => Some(Curve::Exp),
            _ => None,
        }
    }
}

impl Display for Curve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Curve::Linear => "linear",
            Curve::Exp => "exp",
        })
    }
}

/// A slider's default, range, and curve, as a `slider` call gives them.
#[derive(Clone, Debug, PartialEq)]
pub struct SliderSpec {
    pub default: f32,
    pub min: f32,
    pub max: f32,
    pub curve: Curve,
}

impl SliderSpec {
    /// Returns the spec, or a message saying why it is invalid: `min` must
    /// be less than `max`, `default` must lie in `[min, max]`, and an
    /// [`Curve::Exp`] range must be above zero.
    pub fn new(default: f32, min: f32, max: f32, curve: Curve) -> Result<SliderSpec, String> {
        // TODO an infinite min or max is accepted, which has no position and
        // isn't valid JSON for the web component.
        if min >= max {
            return Err(format!("min {} must be less than max {}", min, max));
        }
        if curve == Curve::Exp && min <= 0.0 {
            return Err(format!(
                "an \"exp\" curve needs a min above 0, but min is {}",
                min
            ));
        }
        if !(min..=max).contains(&default) {
            return Err(format!(
                "default {} is outside its range {} to {}",
                default, min, max
            ));
        }
        Ok(SliderSpec {
            default,
            min,
            max,
            curve,
        })
    }

    /// Returns the value at `position` along the slider, from 0 at `min` to 1
    /// at `max`, following the curve. Positions outside 0–1 are clamped.
    ///
    /// # Example
    ///
    /// Halfway along an exp curve is the geometric mean of the range:
    ///
    /// ```
    /// use tuun::slider::{Curve, SliderSpec};
    /// let cutoff = SliderSpec::new(1000.0, 100.0, 10000.0, Curve::Exp).unwrap();
    /// assert!((cutoff.denormalize(0.5) - 1000.0).abs() < 0.1);
    /// let mix = SliderSpec::new(0.5, 0.0, 10.0, Curve::Linear).unwrap();
    /// assert_eq!(mix.denormalize(0.5), 5.0);
    /// ```
    pub fn denormalize(&self, position: f32) -> f32 {
        let position = position.clamp(0.0, 1.0);
        match self.curve {
            Curve::Linear => self.min + position * (self.max - self.min),
            Curve::Exp => self.min * (self.max / self.min).powf(position),
        }
    }

    /// Returns the position of `value` along the slider, the inverse of
    /// [`SliderSpec::denormalize`]. Values outside the range are clamped.
    pub fn normalize(&self, value: f32) -> f32 {
        let value = value.clamp(self.min, self.max);
        match self.curve {
            Curve::Linear => (value - self.min) / (self.max - self.min),
            Curve::Exp => (value / self.min).ln() / (self.max / self.min).ln(),
        }
    }

    /// Returns `value` clamped to the range.
    pub fn clamp(&self, value: f32) -> f32 {
        value.clamp(self.min, self.max)
    }
}

impl Display for SliderSpec {
    // As in `800 (100 to 11000, exp)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({} to {}, {})",
            self.default, self.min, self.max, self.curve
        )
    }
}

/// The binding that provides a slider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Provider {
    /// The program being played, whichever that is.
    Played,
    /// The listing binding with this id (see [`Listing`]).
    Listing(usize),
}

/// A binding whose annotation lists sliders: its id and the labels it lists.
#[derive(Clone, Debug, PartialEq)]
pub struct Listing {
    pub id: usize,
    pub labels: Arc<[String]>,
}

/// A function from a span to the listing binding, if any, whose text holds
/// the code written there.
type FindListing<S> = dyn Fn(&expr::Span<S>) -> Option<Listing> + Send + Sync;

/// Finds the listing binding, if any, whose text holds the code written at a
/// span.
pub struct Listings<S>(Arc<FindListing<S>>);

impl<S> Listings<S> {
    /// Returns the listings `find` finds.
    pub fn new(
        find: impl Fn(&expr::Span<S>) -> Option<Listing> + Send + Sync + 'static,
    ) -> Listings<S> {
        Listings(Arc::new(find))
    }

    /// Returns the listing binding whose text holds the code written at
    /// `span`, if any.
    pub fn find(&self, span: &expr::Span<S>) -> Option<Listing> {
        (self.0)(span)
    }
}

impl<S> Clone for Listings<S> {
    fn clone(&self) -> Self {
        Listings(self.0.clone())
    }
}

impl<S> fmt::Debug for Listings<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Listings(...)")
    }
}

/// Builds a `mark_id` mark around a waveform that ramps linearly from
/// `last_value` to `new_value` over `ramp_duration_secs`, then holds
/// `new_value` forever.
// TODO: consider an exponential ramp
pub fn make_ramp<M>(
    mark_id: M,
    last_value: f32,
    new_value: f32,
    ramp_duration_secs: f32,
) -> waveform::Waveform<M> {
    use waveform::BinaryOperator;
    use waveform::Waveform::{Append, BinaryOp, Const, Fin, Marked, Time};

    let ramp = Append(
        Box::new(Fin {
            length: Box::new(BinaryOp(
                BinaryOperator::Subtract,
                Box::new(Time(())),
                Box::new(Const(ramp_duration_secs)),
            )),
            waveform: Box::new(BinaryOp(
                BinaryOperator::Add,
                Box::new(BinaryOp(
                    BinaryOperator::Multiply,
                    Box::new(Time(())),
                    Box::new(Const((new_value - last_value) / ramp_duration_secs)),
                )),
                Box::new(Const(last_value)),
            )),
            state: (),
        }),
        Box::new(Const(new_value)),
        (),
    );
    Marked {
        id: mark_id,
        waveform: Box::new(ramp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spec needs min below max, a min above 0 on an exp curve, and a
    /// default in its closed range; an invalid one names the offending values.
    #[test]
    fn a_spec_is_valid_only_with_a_range_its_curve_and_default_fit() {
        for (case, default, min, max, curve, error) in [
            (
                "min equals max",
                1.0,
                1.0,
                1.0,
                Curve::Linear,
                Some("min 1"),
            ),
            ("min above max", 1.0, 2.0, 1.0, Curve::Linear, Some("min 2")),
            ("exp from 0", 1.0, 0.0, 10.0, Curve::Exp, Some("min is 0")),
            ("linear from 0", 1.0, 0.0, 10.0, Curve::Linear, None),
            ("default at min", 0.1, 0.1, 1.1, Curve::Linear, None),
            ("default at max", 1.1, 0.1, 1.1, Curve::Linear, None),
            (
                "default past max",
                2.0,
                0.1,
                1.1,
                Curve::Linear,
                Some("default 2"),
            ),
        ] {
            let result = SliderSpec::new(default, min, max, curve);
            match error {
                None => assert!(result.is_ok(), "{case}: {result:?}"),
                Some(fragment) => assert!(
                    result.as_ref().is_err_and(|e| e.contains(fragment)),
                    "{case}: {result:?}"
                ),
            }
        }
    }

    #[test]
    fn positions_and_values_are_inverses_on_both_curves() {
        for curve in [Curve::Linear, Curve::Exp] {
            let spec = SliderSpec::new(800.0, 100.0, 11000.0, curve).unwrap();
            assert_eq!(spec.denormalize(0.0), 100.0);
            assert!((spec.denormalize(1.0) - 11000.0).abs() < 0.01);
            for value in [100.0, 800.0, 5000.0] {
                assert!((spec.denormalize(spec.normalize(value)) - value).abs() < 0.01);
            }
        }
    }

    #[test]
    fn positions_and_values_outside_the_slider_are_clamped() {
        let spec = SliderSpec::new(0.5, 0.0, 1.0, Curve::Linear).unwrap();
        assert_eq!(spec.denormalize(1.5), 1.0);
        assert_eq!(spec.normalize(-3.0), 0.0);
        assert_eq!(spec.clamp(2.0), 1.0);
    }
}
