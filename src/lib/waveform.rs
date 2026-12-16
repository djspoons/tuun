use std::fmt;
use std::fmt::{Debug, Display};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinaryOperator {
    /// Computes the sum of two samples.
    Add,
    /// Computes the difference of two samples.
    Subtract,
    /// Computes the product of two samples.
    Multiply,
    /// Computes the ratio of two samples or yields zero if the second sample is
    /// zero.
    Divide,
    /// Computes the sum of two samples or, in the case where only one sample is
    /// defined, returns that sample.
    Merge,
    /// Raises the first sample to the power of the second.
    Power,
    /// Takes the logarithm of the first sample in the base of the second
    /// sample, or zero if the first sample is not positive.
    Log,
}

impl BinaryOperator {
    /// Returns true if the operator's result extends to the longer of its two
    /// inputs, with the finished input's samples taken as zero; otherwise the
    /// result is truncated to the shorter input.
    pub fn extends_to_longer(&self) -> bool {
        matches!(self, BinaryOperator::Merge)
    }

    /// Returns the operator applied to one pair of samples.
    ///
    /// Note that division is total and returns 0.0 when the right-hand side is
    /// 0.0.
    ///
    /// # Example
    ///
    /// ```
    /// use tuun::waveform::BinaryOperator;
    ///
    /// assert_eq!(BinaryOperator::Power.apply(2.0, 3.0), 8.0);
    /// assert_eq!(BinaryOperator::Divide.apply(1.0, 0.0), 0.0);
    /// ```
    pub fn apply(&self, a: f32, b: f32) -> f32 {
        match self {
            BinaryOperator::Add | BinaryOperator::Merge => a + b,
            BinaryOperator::Subtract => a - b,
            BinaryOperator::Multiply => a * b,
            BinaryOperator::Divide => {
                if b == 0.0 {
                    0.0
                } else {
                    a / b
                }
            }
            BinaryOperator::Power => a.powf(b),
            BinaryOperator::Log => {
                if a <= 0.0 {
                    0.0
                } else {
                    a.log(b)
                }
            }
        }
    }

    /// Replaces each sample of `out` with the operator applied to it and the
    /// sample of `b` at the same position, as [`BinaryOperator::apply`] does.
    ///
    /// Samples of `out` past the end of `b` are left unchanged.
    ///
    /// # Example
    ///
    /// ```
    /// use tuun::waveform::BinaryOperator;
    ///
    /// // `out` holds the left-hand operand.
    /// let mut out = [3.0, 1.0];
    /// BinaryOperator::Subtract.apply_in_place(&mut out, &[1.0, 2.0]);
    /// assert_eq!(out, [2.0, -1.0]);
    /// ```
    pub fn apply_in_place(&self, out: &mut [f32], b: &[f32]) {
        // The common operators are matched outside the loop so that it can
        // be vectorized.
        let pairs = out.iter_mut().zip(b);
        match self {
            BinaryOperator::Add | BinaryOperator::Merge => pairs.for_each(|(x, b)| *x += b),
            BinaryOperator::Subtract => pairs.for_each(|(x, b)| *x -= b),
            BinaryOperator::Multiply => pairs.for_each(|(x, b)| *x *= b),
            _ => pairs.for_each(|(x, b)| *x = self.apply(*x, *b)),
        }
    }

    /// Replaces each sample of `out` with the operator applied to it and `b`,
    /// as [`BinaryOperator::apply`] does.
    pub fn apply_const_in_place(&self, out: &mut [f32], b: f32) {
        // As in `apply_in_place`.
        let samples = out.iter_mut();
        match self {
            BinaryOperator::Add | BinaryOperator::Merge => samples.for_each(|x| *x += b),
            BinaryOperator::Subtract => samples.for_each(|x| *x -= b),
            BinaryOperator::Multiply => samples.for_each(|x| *x *= b),
            _ => samples.for_each(|x| *x = self.apply(*x, b)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOperator {
    // Computes the sine of an angle given in radians.
    Sin,
    // Computes the exponential function.
    Exp,
}

impl UnaryOperator {
    /// Returns the operator applied to one sample.
    ///
    /// # Example
    ///
    /// ```
    /// use tuun::waveform::UnaryOperator;
    ///
    /// assert_eq!(UnaryOperator::Sin.apply(std::f32::consts::FRAC_PI_2), 1.0);
    /// ```
    pub fn apply(&self, a: f32) -> f32 {
        match self {
            UnaryOperator::Sin => a.sin(),
            UnaryOperator::Exp => a.exp(),
        }
    }
}

/// The id that ties a `Ref` to its `Shared`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShareId(pub u32);

impl Display for ShareId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Waveform is a compact representation of a sequence of samples.
#[derive(Debug, Clone, PartialEq)]
pub enum Waveform<MarkId, State = ()> {
    /// Produces a stream of samples where each sample is the same constant value.
    Const(f32),
    /// Generates a stream based on the elapsed time from the start of the waveform, in seconds.
    Time(State),
    /// Generates random samples.
    Noise,
    /// Generates a finite sequence of samples.
    Fixed(Vec<f32>, State),
    /// Generates a finite waveform, truncating the underlying waveform. The length is determined
    /// by the first point at which the `length` waveform is >= 0.0. For example, `Fin(Const(0.0), _)`
    /// is 0 seconds in length and `Fin(Subtract(Time, Const(2.0)), _)` is 2 seconds in length.
    /// Once it has ended, it generates no more samples, even if `length` is later modified.
    Fin {
        length: Box<Waveform<MarkId, State>>,
        waveform: Box<Waveform<MarkId, State>>,
        state: State,
    },
    /// Concatenates two waveforms, generating all samples from the first waveform and
    /// then all samples from the second.
    Append(
        Box<Waveform<MarkId, State>>,
        Box<Waveform<MarkId, State>>,
        State,
    ),
    /// Computes an accumulated phase in the range [0,1) with the given
    /// frequency (in hertz) and offset.
    Phase {
        frequency: Box<Waveform<MarkId, State>>,
        offset: Box<Waveform<MarkId, State>>,
        state: State,
    },
    /// Implements an impulse response filter with feed-forward and feedback
    /// coefficients. Assumes that the first feedback coefficient (a_0) is 1.0.
    /// The filter is causal: each output sample depends only on the current
    /// and earlier input samples, and inputs and outputs before the first are
    /// zero. If the filter has no feedback coefficients, then the filter has a finite
    /// response -- that is, it is a convolution. Its length is determined by
    /// the input waveform; coefficients are zero extended if necessary.
    Filter {
        waveform: Box<Waveform<MarkId, State>>,
        feed_forward: Vec<Waveform<MarkId, State>>, // b_0, b_1, ...
        feedback: Vec<Waveform<MarkId, State>>,     // a_1, a_2, ...
        state: State,
    },
    /// Implements a point-wise transformation of two waveforms by computing the given operation one
    /// sample at a time.
    BinaryOp(
        BinaryOperator,
        Box<Waveform<MarkId, State>>,
        Box<Waveform<MarkId, State>>,
    ),
    /// Implements a point-wise transformation of a waveform by computing the
    /// given operation one sample at a time.
    UnaryOp(UnaryOperator, Box<Waveform<MarkId, State>>),
    /// Generates the given waveform, reinitializing its state whenever the trigger waveform flips
    /// from negative values to positive values. Its length is determined by the trigger waveform.
    Reset {
        trigger: Box<Waveform<MarkId, State>>,
        waveform: Box<Waveform<MarkId, State>>,
        state: State,
    },
    /// Generates a waveform by alternating between two waveforms based on the
    /// sign of the trigger waveform. Its length is determined by the trigger
    /// waveform; branches are zero extended if necessary.
    Alt {
        trigger: Box<Waveform<MarkId, State>>,
        positive_waveform: Box<Waveform<MarkId, State>>,
        negative_waveform: Box<Waveform<MarkId, State>>,
    },
    /// Generates the same samples as the inner waveform. Marked waveforms can
    /// be used with
    /// Command::Modify to create dynamically changing waveforms.
    Marked {
        id: MarkId,
        waveform: Box<Waveform<MarkId, State>>,
    },
    /// Generates the same samples as the inner waveform and also writes them to
    /// a file whose name begins with the given file stem.
    Captured {
        file_stem: String,
        waveform: Box<Waveform<MarkId, State>>,
    },
    /// Generates `body`, in which each `Ref(id)` reads the samples of
    /// `waveform`. Its length is determined by `body`.
    ///
    /// `waveform` is generated over the same samples as `body`, on the clock of
    /// this node, whether or not any `Ref` reads them.
    Shared {
        id: ShareId,
        waveform: Box<Waveform<MarkId, State>>,
        body: Box<Waveform<MarkId, State>>,
    },
    /// Generates the samples of the `waveform` of the nearest enclosing
    /// `Shared` with this id, from the point where this node is generated. It
    /// ends when that waveform ends.
    Ref(ShareId),
}

impl<MarkId: Display, State> Display for Waveform<MarkId, State> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Waveform::*;
        match self {
            Const(value) => write!(f, "Const({})", value),
            Time(_) => write!(f, "Time"),
            Noise => write!(f, "Noise"),
            Fixed(samples, _) => {
                if samples.len() <= 10 {
                    write!(f, "Fixed({:?})", samples)
                } else {
                    write!(
                        f,
                        "Fixed([{}, ...], len={})",
                        samples[..10]
                            .iter()
                            .map(|x| format!("{}", x))
                            .collect::<Vec<String>>()
                            .join(", "),
                        samples.len()
                    )
                }
            }
            Fin {
                length, waveform, ..
            } => {
                write!(f, "Fin({}, {})", length, waveform)
            }
            Append(a, b, _) => write!(f, "Append({}, {})", a, b),
            Phase {
                frequency, offset, ..
            } => write!(f, "Phase({}, {})", frequency, offset),
            Filter {
                waveform,
                feed_forward,
                feedback,
                ..
            } => {
                let ff: Vec<String> = feed_forward.iter().map(|w| format!("{}", w)).collect();
                let fb: Vec<String> = feedback.iter().map(|w| format!("{}", w)).collect();
                write!(
                    f,
                    "Filter({}, [{}], [{}])",
                    waveform,
                    ff.join(", "),
                    fb.join(", ")
                )
            }
            BinaryOp(op, a, b) => {
                write!(f, "{:?}({}, {})", op, a, b)
            }
            UnaryOp(op, a) => {
                write!(f, "{:?}({})", op, a)
            }
            Reset {
                trigger, waveform, ..
            } => {
                write!(f, "Reset({}, {})", trigger, waveform)
            }
            Alt {
                trigger,
                positive_waveform,
                negative_waveform,
            } => write!(
                f,
                "Alt({}, {}, {})",
                trigger, positive_waveform, negative_waveform
            ),
            Marked { id, waveform } => {
                write!(f, "Marked({}, {})", id, waveform)
            }
            Captured {
                file_stem,
                waveform,
            } => {
                write!(f, "Captured({}, {})", file_stem, waveform)
            }
            Shared {
                id, waveform, body, ..
            } => write!(f, "Shared({}, {}, {})", id, waveform, body),
            Ref(id) => write!(f, "Ref({})", id),
        }
    }
}

impl<M, S> Waveform<M, S> {
    /// Returns true if `waveform` contains a `Marked` or `Captured` waveform.
    pub fn has_marked_or_captured(self: &Waveform<M, S>) -> bool {
        self.any_node(&|w| matches!(w, Waveform::Marked { .. } | Waveform::Captured { .. }))
    }

    /// Returns true if `self` contains `Noise`, so that two copies of it can
    /// generate different samples.
    ///
    /// # Example
    ///
    /// ```
    /// use tuun::waveform::{BinaryOperator, Waveform};
    ///
    /// let noisy: Waveform<()> = Waveform::BinaryOp(
    ///     BinaryOperator::Add,
    ///     Box::new(Waveform::Time(())),
    ///     Box::new(Waveform::Noise),
    /// );
    /// assert!(noisy.has_noise());
    /// assert!(!(&Waveform::<()>::Time(())).has_noise());
    /// ```
    pub fn has_noise(self: &Waveform<M, S>) -> bool {
        self.any_node(&|w| matches!(w, Waveform::Noise))
    }

    /// Returns true if `self` contains a `Ref` that no `Shared` within `self`
    /// resolves, so that it reads from a `Shared` around `self`.
    ///
    /// # Example
    ///
    /// ```
    /// use tuun::waveform::{ShareId, Waveform};
    ///
    /// let reference: Waveform<()> = Waveform::Ref(ShareId(0));
    /// assert!(reference.has_free_refs());
    /// let shared: Waveform<()> = Waveform::Shared {
    ///     id: ShareId(0),
    ///     waveform: Box::new(Waveform::Time(())),
    ///     body: Box::new(Waveform::Ref(ShareId(0))),
    /// };
    /// assert!(!shared.has_free_refs());
    /// ```
    pub fn has_free_refs(self: &Waveform<M, S>) -> bool {
        // `bound` holds the ids of the `Shared` nodes around the waveform being
        // visited, within `self`.
        fn free<M, S>(w: &Waveform<M, S>, bound: &mut Vec<ShareId>) -> bool {
            use Waveform::*;
            match w {
                Ref(id) => !bound.contains(id),
                // A `Ref` in the shared waveform reads a `Shared` around this one.
                Shared { id, waveform, body } => {
                    if free(waveform, bound) {
                        return true;
                    }
                    bound.push(*id);
                    let body_is_free = free(body, bound);
                    bound.pop();
                    body_is_free
                }
                Const(_) | Time(_) | Noise | Fixed(_, _) => false,
                UnaryOp(_, a) | Marked { waveform: a, .. } | Captured { waveform: a, .. } => {
                    free(a, bound)
                }
                Fin {
                    length: a,
                    waveform: b,
                    ..
                }
                | Append(a, b, _)
                | Phase {
                    frequency: a,
                    offset: b,
                    ..
                }
                | BinaryOp(_, a, b)
                | Reset {
                    trigger: a,
                    waveform: b,
                    ..
                } => free(a, bound) || free(b, bound),
                Filter {
                    waveform,
                    feed_forward,
                    feedback,
                    ..
                } => {
                    free(waveform, bound)
                        || feed_forward.iter().chain(feedback).any(|w| free(w, bound))
                }
                Alt {
                    trigger,
                    positive_waveform,
                    negative_waveform,
                } => {
                    free(trigger, bound)
                        || free(positive_waveform, bound)
                        || free(negative_waveform, bound)
                }
            }
        }
        free(self, &mut Vec::new())
    }

    /// Returns true if `matches` holds for `self` or any waveform within it.
    pub fn any_node(self: &Waveform<M, S>, matches: &impl Fn(&Waveform<M, S>) -> bool) -> bool {
        use Waveform::*;
        if matches(self) {
            return true;
        }
        let any = |w: &Waveform<M, S>| w.any_node(matches);
        match self {
            Const(_) | Time(_) | Noise | Fixed(_, _) | Ref(_) => false,
            UnaryOp(_, a) | Marked { waveform: a, .. } | Captured { waveform: a, .. } => any(a),
            Fin {
                length: a,
                waveform: b,
                ..
            }
            | Append(a, b, _)
            | Phase {
                frequency: a,
                offset: b,
                ..
            }
            | BinaryOp(_, a, b)
            | Reset {
                trigger: a,
                waveform: b,
                ..
            }
            | Shared {
                waveform: a,
                body: b,
                ..
            } => any(a) || any(b),
            Filter {
                waveform,
                feed_forward,
                feedback,
                ..
            } => any(waveform) || feed_forward.iter().chain(feedback).any(any),
            Alt {
                trigger,
                positive_waveform,
                negative_waveform,
            } => any(trigger) || any(positive_waveform) || any(negative_waveform),
        }
    }
}

/// Calls `f` on the id of each mark in `waveform`: a mark before the marks
/// inside it and the marks in each operand before those in the operands after
/// it.
///
/// # Example
///
/// ```
/// use tuun::waveform::{self, BinaryOperator, Waveform::{self, BinaryOp, Const, Marked}};
///
/// let marked = |id, w: Waveform<u32>| Box::new(Marked { id, waveform: Box::new(w) });
/// let mut w = BinaryOp(BinaryOperator::Add, marked(1, Const(1.0)), marked(2, Const(2.0)));
/// let mut seen = Vec::new();
/// waveform::for_each_mark_mut(&mut w, &mut |id: &mut u32| {
///     seen.push(*id);
///     *id *= 10;
/// });
/// assert_eq!(seen, [1, 2]);
/// assert_eq!(w, BinaryOp(BinaryOperator::Add, marked(10, Const(1.0)), marked(20, Const(2.0))));
/// ```
pub fn for_each_mark_mut<M, S>(waveform: &mut Waveform<M, S>, f: &mut impl FnMut(&mut M)) {
    use Waveform::*;
    match waveform {
        Const(_) | Time(_) | Noise | Fixed(_, _) | Ref(_) => {}
        Marked { id, waveform } => {
            f(id);
            for_each_mark_mut(waveform, f);
        }
        UnaryOp(_, a) | Captured { waveform: a, .. } => for_each_mark_mut(a, f),
        Fin {
            length: a,
            waveform: b,
            ..
        }
        | Append(a, b, _)
        | Phase {
            frequency: a,
            offset: b,
            ..
        }
        | BinaryOp(_, a, b)
        | Reset {
            trigger: a,
            waveform: b,
            ..
        }
        | Shared {
            waveform: a,
            body: b,
            ..
        } => {
            for_each_mark_mut(a, f);
            for_each_mark_mut(b, f);
        }
        Filter {
            waveform,
            feed_forward,
            feedback,
            ..
        } => {
            for_each_mark_mut(waveform, f);
            for w in feed_forward.iter_mut().chain(feedback) {
                for_each_mark_mut(w, f);
            }
        }
        Alt {
            trigger,
            positive_waveform,
            negative_waveform,
        } => {
            for_each_mark_mut(trigger, f);
            for_each_mark_mut(positive_waveform, f);
            for_each_mark_mut(negative_waveform, f);
        }
    }
}

/// Replaces the state of `waveform` and every component with `state`.
pub fn initialize_state<M, S, T>(waveform: Waveform<M, S>, state: T) -> Waveform<M, T>
where
    T: Clone,
{
    use Waveform::*;
    match waveform {
        Const(value) => Const(value),
        Time(_) => Time(state),
        Noise => Noise,
        Fixed(samples, _) => Fixed(samples, state),
        Fin {
            length, waveform, ..
        } => Fin {
            length: Box::new(initialize_state(*length, state.clone())),
            waveform: Box::new(initialize_state(*waveform, state.clone())),
            state,
        },
        Append(a, b, _) => Append(
            Box::new(initialize_state(*a, state.clone())),
            Box::new(initialize_state(*b, state.clone())),
            state,
        ),
        Phase {
            frequency, offset, ..
        } => Phase {
            frequency: Box::new(initialize_state(*frequency, state.clone())),
            offset: Box::new(initialize_state(*offset, state.clone())),
            state,
        },
        Filter {
            waveform,
            feed_forward,
            feedback,
            ..
        } => Filter {
            waveform: Box::new(initialize_state(*waveform, state.clone())),
            feed_forward: feed_forward
                .into_iter()
                .map(|w| initialize_state(w, state.clone()))
                .collect(),
            feedback: feedback
                .into_iter()
                .map(|w| initialize_state(w, state.clone()))
                .collect(),
            state,
        },
        BinaryOp(op, a, b) => BinaryOp(
            op,
            Box::new(initialize_state(*a, state.clone())),
            Box::new(initialize_state(*b, state)),
        ),
        UnaryOp(op, a) => UnaryOp(op, Box::new(initialize_state(*a, state))),
        Reset {
            trigger, waveform, ..
        } => Reset {
            trigger: Box::new(initialize_state(*trigger, state.clone())),
            waveform: Box::new(initialize_state(*waveform, state.clone())),
            state,
        },
        Alt {
            trigger,
            positive_waveform,
            negative_waveform,
        } => Alt {
            trigger: Box::new(initialize_state(*trigger, state.clone())),
            positive_waveform: Box::new(initialize_state(*positive_waveform, state.clone())),
            negative_waveform: Box::new(initialize_state(*negative_waveform, state)),
        },
        Marked { id, waveform } => Marked {
            id,
            waveform: Box::new(initialize_state(*waveform, state)),
        },
        Captured {
            file_stem,
            waveform,
        } => Captured {
            file_stem,
            waveform: Box::new(initialize_state(*waveform, state)),
        },
        Shared {
            id, waveform, body, ..
        } => Shared {
            id,
            waveform: Box::new(initialize_state(*waveform, state.clone())),
            body: Box::new(initialize_state(*body, state)),
        },
        Ref(id) => Ref(id),
    }
}

/// Replaces the state of `waveform` and every component with the default (unit) state.
pub fn remove_state<M, S>(waveform: Waveform<M, S>) -> Waveform<M> {
    use Waveform::*;
    match waveform {
        Const(value) => Const(value),
        Time(_) => Time(()),
        Noise => Noise,
        Fixed(samples, _) => Fixed(samples, ()),
        Fin {
            length, waveform, ..
        } => Fin {
            length: Box::new(remove_state(*length)),
            waveform: Box::new(remove_state(*waveform)),
            state: (),
        },
        Append(a, b, _) => Append(Box::new(remove_state(*a)), Box::new(remove_state(*b)), ()),
        Phase {
            frequency, offset, ..
        } => Phase {
            frequency: Box::new(remove_state(*frequency)),
            offset: Box::new(remove_state(*offset)),
            state: (),
        },
        Filter {
            waveform,
            feed_forward,
            feedback,
            ..
        } => Filter {
            waveform: Box::new(remove_state(*waveform)),
            feed_forward: feed_forward.into_iter().map(remove_state).collect(),
            feedback: feedback.into_iter().map(remove_state).collect(),
            state: (),
        },
        BinaryOp(op, a, b) => BinaryOp(op, Box::new(remove_state(*a)), Box::new(remove_state(*b))),
        UnaryOp(op, a) => UnaryOp(op, Box::new(remove_state(*a))),
        Reset {
            trigger, waveform, ..
        } => Reset {
            trigger: Box::new(remove_state(*trigger)),
            waveform: Box::new(remove_state(*waveform)),
            state: (),
        },
        Alt {
            trigger,
            positive_waveform,
            negative_waveform,
        } => Alt {
            trigger: Box::new(remove_state(*trigger)),
            positive_waveform: Box::new(remove_state(*positive_waveform)),
            negative_waveform: Box::new(remove_state(*negative_waveform)),
        },
        Marked { id, waveform } => Marked {
            id,
            waveform: Box::new(remove_state(*waveform)),
        },
        Captured {
            file_stem,
            waveform,
        } => Captured {
            file_stem,
            waveform: Box::new(remove_state(*waveform)),
        },
        Shared {
            id, waveform, body, ..
        } => Shared {
            id,
            waveform: Box::new(remove_state(*waveform)),
            body: Box::new(remove_state(*body)),
        },
        Ref(id) => Ref(id),
    }
}

/// Sets the state of `waveform` and every component to `new_state`.
pub fn set_state<M, S>(waveform: &mut Waveform<M, S>, new_state: S)
where
    S: Clone,
{
    use Waveform::*;
    match waveform {
        Const(_) => (),
        Time(state) => *state = new_state,
        Noise => (),
        Fixed(_, state) => *state = new_state,
        Fin {
            length,
            waveform,
            state,
        } => {
            set_state(length, new_state.clone());
            set_state(waveform, new_state.clone());
            *state = new_state;
        }
        Append(a, b, state) => {
            set_state(a, new_state.clone());
            set_state(b, new_state.clone());
            *state = new_state;
        }
        Phase {
            frequency,
            offset,
            state,
        } => {
            set_state(frequency, new_state.clone());
            set_state(offset, new_state.clone());
            *state = new_state;
        }
        Filter {
            waveform,
            feed_forward,
            feedback,
            state,
        } => {
            set_state(waveform, new_state.clone());
            for w in feed_forward.iter_mut() {
                set_state(w, new_state.clone());
            }
            for w in feedback.iter_mut() {
                set_state(w, new_state.clone());
            }
            *state = new_state;
        }
        BinaryOp(_, a, b) => {
            set_state(a, new_state.clone());
            set_state(b, new_state);
        }
        UnaryOp(_, a) => {
            set_state(a, new_state);
        }
        Reset {
            trigger,
            waveform,
            state,
        } => {
            set_state(trigger, new_state.clone());
            set_state(waveform, new_state.clone());
            *state = new_state;
        }
        Alt {
            trigger,
            positive_waveform,
            negative_waveform,
        } => {
            set_state(trigger, new_state.clone());
            set_state(positive_waveform, new_state.clone());
            set_state(negative_waveform, new_state);
        }
        Marked { waveform, .. } => {
            set_state(waveform, new_state);
        }
        Captured { waveform, .. } => {
            set_state(waveform, new_state);
        }
        Shared { waveform, body, .. } => {
            set_state(waveform, new_state.clone());
            set_state(body, new_state);
        }
        Ref(_) => (),
    }
}

/// Replaces every `Marked` node of `waveform` whose id is `mark_id`, mark
/// included, with a copy of `new_waveform`.
///
/// The mark may appear in `new_waveform` but is it not touched in this call.
///
/// # Example
///
/// ```
/// use tuun::waveform::{self, Waveform::{Const, Marked}};
///
/// let mut w: waveform::Waveform<&str> = Marked { id: "m", waveform: Box::new(Const(1.0)) };
/// waveform::substitute(&mut w, &"m", &Const(2.0));
/// assert_eq!(w, Const(2.0));
/// ```
pub fn substitute<M, S>(waveform: &mut Waveform<M, S>, mark_id: &M, new_waveform: &Waveform<M, S>)
where
    S: Clone + Debug,
    M: Clone + PartialEq + Display + Debug,
{
    use Waveform::*;
    match waveform {
        Marked {
            id,
            waveform: inner,
        } => {
            if *id == *mark_id {
                *waveform = new_waveform.clone();
            } else {
                substitute(inner, mark_id, new_waveform);
            }
        }
        // Leaf nodes — nothing to recurse into
        Const(_) | Time(_) | Noise | Fixed(..) | Ref(_) => {}

        Fin {
            length, waveform, ..
        } => {
            substitute(length, mark_id, new_waveform);
            substitute(waveform, mark_id, new_waveform);
        }
        Append(a, b, _) => {
            substitute(a, mark_id, new_waveform);
            substitute(b, mark_id, new_waveform);
        }
        Phase {
            frequency, offset, ..
        } => {
            substitute(frequency, mark_id, new_waveform);
            substitute(offset, mark_id, new_waveform);
        }
        Filter {
            waveform,
            feed_forward,
            feedback,
            ..
        } => {
            substitute(waveform, mark_id, new_waveform);
            for w in feed_forward {
                substitute(w, mark_id, new_waveform);
            }
            for w in feedback {
                substitute(w, mark_id, new_waveform);
            }
        }
        BinaryOp(_, a, b) => {
            substitute(a, mark_id, new_waveform);
            substitute(b, mark_id, new_waveform);
        }
        UnaryOp(_, a) => {
            substitute(a, mark_id, new_waveform);
        }
        Reset {
            trigger, waveform, ..
        } => {
            substitute(trigger, mark_id, new_waveform);
            substitute(waveform, mark_id, new_waveform);
        }
        Alt {
            trigger,
            positive_waveform,
            negative_waveform,
        } => {
            substitute(trigger, mark_id, new_waveform);
            substitute(positive_waveform, mark_id, new_waveform);
            substitute(negative_waveform, mark_id, new_waveform);
        }
        Captured { waveform, .. } => substitute(waveform, mark_id, new_waveform),
        Shared { waveform, body, .. } => {
            substitute(waveform, mark_id, new_waveform);
            substitute(body, mark_id, new_waveform);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applying_in_place_agrees_with_apply() {
        use BinaryOperator::*;
        // Bit patterns, so that NaNs compare equal.
        let bits = |samples: &[f32]| samples.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // Includes a zero divisor, non-positive logarithm arguments, and a
        // negative base with a fractional exponent.
        let a = [3.0, -2.0, 0.0, 0.5, 8.0];
        let b = [2.0, 0.0, -1.5, 4.0, 2.0];
        for op in [Add, Subtract, Multiply, Divide, Merge, Power, Log] {
            let expected: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| op.apply(x, y)).collect();
            let mut out = a;
            op.apply_in_place(&mut out, &b);
            assert_eq!(bits(&out), bits(&expected), "{:?}", op);

            for y in b {
                let expected: Vec<f32> = a.iter().map(|&x| op.apply(x, y)).collect();
                let mut out = a;
                op.apply_const_in_place(&mut out, y);
                assert_eq!(bits(&out), bits(&expected), "{:?} with {}", op, y);
            }
        }
    }
}
