# Alt and Reset

Tuun's `Alt` and `Reset` waveform combinators both rely on a "trigger" to determine their outputs. In both cases, the only **sign** of each sample in the trigger waveform is used. In the case of `Alt`, the sign of each sample of the trigger is examined to choose which of two other waveforms to use for the output. In the case of `Reset`, the trigger is used to determine when to restart sampling from an inner waveform: when the trigger passes from a negative to a positive value, the inner waveform's state is reset so that it begins re-generating samples from the beginning.

## Periodic Triggers

One important use of these combinators is the creation of new periodic waveforms, as demonstrated in the examples below. To do so, they use periodic triggers whose frequency is in the audible range.

<!-- TODO does this paragraph belong somewhere else? -->
Because of the behavior of `Reset`, it's conventional in Tuun for periodic waveforms that will be used with `Reset` to start the _positive_ portion of their output at the _beginning_ of the cycle. This is true of `sine` and of the other simple periodic waveforms defined in Tuun's standard library. In contrast, it's _not_ true of a cosine waveform, which splits the positive portion of its output between the beginning and end of its cycle (when measured from the origin).

### Square Waves

A square wave is a periodic waveform that alternates between a maximum value (in Tuun, 1.0) and a minimum value (-1.0). A square wave at a frequency $f$ is equivalent to the weighted sum of sine waves whose frequencies are the odd multiples of $f$. As such, it's a computationally cheap way of creating a rich tone that can be used in [subtractive synthesis](synthesis.md#Subtractive).

#### Naive Square Waves
Square waves are a textbook application of the `Alt` waveform combinator. Using a translated `Phase` waveform as a trigger (which spends half of each cycle in the positive range and half in the negative range) `Alt` selects a sample from either a constant waveform with the value 1.0 or a constant waveform with the value -1.0.

<div class="container">
  <tuun-synth description="Square wave (no anti-aliasing)"
      open='["std"]'
      expanded controls>
    let
      square = fn(freq_hz) => alt(phase(freq_hz, 0) - 0.5, -1, 1),
      frequency = slider("frequency", 220, 100, 1000, "exp"),
    in
      0.3 * square(frequency)
  </tuun-synth>
</div>

This example is "naive" because it doesn't account for the aliases that occur when it is sampled as part of a digital audio system. Change the frequency and the sample rate to find a combination where you can hear the non-harmonic overtones. Some will even be below the fundamental frequency! (Hint: try sampling at 22050 Hz and set the square wave frequency above 700 Hz.) See [band-limited square waves](#extended-example-band-limited-square-waves) below for how to generate a square wave without these overtones.

<!-- TODO add sawtooth waves? -->

### Synchronized Oscillators

Many dual-oscillator analog synthesizers allow one oscillator to be synchronized with the other. This means that whenever the first oscillator restarts its cycle, the second oscillator _also_ restarts its cycle. The result is that the pitch of second oscillator will match that of the first, but it will add a richer timbre.

The example starts with two sine waves where the second is a minor sixth above the first. However, since the second waveform is synchronized using `Reset`, the resulting fundamental frequency matches that of the first.

You can use the slider to adjust the mix between the two oscillators. (Though even when you can't hear the first oscillator, the second is still synchronized with it.) You can also uncomment the second definition of `osc2` to hear an unsynchronized version of that waveform.

<div class="container">
  <tuun-synth description="Synchronized oscillator" 
      open='["std"]' 
      expanded>
    <script type="text/tuun">
      let
        mix = slider("mix", 0.5),
        dual = fn(freq_hz) => let 
          osc1 = $(freq_hz),
          osc2 = reset(osc1, $(add_semitones(freq_hz, 8))),
          // Uncomment to hear the second oscillator without reset
          //osc2 = $(add_semitones(freq_hz, 8)),
        in
          (osc1 * (1 - mix)) + (osc2 * mix)
      in
        dual(220)
    </script>
  </tuun-synth>
</div>

This example does not work, however, if the frequency of synchronized oscillator varies with time. A trivial example would be a frequency sweep as shown here:

```
osc2 = reset(osc1, $(freq_hz + 100 * time))
```

Since the `time` waveform appears within the `reset`, it restarts from 0.0 at the beginning of each period of `osc1`. If `freq_hz` is 220, the `time` waveform never gets larger than about 0.0045, meaning that the second oscillator frequency only varies by about 0.5 Hz (instead of sweeping across 100s of Hz).

The correct way to implement this is to use a `Shared` waveform. We want to compute the frequency of the second oscillator independently of the `reset`, as follows.

```
share(freq_hz + 100 * time, fn(osc2_freq_hz) =>
  ...
  osc2 = reset(osc1, $osc2_freq_hz),
  ...
```

Here, `osc2_freq_hz` will be generated in parallel with the `reset`. The `phase` waveform's accumulator (used inside of `$`) is reset to 0.0 every time `osc1` triggers, but when `phase` reads from the frequency waveform, it will receive samples based on the time that has passed since the beginning of `osc1` (rather than since the beginning of the most recent period of `osc1`).

You can think of each waveform as having its own "clock," which it receives from its parent and passes on to its children. This clock determines that value of a `time` sample as well as the position within a `Fixed` waveform. Whenever it is triggered, a `Reset` waveform restarts its child with a new clock. `Shared` and `Ref`, on the other hand, enable a nested waveform (the `Ref`) to reach up and use the clock of an enclosing waveform (other than its parent).

The example below synchronizes a 10-second frequency sweep to a fixed oscillator at 220 Hz. Again, you can adjust the mix between the two oscillators using the slider.

<div class="container">
  <tuun-synth description="Synchronized oscillator with variable frequency" 
      open='["std"]' 
      expanded>
    <script type="text/tuun">
      let
        mix = slider("mix", 1),
        dual = fn(freq_hz) =>
          share(freq_hz + 100 * time, fn(osc2_freq_hz) =>
          // Replace the above line to hear a version without `share`
          //let osc2_freq_hz = freq_hz + 100 * time in (
          let 
            osc1 = $(freq_hz),   
            osc2 = reset(osc1, $osc2_freq_hz),
          in
            (osc1 * (1 - mix)) + (osc2 * mix))
      in
        dual(220) | fin(time - 10)
    </script>
  </tuun-synth>
</div>

### Repeated Waveforms

Sometimes is useful to repeat a waveform. `Reset` can also be used with a trigger with much longer periods (and therefore lower frequencies).

<div class="container">
  <tuun-synth description="Repeated waveform" 
      open='["std"]' 
      expanded>
    <script type="text/tuun">
      let
        inst = fn(dur, freq_hz) => $freq_hz | fin(time - dur),
        period_secs = slider("period_secs", 1, 0.25, 2),
      in
        reset($(1/period_secs), inst(0.2, 220))
    </script>
  </tuun-synth>
</div>

## Non-periodic Triggers

Tuun does not require that trigger waveforms are periodic, and there are several useful examples of `Alt` that do use non-periodic triggers. For example, `Alt` can be used to implement mathematical functions that express some sort of condition: `min`, `max`, and `abs` can be implemented with `Alt`.

```
min = fn(x, y) => alt(x - y, y, x);
max = fn(x, y) => alt(x - y, x, y);
abs = fn(x) => alt(x, x, -x));
```

When defined using `Alt`, these `min` and `max` define the point-wise minimum and maximum of two waveforms, and `abs` computes the point-wise absolute value. These have the expected behavior when used on constant waveforms; they can also be used to define functions like `clamp` on waveforms and even envelopes.

> Though Tuun also includes a conditional expression `if ... then ... else ...`, it's preferable to use `alt` unless the result will be passed to a function like `nth` or `unfold` that require a constant, integral waveform.

The standard library uses `share` when defining these functions.

```
min = fn(x, y) => share(x, fn(x) => share(y, fn(y) => alt(x - y, y, x)));
max = fn(x, y) => share(x, fn(x) => share(y, fn(y) => alt(x - y, x, y)));
abs = fn(x) => share(x, fn(x) => alt(x, x, -x));
```

There are two important reasons for this approach. First, this implementation is more efficient since samples for each of the parameters will only be generated once. Second, if a parameter contains a `Noise` waveform (which is not deterministic), copying the parameter can yield unexpected results. When a `Noise` waveform is copied for each use of a parameter, each copy will produce different random samples. As the example below shows, this means that `abs_copy` generates random samples in the full range between -1 and 1.

```
abs_copy(noise)
 --> (fn(x) => alt(x, x, -x))(noise)
 --> alt(noise, noise, -noise)
 --> alt([0.1, -0.3, ...], [0.2, -0.4, ...], -[-0.5, 0.7, ...])
 --> alt([0.1, -0.3, ...], [0.2, -0.4, ...], [0.5, -0.7, ...])
 --> [0.2, -0.7, ...]

```

Using a `share`-based implementation avoids this by ensuring that the same samples are used both for the comparison and the result.

<!-- TODO Maybe talk about min/max-based envelopes here? -->

## Extended Example: Band-Limited Square Waves

A square wave is the weighted sum of *all* of the odd harmonics of the fundamental frequency, but in a digital system, only frequencies below the Nyquist frequency can be represented faithfully. Any frequencies above that will be aliased and can lead to inharmonic overtones, as in the case above with a frequency that does not evenly divide the sample rate.

High harmonics — and therefore the aliases — are a result of the sharp discontinuities in a square wave: the edges where the waveform jumps from $-1$ to $1$ and back. To limit aliasing, we want to smooth those edges out, and there are number of techniques to so. For square waves, Tuun's standard library uses polyBLEP: polynomial Band-Limited stEP correction. Rather try to filter out higher frequencies, polyBLEP adjusts a few samples around each edge (in this case, just one on each side). The implementation of polyBLEP will use the `Alt` combinator in a couple of ways. As in the naive square wave, we'll need to drive it with a `Phase` combinator. We'll also use it as part of `max` and to select from cases of functions that are defined piecewise.

PolyBLEP computes the difference between a band-limited step function and the naive one. It scales that difference and uses it as a correction that can be applied to the naive square wave at each edge. The images below show this progression.

| $\text{step}_\text{naive}$ | $\text{step}_\text{band-limited}$ | $\text{step}_\text{correction}$ | $2 \cdot \text{step}_\text{correction}$ | $\text{square}_\text{BLEP}$ |
| -- | -- | -- | -- | -- |
| <img src="blep-step.png" style="width: 15vw;" /> | <img src="blep-blep.png" style="width: 15vw;" /> | <img src="blep-diff.png" style="width: 15vw;" /> | <img src="blep-scaled.png" style="width: 15vw;" /> | <img src="blep-square.png" style="width: 15vw;" /> |


### Deriving the Correction

We have three cases to consider: the sample just before or after a rising edge, the sample just before and after a falling edge, and all of the other samples. We scale the correction by a factor of $2$ since the square wave edge goes from $-1$ to $1$ while the step goes from just $0$ to $1$. Here $T_s = 1/f_s$ is the length time between two samples.

$$
\text{square}_\text{BLEP}[t_i] =
\begin{cases}
\text{square}_\text{naive}[t_i] + 2 \cdot \text{step}_\text{correction}((t_i - t)/T_s) & \text{if rising edge at } t \text{ and } |t_i - t| < T_s \\
\text{square}_\text{naive}[t_i] - 2 \cdot \text{step}_\text{correction}((t_i - t)/T_s) & \text{if falling edge at } t \text{ and } |t_i - t| < T_s \\
\text{square}_\text{naive}[t_i] & \text{otherwise }
\end{cases}
$$

The correction is defined over the continuous range $\tau \in [-1,1]$ in _units of samples_. That is, it is defined between the point $T_s$ seconds before the edge ($\tau = -1$) and the point $T_s$ seconds after the edge ($\tau = 1$). Neither of those endpoints necessarily corresponds to a point in time that will be sampled, but since the edge occurs at $\tau = 0$, the range is big enough to cover the nearest sample that occurs on each side of the edge; even though the correction is continuous, each edge evaluates the correction at two points at most. (The word "sample" is used in two ways here: first, as a point in a waveform or the computation of that point as in "the sample at $t_i$; second, as a measure of time as in "the time elapsed between $t_i$ and $t_{i+1}$ is one sample.")

As noted above, the correction is just the difference between a band-limited step function and a naive one:

$$
\text{step}_\text{correction}(\tau) = \text{step}_\text{band-limited}(\tau) - \text{step}_\text{naive}(\tau)
$$

And the naive step function is of course defined as follows:

$$
\text{step}_\text{naive}(\tau) =
\begin{cases}
0 & \text{if } \tau < 0 \\
1 & \text{if } \tau \ge 0
\end{cases}
$$

A band-limited step is be constructed by taking the integral of a band-limited *impulse*. Tuun uses a polynomial impulse (a "tent" function):

$$
\text{impulse}_\text{band-limited}(\tau) =
\begin{cases}
0 & \text{if } \tau \le {-1} \\
1 + \tau & \text{if } {-1} < \tau \le 0 \\
1 - \tau & \text{if } 0 < \tau \le 1 \\
0 & \text{if } \tau > 1
\end{cases}
$$

This is an approximation of the ideal, but computationally inexpensive and good enough for Tuun's use cases. Taking the integral of this impulse over the range $(-\infty,\tau]$ gives us the step function we want.

$$
\text{step}_\text{band-limited}(\tau) =
\begin{cases}
0 & \text{if } \tau \le {-1} \\
\frac{1}{2} (1 + \tau)^2 & \text{if } {-1} < \tau \le 0 \\
1 - \frac{1}{2} (1 - \tau)^2 & \text{if } 0 < \tau \le 1 \\
1 & \text{if } |\tau| > 1
\end{cases}
$$

Plugging into the definition of the correction above we have:

$$
\text{step}_\text{correction}(\tau) =
\begin{cases}
\frac{1}{2} (1 + \tau)^2 & \text{if } {-1} \le \tau \le 0 \\
-\frac{1}{2} (1 - \tau)^2 & \text{if } 0 < \tau \le 1 \\
\end{cases}
$$

You can see the effect of the correction in this close up of a square wave. Notice that the edge occurs at different points relative to the samples, including one falling edge where it occurs at nearly the same point in time as the sample.

<img src="blep-samples.png" style="width: 70vw;" />

The result is also visible in the spectra below. While polyBLEP doesn't eliminate all of the aliasing, in this case it reduces overtones below 10,000 Hz to below about -60 dB relative to the fundamental frequency.

| naive square wave spectrum | polyBLEP-corrected square wave spectrum |
| -- | -- |
| <img src="blep-naive-spectrum.png" style="width: 33vw;" /> | <img src="blep-blep-spectrum.png" style="width: 33vw;" /> | 


### Coding in Tuun

The Tuun example below shows the implementation of polyBLEP and its application to square waves. The two cases of the $\text{step}_\text{correction}$ function correspond to the last two lines in the definition of `blep` in the code below. (The factors of $\frac{1}{2}$ eliminated by the scaling factor.) The waveforms `u` and `v` both yield values measured in terms of fractional samples; they correspond to the argument $\tau$ that is passed to the correction function.

PolyBLEP relies on a conditional branch: most of the time, we want to pass through the samples from the naive square function and apply the correction for only two samples in each cycle. In Tuun waveforms, `Alt` is the conditional; `blep` uses it through the `max` function (as defined and discussed above).  Since `1 - u` and `1 + v` are each only positive for one sample in each cycle, the result of each `max` is only non-zero for one point in each cycle: those immediately before and after the edge. As a result, the `blep` function returns a "correction" for every point, but most of those corrections are zero.

The example below mixes a naive square wave together with a polyBLEP-corrected square wave. To make low-frequency aliases more audible, the example applies a low-pass filter. Move the "mix" slider to compare them. With the default setting for the fundamental frequency (795 Hz), the most pronounced alias is at 375 Hz.

<div class="container">
  <tuun-synth description="Square wave (with and without anti-aliasing)"
      open='["std"]'
      use='["filters.rbj"]'
      controls
      expanded>
    <script type="text/tuun">
      let
        naive_square = fn(freq_hz) => alt(phase(freq_hz, 0) - 0.5, -1, 1),

        // Returns the polyBLEP correction for a rising edge from -1 to 1 that occurs
        // when phase `t` crosses 0. Phase `t` is in [0, 1) and `dt` is the phase
        // increment per sample. The result is a waveform that is zero everywhere
        // except the point just before the one where `t` resets and the one after that;
        // at those two points, it returns the difference between a naive scaled step
        // function and a band-limited one.
        blep = fn(t, dt) =>
          let
            // `t` is phase and `dt` phase/sample so `u` and `v` are in units of
            // samples.
            // `u` is how many (fractional) samples have passed since the edge;
            u = t / dt,
            // `v` is how many (fractional) samples remain before the next edge,
            // counting *up* to zero.
            v = (t - 1) / dt,
            // Computes the square of `x` without computing `x` twice.
            sq = fn(x) => share(x, fn(x) => x * x),
          in
            // Each factor is positive for only the one sample it corrects, so
            // `max` zeroes the rest.
            sq(max(1 + v, 0))       // the sample before the edge
             - sq(max(1 - u, 0)),   // the sample after the edge

        square = fn(freq_hz) =>
          let
            p = phase(freq_hz, 0),
            dt = freq_hz / sample_rate,     // phase increment per sample
            d = p - 0.5,                    // phase shifted by a half cycle
          in alt(d, -1, 1)                  // naive square
             + blep(p, dt)                  // rising edge
             - blep(d + alt(d, 0, 1), dt),  // falling edge

        frequency = slider("frequency", 795, 100, 1000, "exp"),
        mix = slider("mix", 0),
      in
        (1 - mix) * 0.6 * naive_square(frequency)
        & mix * 0.6 * square(frequency)
        | rbj.lpf2(0.5, 0.7 * frequency)
    </script>
  </tuun-synth>
</div>


<script type="module" src="tuun/tuun-synth.js"></script>
