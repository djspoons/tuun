use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fmt::Debug;
use std::io::BufWriter;
use std::path;
use std::sync::mpsc;
use std::time::Duration;

extern crate sdl2;
use sdl2::audio;

use crate::clock::Instant;
use crate::generator;
use crate::waveform;

/// The largest difference allowed between the tracker's sample clock and the
/// wall clock before the tracker resynchronizes with the wall clock.
// Measured with SDL2 on macOS (1024-sample buffers at 44.1 kHz), callbacks
// arrive evenly with no burst at startup, and the audio clock runs about 6.5
// ppm fast, so this resyncs about every 27 minutes. Late callbacks put the
// wall-clock estimate up to ~6 ms ahead of the sample clock before catching up,
// so a smaller symmetric threshold would trigger spurious resyncs; tightening
// it would need a tighter bound only when the sample clock runs ahead.
const MAX_CLOCK_ERROR: Duration = Duration::from_millis(10);

/// Selects the waveforms a command or query applies to.
pub trait Select<I>: Clone + fmt::Debug + Send {
    /// Returns true when the waveform identified by `id` is selected.
    fn matches(&self, id: &I) -> bool;
}

/// A waveform identifier with an associated selector type for addressing one
/// waveform or a family of related waveforms.
pub trait Id: Clone + fmt::Debug + Send + PartialEq {
    type Selector: Select<Self>;
}

/// When a played waveform starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// The given time after the start of the buffer being generated when the
    /// tracker receives the command.
    After(Duration),
    /// At the given instant. An instant already past plays from where the
    /// waveform would be by now, dropping what was missed.
    At(Instant),
}

impl Start {
    /// The start of the buffer being generated when the tracker receives the
    /// command.
    pub const NOW: Start = Start::After(Duration::ZERO);

    /// Returns the start `offset` after this one.
    pub fn later(self, offset: Duration) -> Start {
        match self {
            Start::After(delay) => Start::After(delay + offset),
            Start::At(instant) => Start::At(instant + offset),
        }
    }
}

pub enum Command<I: Id, M> {
    Play {
        // A unique id for this waveform
        id: I,
        waveform: waveform::Waveform<M>,
        start: Start,
        // If set, play this waveform in a loop
        repeat_every: Option<Duration>,
    },
    // Immediately modify every active and pending waveform matched by the
    // selector to replace any marked waveform with the given mark_id with the
    // new waveform.
    Modify {
        selector: I::Selector,
        mark_id: M,
        waveform: waveform::Waveform<M>,
    },
    // Process each command in order against the same buffer, so their
    // `Start::After` starts share one origin.
    Batch(Vec<Command<I, M>>),
    // Remove matching pending waveforms. With `after`, only those starting at
    // or after that instant are removed; matching pending waveforms starting
    // earlier lose their repeat instead, so an in-progress cycle finishes but
    // nothing re-queues.
    RemovePending {
        selector: I::Selector,
        after: Option<Instant>,
    },
}

#[derive(Debug, Clone)]
pub struct Status<I>
where
    I: Clone + Send,
{
    pub buffer_start: Instant,
    /// The start of each waveform that is active, pending, or finished during
    /// this status's buffer; a waveform both active and pending (repeating)
    /// appears once for each.
    pub start_times: Vec<(I, Instant)>,
    // The current tracker load, the ratio of sample frequency to samples generated per second
    pub tracker_load: Option<f32>,
    // The number of buffers allocated while generating this status's buffer
    pub allocations: Option<usize>,
}

impl<I: Id> Status<I> {
    /// Returns whether a waveform matched by `selector` starts after `when`.
    pub fn has_pending(&self, when: Instant, selector: &I::Selector) -> bool {
        self.next_pending_start(when, selector).is_some()
    }

    /// Returns whether a waveform matched by `selector` started at or before
    /// `when`.
    pub fn has_active(&self, when: Instant, selector: &I::Selector) -> bool {
        self.start_times
            .iter()
            .any(|(id, start)| selector.matches(id) && *start <= when)
    }

    /// Returns the earliest start after `when` of a waveform matched by
    /// `selector`, or `None` when none is pending.
    pub fn next_pending_start(&self, when: Instant, selector: &I::Selector) -> Option<Instant> {
        self.start_times
            .iter()
            .filter(|(id, start)| selector.matches(id) && *start > when)
            .map(|(_, start)| *start)
            .min()
    }
}

/// The placement on the clock of one callback's output samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleHeader {
    /// When the first of these samples plays.
    pub buffer_start: Instant,
    /// How many samples follow this header in the sample ring.
    pub written: usize,
    /// How many samples were dropped, because a ring was full, since the previous header.
    pub dropped: usize,
}

/// The audio thread's end of the sample and header rings.
pub struct SampleProducer {
    samples: rtrb::Producer<f32>,
    headers: rtrb::Producer<SampleHeader>,
    // Samples dropped since the last header pushed.
    dropped: usize,
}

/// The UI's end of the sample and header rings.
pub struct SampleConsumer {
    pub samples: rtrb::Consumer<f32>,
    pub headers: rtrb::Consumer<SampleHeader>,
}

/// Returns both ends of a new pair of rings holding `sample_capacity` samples
/// and `header_capacity` headers.
pub fn sample_rings(
    sample_capacity: usize,
    header_capacity: usize,
) -> (SampleProducer, SampleConsumer) {
    let (sample_producer, sample_consumer) = rtrb::RingBuffer::new(sample_capacity);
    let (header_producer, header_consumer) = rtrb::RingBuffer::new(header_capacity);
    (
        SampleProducer {
            samples: sample_producer,
            headers: header_producer,
            dropped: 0,
        },
        SampleConsumer {
            samples: sample_consumer,
            headers: header_consumer,
        },
    )
}

impl SampleProducer {
    /// Pushes `samples` and then a header placing them at `buffer_start`, or,
    /// when either ring lacks room, pushes nothing and counts them as dropped.
    ///
    /// Never blocks or allocates.
    pub fn push(&mut self, buffer_start: Instant, samples: &[f32]) {
        if self.headers.slots() >= 1 && self.samples.slots() >= samples.len() {
            // The samples go first: once the consumer pops a header, every
            // sample it describes has already been published to the sample
            // ring.
            self.samples
                .push_entire_slice(samples)
                .expect("the sample ring was checked for room");
            self.headers
                .push(SampleHeader {
                    buffer_start,
                    written: samples.len(),
                    dropped: self.dropped,
                })
                .expect("the header ring was checked for room");
            self.dropped = 0;
        } else {
            self.dropped = self.dropped.saturating_add(samples.len());
        }
    }
}

struct ActiveWaveform<I, M>
where
    I: Clone,
    M: Clone,
{
    id: I,
    waveform: generator::Waveform<M>,
    start: Instant,
    // Open files used by Captured waveforms
    capture_state: HashMap<String, hound::WavWriter<BufWriter<std::fs::File>>>,
}

#[derive(Debug, Clone)]
struct PendingWaveform<I, M>
where
    M: Clone,
{
    id: I,
    // Initialized when the waveform becomes active.
    waveform: waveform::Waveform<M>,
    start: Instant,
    repeat_every: Option<Duration>,
}

pub struct Tracker<I, M>
where
    I: Id,
    M: Clone + Send + fmt::Display,
{
    sample_rate: u32,
    captured_output_dir: path::PathBuf,
    captured_file_prefix: String,
    command_receiver: mpsc::Receiver<Command<I, M>>,
    status_sender: mpsc::Sender<Status<I>>,
    sample_producer: SampleProducer,
    output_latency: Duration,

    // The time at which the first sample counted by `samples_elapsed` plays;
    // set by the first callback.
    clock_origin: Option<Instant>,
    samples_elapsed: u64,

    // Persistent generation state
    active_waveforms: Vec<ActiveWaveform<I, M>>,
    pending_waveforms: Vec<PendingWaveform<I, M>>, // sorted by start time
    // Distinguishes the files captured during one run, which share a prefix, and which share a
    // file stem too whenever concurrent voices of one program capture at once.
    next_capture_serial: u64,
}

impl<I, M> Tracker<I, M>
where
    I: Id,
    M: Clone + Send + Debug + PartialEq + fmt::Display,
{
    /// Returns a new tracker that implements `audio::AudioCallback` and
    /// processes commands from `command_receiver`.
    ///
    /// Every callback's output samples go to `sample_producer`. Each captured
    /// file is named from `captured_file_prefix`, the capture's own file stem,
    /// and a serial number. `output_latency` is the time from the start of a
    /// callback until the first sample it generates plays.
    pub fn new(
        sample_rate: u32,
        captured_output_dir: path::PathBuf,
        captured_file_prefix: String,
        command_receiver: mpsc::Receiver<Command<I, M>>,
        status_sender: mpsc::Sender<Status<I>>,
        sample_producer: SampleProducer,
        output_latency: Duration,
    ) -> Tracker<I, M> {
        Tracker {
            sample_rate,
            captured_output_dir,
            captured_file_prefix,
            command_receiver,
            status_sender,
            sample_producer,
            output_latency,

            clock_origin: None,
            samples_elapsed: 0,

            active_waveforms: Vec::new(),
            pending_waveforms: Vec::new(),
            next_capture_serial: 0,
        }
    }

    /// Opens a WAV writer for every `Captured` waveform in the tree, keyed by its file stem.
    ///
    /// Each writer is given a file of its own, so that separate calls write separate files even
    /// when their stems collide.
    fn process_captured<S>(
        &mut self,
        waveform: &waveform::Waveform<M, S>,
        out: &mut HashMap<String, hound::WavWriter<BufWriter<std::fs::File>>>,
    ) {
        use waveform::Waveform::*;
        match waveform {
            Const(_) | Time(_) | Noise | Fixed(_, _) | Ref(_) => {}
            // TODO think harder about captures for the other sub-waveforms in these cases
            Fin { waveform, .. }
            | Alt {
                trigger: waveform, ..
            }
            | Marked { waveform, .. } => {
                self.process_captured(waveform, out);
            }
            Phase {
                frequency: a,
                offset: b,
                ..
            }
            | Append(a, b, _)
            | BinaryOp(_, a, b)
            | Shared {
                waveform: a,
                body: b,
                ..
            } => {
                self.process_captured(a, out);
                self.process_captured(b, out);
            }
            UnaryOp(_, a) => {
                self.process_captured(a, out);
            }
            Reset {
                trigger, waveform, ..
            } => {
                self.process_captured(trigger, out);
                self.process_captured(waveform, out);
            }
            Filter {
                waveform,
                feed_forward,
                feedback,
                ..
            } => {
                self.process_captured(waveform, out);
                for waveform in feed_forward.iter() {
                    self.process_captured(waveform, out);
                }
                for waveform in feedback.iter() {
                    self.process_captured(waveform, out);
                }
            }
            Captured {
                file_stem,
                waveform,
            } => {
                use hound::{SampleFormat, WavSpec, WavWriter};
                self.process_captured(waveform, out);
                if out.contains_key(file_stem) {
                    // TODO in theory we could check for this earlier
                    panic!("Captured waveform with duplicate file stem: {}", file_stem);
                }
                let file_name = format!(
                    "{}_{}_{}.wav",
                    self.captured_file_prefix, file_stem, self.next_capture_serial
                );
                self.next_capture_serial += 1;
                let path = self.captured_output_dir.join(file_name);
                let file = std::fs::File::create(path).expect("Failed to create file");
                let spec = WavSpec {
                    channels: 1,
                    sample_rate: self.sample_rate,
                    bits_per_sample: 32,
                    sample_format: SampleFormat::Float,
                };
                let writer = WavWriter::new(BufWriter::new(file), spec)
                    .expect("Failed to create WAV writer");
                out.insert(file_stem.clone(), writer);
            }
        }
    }
}

/// The latency the audio device adds after SDL2's queue of buffers.
// Measured on macOS with the development machine's usual speakers as about 24
// ms from a key strike, at both 1024 and 2048 samples, which includes a few ms
// of MIDI input latency; with this value, a key strike's sound started 3.5 ms
// after the tracker's prediction.
const SDL_DEVICE_LATENCY: Duration = Duration::from_millis(21);

/// Returns the time from the start of an SDL2 audio callback on macOS until the
/// first sample it generates plays, for buffers of `buffer_samples` samples at
/// `sample_rate`.
///
/// SDL2 keeps several buffers queued and refills each one as it finishes
/// playing, behind the rest, so a callback's samples play after the rest of the
/// queue and then the device's own latency.
pub fn sdl_output_latency(sample_rate: u32, buffer_samples: u32) -> Duration {
    // In src/audio/coreaudio/SDL_coreaudio.m (the same in SDL2 2.26.4 and 2.32.2), SDL2 queues 2
    // buffers, or ceil(15 ms / buffer) * 2 when a buffer lasts less than 15 ms.
    let buffer = duration_from_samples(buffer_samples as u64, sample_rate);
    let minimum = Duration::from_millis(15);
    let queued = if buffer < minimum {
        minimum.div_duration_f64(buffer).ceil() as u32 * 2
    } else {
        2
    };
    buffer * (queued - 1) + SDL_DEVICE_LATENCY
}

/// Returns how long `samples` samples play for at `sample_rate`.
fn duration_from_samples(samples: u64, sample_rate: u32) -> Duration {
    Duration::from_nanos((samples as u128 * 1_000_000_000 / sample_rate as u128) as u64)
}

/// Returns `a - b` in milliseconds, negative when `a` is earlier than `b`.
fn signed_millis(a: Instant, b: Instant) -> f64 {
    if a >= b {
        (a - b).as_secs_f64() * 1e3
    } else {
        -(b - a).as_secs_f64() * 1e3
    }
}

impl<I, M> audio::AudioCallback for Tracker<I, M>
where
    I: Id,
    M: Clone + Debug + Send + PartialEq + fmt::Display,
{
    type Channel = f32;

    fn callback(&mut self, out: &mut [f32]) {
        // The wall-clock estimate of when the first sample of this buffer plays.
        let expected_start = Instant::now() + self.output_latency;
        let buffer_start = self.next_buffer_start(expected_start);
        // Check to see if we have any new commands
        self.empty_command_queue(buffer_start);

        let mut status_to_send = Status {
            buffer_start,
            start_times: Vec::new(),
            tracker_load: None,
            allocations: None,
        };

        // Now generate!
        let generate_start = Instant::now();
        let (finished, allocations) = self.generate(buffer_start, out);
        self.sample_producer.push(buffer_start, out);
        status_to_send.tracker_load = Some(
            self.sample_rate as f32 / (out.len() as f32 / generate_start.elapsed().as_secs_f32()),
        );
        status_to_send.allocations = Some(allocations);

        // Copy the starts of finished, active and pending waveforms into the
        // status.
        for active in finished.iter().chain(&self.active_waveforms) {
            status_to_send
                .start_times
                .push((active.id.clone(), active.start));
        }
        for pending in &self.pending_waveforms {
            status_to_send
                .start_times
                .push((pending.id.clone(), pending.start));
        }

        self.status_sender.send(status_to_send).unwrap();
        self.samples_elapsed += out.len() as u64;
    }
}

impl<I, M> Tracker<I, M>
where
    I: Id,
    M: Clone + Debug + Send + PartialEq + fmt::Display,
{
    /// Returns the time at which the next buffer starts playing, as counted by
    /// the samples generated so far. Modifies waveforms as necessary.
    ///
    /// Counting samples keeps each waveform's start aligned with the samples
    /// it generates. When the count strays from `expected` (the wall-clock
    /// estimate) by more than `MAX_CLOCK_ERROR`, resynchronizes to `expected`
    /// and shifts every active and pending waveform by the same amount.
    fn next_buffer_start(&mut self, expected: Instant) -> Instant {
        let origin = *self.clock_origin.get_or_insert(expected);
        let counted = origin + duration_from_samples(self.samples_elapsed, self.sample_rate);
        if expected.max(counted) - expected.min(counted) <= MAX_CLOCK_ERROR {
            return counted;
        }
        log::info!(
            "Resynchronizing tracker clock from {:?} to {:?} (diff is {:.3} ms)",
            counted,
            expected,
            signed_millis(counted, expected)
        );
        let shift = |t: &mut Instant| {
            if expected > counted {
                *t += expected - counted;
            } else {
                *t -= counted - expected;
            }
        };
        for active in &mut self.active_waveforms {
            shift(&mut active.start);
        }
        for pending in &mut self.pending_waveforms {
            shift(&mut pending.start);
        }
        self.clock_origin = Some(expected);
        self.samples_elapsed = 0;
        expected
    }

    // buffer_start is the time corresponding to the beginning of the current buffer
    fn process_command(&mut self, command: Command<I, M>, buffer_start: Instant) {
        match command {
            Command::Play {
                id,
                waveform,
                start,
                repeat_every,
            } => {
                if let Some(duration) = repeat_every {
                    log::debug!(
                        "Received command to play waveform {:?} at {:?} and every {:?}: {}",
                        id,
                        start,
                        duration,
                        waveform
                    );
                } else {
                    log::debug!(
                        "Received command to play waveform {:?} at {:?}: {}",
                        id,
                        start,
                        waveform
                    );
                }
                self.pending_waveforms.push(PendingWaveform {
                    id,
                    waveform,
                    start: match start {
                        Start::After(delay) => buffer_start + delay,
                        Start::At(instant) => instant,
                    },
                    repeat_every,
                });
                self.pending_waveforms.sort_by_key(|w| w.start);
            }
            Command::Modify {
                selector,
                mark_id,
                waveform,
            } => {
                log::debug!(
                    "Received command to replace mark {:?} in waveforms {:?} with new waveform: {}",
                    mark_id,
                    selector,
                    waveform
                );
                let initialized = generator::initialize_state(waveform.clone());
                for active in &mut self.active_waveforms {
                    if selector.matches(&active.id) {
                        waveform::substitute(&mut active.waveform, &mark_id, &initialized);
                        log::trace!("  new active waveform is: {}", active.waveform);
                    }
                }
                for pending in &mut self.pending_waveforms {
                    if selector.matches(&pending.id) {
                        waveform::substitute(&mut pending.waveform, &mark_id, &waveform);
                        log::trace!("  new pending waveform is: {}", pending.waveform);
                    }
                }
            }
            Command::Batch(commands) => {
                for command in commands {
                    self.process_command(command, buffer_start);
                }
            }
            Command::RemovePending { selector, after } => {
                log::debug!(
                    "Received command to remove pending waveforms {:?} after {:?}",
                    selector,
                    after
                );
                match after {
                    None => self.pending_waveforms.retain(|w| !selector.matches(&w.id)),
                    Some(after) => {
                        self.pending_waveforms
                            .retain(|w| !(selector.matches(&w.id) && w.start >= after));
                        for pending in &mut self.pending_waveforms {
                            if selector.matches(&pending.id) {
                                pending.repeat_every = None;
                            }
                        }
                    }
                }
            }
        }
    }

    fn empty_command_queue(&mut self, buffer_start: Instant) {
        loop {
            match self.command_receiver.try_recv() {
                Ok(command) => self.process_command(command, buffer_start),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(e) => log::warn!("Error receiving command: {:?}", e),
            }
        }
    }

    /// Generate from pending waveforms and active waveforms, filling the out buffer.
    ///
    /// Returns the set of active waveforms that finished generating and the number of samples allocated.
    fn generate(
        &mut self,
        buffer_start: Instant,
        out: &mut [f32],
    ) -> (Vec<ActiveWaveform<I, M>>, usize) {
        let mut allocations: usize = 0;
        // We'll generate in segments based on the set of active waveforms at a given time
        let mut segment_start = buffer_start;
        let mut segment_length = out.len();

        // Keep track of any active waveforms that finish generating
        let mut finished = Vec::new();
        out.fill(0.0);

        let mut filled = 0; // How much of the out buffer we've filled so far
        while filled < out.len() {
            // Check to see if any pending waveform starts at or before segment_start. If so, promote
            // them active waveforms.
            while !self.pending_waveforms.is_empty() {
                if self.pending_waveforms[0].start <= segment_start {
                    let mut pending = self.pending_waveforms.remove(0);
                    /*
                    log::debug!(
                        "Activating waveform {:?} with start {:?} at time {:?}",
                        pending.id, pending.start, segment_start
                    );
                    */
                    let mut waveform = generator::initialize_state(pending.waveform.clone());
                    let mut capture_state = HashMap::new();
                    self.process_captured(&waveform, &mut capture_state);
                    if pending.start < segment_start {
                        // If the pending waveform starts before the segment start, then we need to
                        // adjust the position.
                        let delta_samples = ((segment_start - pending.start).as_secs_f32()
                            * self.sample_rate as f32)
                            .round() as usize;
                        if delta_samples > 0 {
                            if delta_samples > 1 {
                                log::debug!(
                                    "Adjusting waveform {:?} position by {} samples",
                                    pending.id,
                                    delta_samples
                                );
                            }
                            // We need to actually generate and discard these samples to make sure that any stateful
                            // waveforms are properly initialized.
                            let mut generator = generator::Generator::new(self.sample_rate);
                            let capture_state = RefCell::new(&mut capture_state);
                            generator.capture_state = Some(capture_state);
                            let mut tmp = vec![0.0; delta_samples];
                            allocations += 1;
                            _ = generator.generate(&mut waveform, &mut tmp);
                            allocations += generator.allocations;
                        }
                    }
                    self.active_waveforms.push(ActiveWaveform {
                        id: pending.id.clone(),
                        start: pending.start,
                        waveform,
                        capture_state,
                    });

                    if let Some(repeat_every) = pending.repeat_every {
                        // If it's repeating, find the next start time that's after segment_start
                        pending.start += repeat_every;
                        // Check to see if we've missed one or more repetitions.
                        while pending.start <= segment_start {
                            pending.start += repeat_every;
                            log::warn!("Missed repetition of waveform {:?}...", pending.id);
                        }
                        /*
                        println!(
                            "Scheduling waveform {:?} to repeat at {:?}",
                            pending.id, pending.start,
                        );
                        */
                        self.pending_waveforms.push(pending);
                        self.pending_waveforms.sort_by_key(|w| w.start);
                    }
                } else {
                    // Set the length of the current segment to the start of the next pending waveform
                    // We take the ceiling here to make sure that we don't create a segment that is shorter
                    // than the duration of a single sample.
                    segment_length = segment_length.min(
                        ((self.pending_waveforms[0].start - segment_start).as_secs_f32()
                            * self.sample_rate as f32)
                            .ceil() as usize,
                    );
                    break;
                }
            }

            // Finally, walk through the waveforms and generate samples up to the next start. If there
            // are no active waveforms, then just updated filled and continue.
            if self.active_waveforms.is_empty() {
                filled += segment_length;
                segment_start =
                    buffer_start + duration_from_samples(filled as u64, self.sample_rate);
                segment_length = out.len() - filled;
                continue;
            }

            let mut i = 0;
            let mut tmp = vec![0.0; segment_length];
            allocations += 1;
            while i < self.active_waveforms.len() {
                let active = &mut self.active_waveforms[i];
                let len;
                {
                    let mut generator = generator::Generator::new(self.sample_rate);
                    let capture_state = RefCell::new(&mut active.capture_state);
                    generator.capture_state = Some(capture_state);
                    len = generator.generate(&mut active.waveform, &mut tmp);
                    allocations += generator.allocations;
                }
                if len > segment_length {
                    panic!(
                        "Generated more samples than desired: {} > {} for waveform id {:?}: {:?}",
                        len, segment_length, active.id, active.waveform
                    );
                }
                // Add the generated samples to the output buffer (which was pre-zeroed)
                for (j, &x) in tmp[..len].iter().enumerate() {
                    out[filled + j] += x;
                }
                if len < segment_length {
                    // If we didn't generate enough samples, then remove this waveform from the active list
                    /*
                    println!(
                        "Removing waveform {:?} at time {:?} (len = {}, segment_length = {})",
                        active.id,
                        segment_start
                            + Duration::from_secs_f32(tmp.len() as f32 / self.sample_rate as f32),
                        len,
                        segment_length,
                    );
                    */
                    let active = self.active_waveforms.remove(i);
                    finished.push(active);
                } else {
                    i += 1;
                }
            }
            filled += segment_length;
            segment_start = buffer_start + duration_from_samples(filled as u64, self.sample_rate);
            segment_length = out.len() - filled;
        }
        (finished, allocations)
    }
}

#[cfg(test)]
mod tests {
    use mock_instant::thread_local::MockClock;
    use sdl2::audio::AudioCallback;

    use crate::ids::{MarkId, WaveformId, WaveformSelector};

    use super::*;

    /// A tracker under test with its command sender, status receiver and sample
    /// consumer.
    type TestTracker = (
        Tracker<WaveformId, MarkId>,
        mpsc::Sender<Command<WaveformId, MarkId>>,
        mpsc::Receiver<Status<WaveformId>>,
        SampleConsumer,
    );

    /// Returns a tracker whose sample rings hold `sample_capacity` samples and
    /// `header_capacity` headers.
    fn test_tracker_with_rings(sample_capacity: usize, header_capacity: usize) -> TestTracker {
        let (command_sender, command_receiver) = mpsc::channel();
        let (status_sender, status_receiver) = mpsc::channel();
        let (sample_producer, sample_consumer) = sample_rings(sample_capacity, header_capacity);
        let tracker = Tracker::new(
            8000,
            path::PathBuf::new(),
            String::new(),
            command_receiver,
            status_sender,
            sample_producer,
            Duration::ZERO,
        );
        (tracker, command_sender, status_receiver, sample_consumer)
    }

    fn test_tracker() -> TestTracker {
        test_tracker_with_rings(256, 4)
    }

    /// Pops a header and then the samples it describes.
    fn pop_callback(consumer: &mut SampleConsumer) -> (SampleHeader, Vec<f32>) {
        let header = consumer.headers.pop().expect("expected a header");
        let samples = consumer
            .samples
            .read_chunk(header.written)
            .expect("expected the header's samples")
            .into_iter()
            .collect();
        (header, samples)
    }

    fn marked(mark: MarkId, value: f32) -> waveform::Waveform<MarkId> {
        waveform::Waveform::Marked {
            id: mark,
            waveform: Box::new(waveform::Waveform::Const(value)),
        }
    }

    fn play(id: WaveformId, waveform: waveform::Waveform<MarkId>) -> Command<WaveformId, MarkId> {
        Command::Play {
            id,
            waveform,
            start: Start::NOW,
            repeat_every: None,
        }
    }

    #[test]
    fn callback_pushes_its_samples_and_then_a_header() {
        let (mut tracker, sender, status_receiver, mut consumer) = test_tracker();
        sender
            .send(play(WaveformId::Program(0), waveform::Waveform::Const(0.5)))
            .unwrap();
        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);

        let status = status_receiver.try_recv().unwrap();
        let (header, samples) = pop_callback(&mut consumer);
        assert_eq!(
            header,
            SampleHeader {
                buffer_start: status.buffer_start,
                written: out.len(),
                dropped: 0,
            }
        );
        assert_eq!(samples, out);
        assert!(consumer.headers.is_empty());
        assert!(consumer.samples.is_empty());
    }

    #[test]
    fn callback_without_room_for_its_samples_counts_them_as_dropped() {
        // Room for the first buffer but not the second.
        let (mut tracker, _sender, _status_receiver, mut consumer) = test_tracker_with_rings(96, 4);
        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);
        tracker.callback(&mut out);
        assert_eq!(
            consumer.headers.slots(),
            1,
            "only the first buffer is pushed"
        );

        let (first, _) = pop_callback(&mut consumer);
        assert_eq!(first.dropped, 0);
        tracker.callback(&mut out);
        let (next, samples) = pop_callback(&mut consumer);
        assert_eq!(next.dropped, out.len());
        assert_eq!(samples.len(), out.len());
    }

    #[test]
    fn callback_without_room_for_its_header_pushes_nothing() {
        let (mut tracker, _sender, _status_receiver, mut consumer) =
            test_tracker_with_rings(256, 1);
        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);
        let samples_held = consumer.samples.slots();
        tracker.callback(&mut out);
        assert_eq!(
            consumer.samples.slots(),
            samples_held,
            "no samples are pushed without room for their header"
        );

        pop_callback(&mut consumer);
        tracker.callback(&mut out);
        let (next, _) = pop_callback(&mut consumer);
        assert_eq!(next.dropped, out.len());
    }

    #[test]
    fn modify_all_keys_rewrites_every_key_waveform() {
        let (mut tracker, sender, _status_receiver, _samples) = test_tracker();
        let mut out = vec![0.0f32; 64];

        sender
            .send(play(WaveformId::Key(60), marked(MarkId::Amplitude, 1.0)))
            .unwrap();
        sender
            .send(play(WaveformId::Key(62), marked(MarkId::Amplitude, 1.0)))
            .unwrap();
        sender
            .send(play(WaveformId::Program(0), marked(MarkId::Amplitude, 1.0)))
            .unwrap();
        tracker.callback(&mut out);
        assert_eq!(out[0], 3.0);

        sender
            .send(Command::Modify {
                selector: WaveformSelector::AllKeys,
                mark_id: MarkId::Amplitude,
                waveform: marked(MarkId::Amplitude, 0.0),
            })
            .unwrap();
        tracker.callback(&mut out);
        assert_eq!(out[0], 1.0);
    }

    #[test]
    fn modify_only_selector_targets_one_waveform() {
        let (mut tracker, sender, _status_receiver, _samples) = test_tracker();
        let mut out = vec![0.0f32; 64];

        sender
            .send(play(WaveformId::Key(60), marked(MarkId::Amplitude, 1.0)))
            .unwrap();
        sender
            .send(play(WaveformId::Key(62), marked(MarkId::Amplitude, 2.0)))
            .unwrap();
        tracker.callback(&mut out);
        assert_eq!(out[0], 3.0);

        sender
            .send(Command::Modify {
                selector: WaveformSelector::Only(WaveformId::Key(60)),
                mark_id: MarkId::Amplitude,
                waveform: marked(MarkId::Amplitude, 0.0),
            })
            .unwrap();
        tracker.callback(&mut out);
        assert_eq!(out[0], 2.0);
    }

    #[test]
    fn remove_pending_program_voices_removes_program_and_step_waveforms() {
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let mut out = vec![0.0f32; 64];

        let start = Start::At(Instant::now() + Duration::from_secs(60));
        for id in [
            WaveformId::Program(3),
            WaveformId::Step {
                program: 3,
                sixteenth: 0,
            },
            WaveformId::Key(60),
        ] {
            sender
                .send(Command::Play {
                    id,
                    waveform: waveform::Waveform::Const(1.0),
                    start,
                    repeat_every: None,
                })
                .unwrap();
        }
        sender
            .send(Command::RemovePending {
                selector: WaveformSelector::ProgramVoices(3),
                after: None,
            })
            .unwrap();
        tracker.callback(&mut out);

        let status = status_receiver.try_recv().expect("expected a status");
        let remaining: Vec<_> = status.start_times.iter().map(|(id, _)| id).collect();
        assert_eq!(remaining, vec![&WaveformId::Key(60)]);
    }

    #[test]
    fn remove_pending_after_keeps_current_cycle_and_clears_repeat() {
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let mut out = vec![0.0f32; 64];

        let now = Instant::now();
        let current_cycle_step = WaveformId::Step {
            program: 3,
            sixteenth: 2,
        };
        // A step of the in-progress cycle: starts immediately, repeating.
        sender
            .send(Command::Play {
                id: current_cycle_step.clone(),
                waveform: waveform::Waveform::Const(1.0),
                start: Start::NOW,
                repeat_every: Some(Duration::from_secs(1)),
            })
            .unwrap();
        // A step already re-queued for the next cycle.
        sender
            .send(Command::Play {
                id: WaveformId::Step {
                    program: 3,
                    sixteenth: 0,
                },
                waveform: waveform::Waveform::Const(1.0),
                start: Start::At(now + Duration::from_secs(10)),
                repeat_every: Some(Duration::from_secs(1)),
            })
            .unwrap();
        sender
            .send(Command::RemovePending {
                selector: WaveformSelector::ProgramVoices(3),
                after: Some(now + Duration::from_secs(5)),
            })
            .unwrap();
        tracker.callback(&mut out);

        // The next-cycle step is gone; the current-cycle step still played —
        // and exactly once: with its repeat cleared it left no re-queued
        // pending copy behind.
        assert_eq!(out[0], 1.0);
        let status = status_receiver.try_recv().expect("expected a status");
        let remaining: Vec<_> = status.start_times.iter().map(|(id, _)| id).collect();
        assert_eq!(remaining, vec![&current_cycle_step]);
    }

    /// Starts relative to the receiving buffer begin at that buffer's start, so
    /// a waveform played now loses none of its samples.
    #[test]
    fn batched_after_starts_offset_from_the_receiving_buffer() {
        use waveform::Waveform::Fixed;
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let later = Duration::from_secs(10);
        sender
            .send(Command::Batch(vec![
                Command::Play {
                    id: WaveformId::Program(0),
                    waveform: Fixed(vec![1.0, 2.0, 3.0], ()),
                    start: Start::NOW,
                    repeat_every: None,
                },
                Command::Play {
                    id: WaveformId::Program(1),
                    waveform: Fixed(vec![1.0], ()),
                    start: Start::After(later),
                    repeat_every: None,
                },
            ]))
            .unwrap();
        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);

        assert_eq!(out[..4], [1.0, 2.0, 3.0, 0.0]);
        let status = status_receiver.try_recv().unwrap();
        let start = status.buffer_start;
        assert_eq!(
            status.start_times,
            vec![
                (WaveformId::Program(0), start),
                (WaveformId::Program(1), start + later),
            ]
        );
    }

    #[test]
    fn status_reports_the_starts_of_finished_active_and_pending_waveforms() {
        use waveform::Waveform::{Const, Fixed};
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let now = Instant::now();
        let later = now + Duration::from_secs(10);
        // Finishes within the first buffer.
        sender
            .send(play(WaveformId::Program(0), Fixed(vec![1.0; 8], ())))
            .unwrap();
        sender
            .send(play(WaveformId::Program(1), Const(1.0)))
            .unwrap();
        sender
            .send(Command::Play {
                id: WaveformId::Program(2),
                waveform: Const(1.0),
                start: Start::At(later),
                repeat_every: None,
            })
            .unwrap();
        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);

        let status = status_receiver.try_recv().unwrap();
        let start = status.buffer_start;
        assert_eq!(
            status.start_times,
            vec![
                (WaveformId::Program(0), start),
                (WaveformId::Program(1), start),
                (WaveformId::Program(2), later),
            ]
        );
        tracker.callback(&mut out);
        let ids: Vec<_> = status_receiver
            .try_recv()
            .unwrap()
            .start_times
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec![WaveformId::Program(1), WaveformId::Program(2)]);
    }

    #[test]
    fn status_selector_queries_distinguish_active_and_pending() {
        MockClock::set_time(Duration::from_secs(60));
        let now = Instant::now();
        let later = now + Duration::from_secs(1);
        let status = Status::<WaveformId> {
            buffer_start: now,
            start_times: vec![
                (WaveformId::Program(3), later + Duration::from_secs(1)),
                (
                    WaveformId::Step {
                        program: 3,
                        sixteenth: 4,
                    },
                    later,
                ),
                (WaveformId::Key(60), now - Duration::from_secs(1)),
            ],
            tracker_load: None,
            allocations: None,
        };

        let voices = WaveformSelector::ProgramVoices(3);
        assert!(status.has_pending(now, &voices));
        assert!(!status.has_active(now, &voices));
        assert_eq!(status.next_pending_start(now, &voices), Some(later));

        assert!(status.has_active(now, &WaveformSelector::AllKeys));
        assert!(!status.has_pending(now, &WaveformSelector::AllKeys));
        assert_eq!(
            status.next_pending_start(now, &WaveformSelector::AllKeys),
            None
        );

        let only = WaveformSelector::Only(WaveformId::Key(60));
        assert!(status.has_active(now, &only));
        let other = WaveformSelector::Only(WaveformId::Key(61));
        assert!(!status.has_active(now, &other));
    }

    #[test]
    fn concurrent_captures_sharing_a_stem_write_separate_files() {
        let dir =
            std::env::temp_dir().join(format!("tuun_concurrent_captures_{}", std::process::id()));
        _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (command_sender, command_receiver) = mpsc::channel();
        let (status_sender, _status_receiver) = mpsc::channel();
        let (sample_producer, _sample_consumer) = sample_rings(64, 1);
        let mut tracker = Tracker::new(
            8000,
            dir.clone(),
            "tuun_run".to_string(),
            command_receiver,
            status_sender,
            sample_producer,
            Duration::ZERO,
        );

        let captured = |value| waveform::Waveform::Captured {
            file_stem: "shared".to_string(),
            waveform: Box::new(waveform::Waveform::Const(value)),
        };
        command_sender
            .send(play(WaveformId::Program(0), captured(1.0)))
            .unwrap();
        command_sender
            .send(play(WaveformId::Program(0), captured(2.0)))
            .unwrap();

        let mut out = vec![0.0f32; 64];
        tracker.callback(&mut out);
        assert_eq!(out[0], 3.0, "both voices should sound");

        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            names,
            ["tuun_run_shared_0.wav", "tuun_run_shared_1.wav"],
            "each voice should write its own file, named from the prefix, stem, and serial"
        );
    }

    /// Plays two waveforms that alternate like the Beats timekeepers: each
    /// lasts `length` and repeats every `2 * length`, the second starting
    /// `length` after the first.
    fn play_alternating_beats(
        sender: &mpsc::Sender<Command<WaveformId, MarkId>>,
        length: Duration,
    ) {
        use waveform::Waveform::*;
        let now = Instant::now();
        for (even, offset) in [(false, Duration::ZERO), (true, length)] {
            let beat = Fin {
                length: Box::new(BinaryOp(
                    waveform::BinaryOperator::Subtract,
                    Box::new(Time(())),
                    Box::new(Const(length.as_secs_f32())),
                )),
                waveform: Box::new(Const(0.0)),
                state: (),
            };
            sender
                .send(Command::Play {
                    id: WaveformId::Beats(even),
                    waveform: beat,
                    start: Start::At(now + offset),
                    repeat_every: Some(2 * length),
                })
                .unwrap();
        }
    }

    /// Returns whether the second of the waveforms `play_alternating_beats`
    /// played, each lasting `length`, covers the status's `buffer_start`.
    ///
    /// Panics when neither covers `buffer_start`.
    fn even_beat_covers_buffer_start(status: &Status<WaveformId>, length: Duration) -> bool {
        let covering: Vec<_> = status
            .start_times
            .iter()
            .filter(|(_, start)| {
                *start <= status.buffer_start && status.buffer_start < *start + length
            })
            .collect();
        assert!(
            !covering.is_empty(),
            "no waveform covers {:?}: {:?}",
            status.buffer_start,
            status.start_times
        );
        covering
            .iter()
            .any(|(id, _)| *id == WaveformId::Beats(true))
    }

    #[test]
    fn alternating_repeats_cover_buffer_start_when_the_audio_clock_runs_fast() {
        MockClock::set_time(Duration::from_secs(60));
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let length = Duration::from_millis(100);
        play_alternating_beats(&sender, length);

        // Calling back without waiting generates samples far faster than
        // real time, as an extreme case of an audio clock running fast.
        let mut out = vec![0.0f32; 64];
        let mut even_covered = false;
        for _ in 0..300 {
            tracker.callback(&mut out);
            even_covered |=
                even_beat_covers_buffer_start(&status_receiver.try_recv().unwrap(), length);
        }
        assert!(even_covered, "the second waveform should have played");
    }

    #[test]
    fn alternating_repeats_cover_buffer_start_when_the_audio_clock_runs_slow() {
        MockClock::set_time(Duration::from_secs(60));
        let (mut tracker, sender, status_receiver, _samples) = test_tracker();
        let length = Duration::from_millis(50);
        play_alternating_beats(&sender, length);

        // Waiting longer than each 8ms buffer between callbacks generates
        // samples slower than real time, as an audio clock running slow.
        let mut out = vec![0.0f32; 64];
        let callbacks = 60;
        let mut even_covered = false;
        let mut buffer_starts = Vec::new();
        for _ in 0..callbacks {
            tracker.callback(&mut out);
            MockClock::advance(Duration::from_millis(11));
            let status = status_receiver.try_recv().unwrap();
            even_covered |= even_beat_covers_buffer_start(&status, length);
            buffer_starts.push(status.buffer_start);
        }
        assert!(even_covered, "the second waveform should have played");
        // Without resynchronizing, the buffers would span only the samples
        // generated.
        let generated = Duration::from_millis(8) * callbacks;
        assert!(
            buffer_starts[buffer_starts.len() - 1] - buffer_starts[0]
                > generated + 2 * MAX_CLOCK_ERROR,
            "the clock should have resynchronized forward"
        );
    }

    // TODO test for forgetting to sort pending waveforms
}
