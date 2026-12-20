//! Action / Effect / reducer for app state.
//!
//! Handlers (sdl2_input, midi, launchkey) classify raw input events into pure
//! `Action`s. `apply` then mutates `AppState` and returns `Effect`s, which the
//! runner in `effects.rs` executes against the outside world.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use crate::clock::Instant;
use crate::diagnostics::{Diagnostic, Source};
use crate::environment;
use crate::expr;
use crate::ids::{ANCHOR_SIXTEENTH, MarkId, WaveformId, WaveformSelector};
use crate::keys;
use crate::launchkey;
use crate::messages::{self, Severity};
use crate::player;
use crate::programs::{self, BoundTo, PROGRAMS_PER_BANK, Program};
use crate::recorder::{self, Closed, Finish, Phase, Response, Take, Tick};
use crate::scope;
use crate::sequencer;
use crate::tracker;
use crate::waveform;

/// The app's interaction mode, driving which inputs the classifiers
/// accept and how the renderer draws the active program.
#[derive(Debug, Clone)]
pub enum Mode {
    Select,
    Edit {
        /// Byte offset into the program text; the cursor sits before the
        /// character starting here. Always lies on a `char` boundary — every
        /// cursor op moves over whole characters (see `prev_char_boundary` /
        /// `next_char_boundary`).
        cursor_position: usize,
        /// Diagnostics for the current text — parse errors while typing,
        /// or evaluation errors after a failed evaluate. The renderer
        /// highlights their `program_range`s.
        errors: Vec<Diagnostic>,
        /// In-progress `Action::Complete` cycle, if the last action was a
        /// completion. Cleared by every text or cursor change, so a stored
        /// cycle always describes the current text.
        completion: Option<Completion>,
    },
    MoveSliders,
    /// Computer-keyboard piano: lower QWERTY row plays white keys, row above
    /// plays sharps. Only reachable when `state.keys` is installed.
    Keys,
    /// Recording a phrase from the keys into the active program. Entered from
    /// Select with the Record transport press and left, always to Select, when
    /// the take is written or dropped. The checks made at arm (the keys
    /// binding's name, the helper's scope) must hold until the write, so no
    /// gesture reachable in this mode may change any program's text.
    Record {
        take: Take,
        /// The installed keys program when the take was armed.
        keys_program: usize,
    },
}

/// The state of an identifier-completion cycle (`Action::Complete`).
///
/// The text from `start` to the cursor holds the ring entry inserted by the
/// previous completion; the next `Action::Complete` replaces it with the
/// following entry. The ring is `candidates` followed by `original`, so cycling
/// past the last candidate restores what the user typed.
#[derive(Debug, Clone)]
pub struct Completion {
    /// Byte offset where the completed identifier starts.
    start: usize,
    /// The identifier fragment the user typed, restored when the cycle wraps.
    original: String,
    /// Names starting with `original` (in-scope names or a module's bindings
    /// when the fragment is qualified) most recently bound first.
    candidates: Vec<String>,
    /// Ring index of the entry the next completion inserts;
    /// `candidates.len()` denotes `original`.
    next: usize,
}

/// Behavior of the pads when the controller is in DAW pad mode. Cycled by
/// `Action::PadModeChanged` when the user re-presses the DAW pad-mode
/// button while already in DAW mode, repurposing the pads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DawPadMode {
    /// Top row plays or stops, bottom row queues or cancels.
    ClipLauncher,
    /// Bottom row installs (or uninstalls) the program as the keys instrument.
    KeysInstaller,
    /// Both rows toggle the active program's `on_beats` steps as a 16-pad
    /// sixteenth grid.
    Sequencer,
}

impl DawPadMode {
    /// Human-readable label shown on the controller's display strip when
    /// this sub-mode is active.
    pub fn display_name(self) -> &'static str {
        match self {
            DawPadMode::ClipLauncher => "Clip Launcher",
            DawPadMode::KeysInstaller => "Keys Installer",
            DawPadMode::Sequencer => "Sequencer",
        }
    }
}

/// The Launchkey's Loop button while it is held.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LoopHold {
    /// The program `picked` is for.
    program_index: usize,
    /// The loop picked with the pads, if a pad has been pressed: a period in
    /// beats, or `None` for "plays once".
    picked: Option<Option<u32>>,
}

/// A pad of the loop editor that the pads show while Loop is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopPad {
    /// A top-row pad, which picks a loop of this many beats.
    Beats(u32),
    /// A bottom-row pad, which picks a loop of this many measures.
    Measures(u32),
}

impl LoopPad {
    /// Returns the loop this pad picks, in beats.
    pub fn beats(self, beats_per_measure: u32) -> u32 {
        match self {
            LoopPad::Beats(beats) => beats,
            LoopPad::Measures(measures) => measures * beats_per_measure,
        }
    }
}

/// How a press of a clip-launcher top pad relates to the program's playback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LaunchMode {
    /// A press starts the program when it is silent and stops it when it is
    /// sounding.
    Toggle,
    /// A press always plays the program again, once, and never stops it, so
    /// repeated presses layer.
    Trigger,
}

impl LaunchMode {
    /// Human-readable label for this mode.
    pub fn display_name(self) -> &'static str {
        match self {
            LaunchMode::Toggle => "Toggle",
            LaunchMode::Trigger => "Trigger",
        }
    }
}

/// A key that does nothing by itself and waits for the next key to pick a
/// command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixKey {
    /// Quits on a second press.
    Quit,
    /// Changes the active program's annotation.
    Annotation,
    /// Changes the active program's loop.
    Loop,
}

impl PrefixKey {
    /// Returns the prompt shown while this prefix key waits on the program
    /// named `program_name`.
    pub fn prompt(self, program_name: &str) -> String {
        match self {
            PrefixKey::Quit => "Quit?".to_string(),
            PrefixKey::Annotation => "Annotation? (k)eys (u)p (d)own (l)oop".to_string(),
            PrefixKey::Loop => format!("Loop {}? (1-9) beats (0) once", program_name),
        }
    }
}

/// The status message shown while a program's result is on its way back from
/// the processing thread.
pub const PROCESSING_MESSAGE: &str = "Processing…";

/// A job sent to the processing thread whose reply hasn't been applied yet.
#[derive(Debug)]
pub enum PendingJob {
    /// The evaluation of one program (`Effect::EvaluateProgram`).
    Program {
        /// The program's index.
        index: usize,
        /// The program's generation when the job was sent.
        generation: u64,
        /// The program's text when the job was sent: the text evaluated.
        text: Arc<str>,
        /// The effects to run once a successful result is recorded.
        on_success: Vec<Effect>,
        /// The effects to run once a failed result is recorded.
        on_failure: Vec<Effect>,
        /// The status message replaced by [`PROCESSING_MESSAGE`] when the job
        /// was sent.
        message: Option<messages::Message>,
    },
    /// The load of a whole program set (`Effect::ReloadSource`, or startup).
    Load {
        /// Whether this is the load at startup, which reports differently from
        /// a reload.
        startup: bool,
        /// The slot to select once the set is installed, if any.
        select: Option<usize>,
    },
}

/// Internal state of the application. The reducer takes `&mut AppState` and mutates it in
/// place; `main` keeps a single instance for the lifetime of the program.
pub struct AppState {
    /// The programs and the source file backing them.
    pub programs: programs::ProgramSet,
    pub active_program_index: usize,
    pub mode: Mode,
    pub keys: Option<keys::Keys>,
    /// How a clip-launcher top pad press relates to playback. Kept across
    /// changes of `daw_pad_mode`.
    pub launch_mode: LaunchMode,
    /// Active behavior for the DAW pad.
    pub daw_pad_mode: DawPadMode,
    /// The measure the sequencer pad grid is showing: page 0 = beats [1, 5),
    /// page 1 = beats [5, 9), and so on.
    pub sequencer_page: u8,
    /// Whether the metronome clicks on every beat.
    pub metronome: bool,
    /// Which scope view the screen draws.
    pub scope_view: scope::ScopeView,
    /// The prefix key waiting for the next key, if any.
    pub pending_prefix: Option<PrefixKey>,
    /// Set by `Effect::Quit`; `main` checks at top of loop and breaks.
    pub should_quit: bool,
    /// User-visible status messages. Navigation actions clear the current
    /// message.
    pub messages: messages::Messages,
    /// The jobs sent to the processing thread whose replies haven't been
    /// applied, in the order they were sent (the order replies arrive in).
    pub processing: VecDeque<PendingJob>,
    /// The marks of the waveform last sent to play under each id.
    pub waveform_marks: HashMap<WaveformId, player::PlayedMarks>,
    /// The Launchkey's Loop button, while it is held.
    // TODO consider moving this to daw_state?
    pub loop_hold: Option<LoopHold>,
}

impl AppState {
    /// Builds an `AppState` from the contents of a source file. `input_path`
    /// is the file the splice path writes back to (use an empty `PathBuf`
    /// to suppress the write, e.g. in tests).
    pub fn from_source(
        source: String,
        input_path: std::path::PathBuf,
    ) -> Result<AppState, Vec<expr::Error<Source>>> {
        let (programs, warning) = programs::ProgramSet::from_source(source, input_path)?;
        let mut messages = messages::Messages::default();
        if !warning.is_empty() {
            messages.post(Severity::Warning, warning);
        }
        Ok(AppState {
            programs,
            active_program_index: 0,
            mode: Mode::Select,
            keys: None,
            launch_mode: LaunchMode::Toggle,
            daw_pad_mode: DawPadMode::ClipLauncher,
            sequencer_page: 0,
            metronome: false,
            scope_view: scope::ScopeView::Snapshot,
            pending_prefix: None,
            should_quit: false,
            messages,
            processing: VecDeque::new(),
            waveform_marks: HashMap::new(),
            loop_hold: None,
        })
    }

    pub fn bank_start(&self) -> usize {
        self.active_program_index - (self.active_program_index % PROGRAMS_PER_BANK)
    }

    pub fn active_program(&self) -> &Program {
        &self.programs.programs()[self.active_program_index]
    }

    /// Moves the Edit-mode cursor back inside the active program's text when
    /// the text no longer reaches it: to the end of the text, or to the start
    /// of the character it falls within. Does nothing outside Edit mode.
    pub fn fit_edit_cursor(&mut self) {
        let text = self.programs.programs()[self.active_program_index].text();
        if let Mode::Edit {
            cursor_position, ..
        } = &mut self.mode
        {
            *cursor_position = text.floor_char_boundary(*cursor_position);
        }
    }

    /// Returns the loop shown for the active program while the Launchkey's Loop
    /// button is held: the value picked for it with the pads, or else its
    /// `loop_after_beats`. Returns `None` while Loop isn't held.
    pub fn held_loop(&self) -> Option<Option<u32>> {
        let hold = self.loop_hold?;
        Some(match hold.picked {
            Some(picked) if hold.program_index == self.active_program_index => picked,
            _ => self.active_program().loop_after_beats(),
        })
    }

    /// Returns when the take being recorded next needs a tick, if it does.
    pub fn next_take_tick(&self) -> Option<Instant> {
        match &self.mode {
            Mode::Record { take, .. } => take.next_tick(),
            _ => None,
        }
    }

    /// Returns whether a take is waiting on a tick that is due at `now`.
    pub fn take_tick_due(&self, now: Instant) -> bool {
        self.next_take_tick().is_some_and(|due| due <= now)
    }

    /// Returns whether an evaluation of the program at `index` is waiting on
    /// the processing thread.
    pub fn is_processing(&self, index: usize) -> bool {
        self.processing
            .iter()
            .any(|job| matches!(job, PendingJob::Program { index: i, .. } if *i == index))
    }

    /// Returns whether a load of a whole program set is waiting on the
    /// processing thread.
    pub fn is_loading(&self) -> bool {
        self.processing
            .iter()
            .any(|job| matches!(job, PendingJob::Load { .. }))
    }
}

/// Read-only snapshot of the world used by the reducer.
pub struct Context<'a> {
    pub status: &'a tracker::Status<WaveformId>,
    pub now: Instant,
    /// The environment programs are checked and evaluated in (prelude,
    /// module cache) — used by `Action::Complete` to find the names in
    /// scope.
    pub environment: &'a environment::Environment,
    /// True when the backing file has changed on disk since the program set
    /// last read or wrote it. Editing gestures refuse while stale so in-app
    /// changes can't pile up against external ones.
    pub source_stale: bool,
    /// The tempo in beats per minute.
    pub tempo: u32,
    /// The number of beats in a measure.
    pub beats_per_measure: u32,
}

/// A transport buttons on the controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Record,
    Play,
    Stop,
}

/// When a launch starts, which also decides whether it repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Launch {
    /// At the beginning of the next measure, repeating as the program's
    /// `loop_after_beats` says.
    Pending,
    /// Immediately, playing once.
    Now,
}

/// Things that can happen, emitted by handlers as pure data.
#[derive(Debug)]
pub enum Action {
    // --- playback ---
    /// Play the program at `program_index` as `launch` says, whether or not
    /// it is already sounding. Does nothing if the program is the installed
    /// keys instrument or isn't a waveform.
    PlayProgram {
        program_index: usize,
        launch: Launch,
    },
    /// Immediately stop playback of the program waveform if it's playing.
    /// Otherwise, do nothing.
    StopProgram(usize),
    /// Remove any pending playback for the given program. Does nothing if no
    /// playback is pending.
    RemovePendingProgram(usize),
    /// Stop the program if it's playing; otherwise play it immediately. Does
    /// nothing if the program isn't a waveform.
    ToggleProgramPlayback(usize),
    /// Remove the program's pending playback if there is one; otherwise queue
    /// it to play at the beginning of next measure (repeating as the program's
    /// `loop_after_beats` says). Does nothing if the program isn't a waveform.
    ToggleProgramPendingPlayback(usize),
    /// Press a transport button.
    ///
    /// In Record mode the press goes to the take: Record and Play finish it
    /// at the press's measure boundary (or disarm it before it starts), and
    /// Stop discards it. Otherwise, Record arms a take on the active program
    /// if every precondition for recording holds, Play queues the active
    /// program to play at the beginning of the next measure (repeating as its
    /// `loop_after_beats` says) unless its playback is already pending, and Stop
    /// removes the active program's pending playback.
    Transport(Transport),
    /// Advance the take in Record mode to now: start recording at its start
    /// boundary, or write it at its close. Does nothing in other modes.
    TakeTick,
    /// Toggle the given sixteenth of the active program's `on_beats` step
    /// list, in the source text and — when the program is live — on the
    /// tracker.
    ToggleSequencerStep {
        sixteenth: u8,
    },
    /// Shift the sequencer pad grid's page by the given number of (4 beat)
    /// measures, clamped to the valid page range.
    ChangeSequencerPage(i8),
    /// Stop every playing program and rebuild the program set from the backing
    /// file's current contents.
    ReloadSource,

    // --- MIDI keys ---
    /// Install the program at the given index as the keys instrument. If the
    /// program at the given index is already installed, uninstall it.
    ToggleInstalledKeys(usize),
    /// Press a key on the keys instrument. `stamp` is when the press was
    /// received.
    NoteOn {
        key: u8,
        velocity: u8,
        stamp: Instant,
    },
    /// Release a key on the keys instrument. `stamp` is when the release was
    /// received.
    NoteOff {
        key: u8,
        stamp: Instant,
    },

    // --- mode transitions ---
    /// Enter Edit mode on the active program, first removing any pending
    /// playback for it.
    EnterEditMode,
    /// Parse and evaluate the current program, updating its state and the
    /// source file. On success, return to Select mode; otherwise set the mode
    /// to `mode_on_failure`. With `play`, then play the program as that
    /// launch says.
    EvaluateAndLeaveEditMode {
        mode_on_failure: Mode,
        play: Option<Launch>,
    },
    EnterSelectMode,
    EnterMoveSlidersMode,
    /// Enter computer-keyboard piano mode. Does nothing if a keys instrument is
    /// not installed.
    EnterKeysMode,

    // --- navigation ---
    /// Jump to a specific program index, saving every program's changed
    /// state, such as slider values, to the source file unless the file changed
    /// on disk.
    SelectProgram(usize),
    /// Move the active index by `delta` (wraps), saving as `SelectProgram`
    /// does.
    AdvanceProgram(i32),

    // --- text editing (Edit mode) ---
    InsertText(String),
    DeleteCharBeforeCursor,
    DeleteCharAfterCursor,
    DeleteWordBeforeCursor,
    DeleteWordAfterCursor,
    /// Delete from the cursor to the end of the line, or the newline itself
    /// when the cursor is already at the end of a line (emacs `kill-line`).
    DeleteToEndOfLine,
    MoveCursorBy(i32),
    MoveCursorToStart,
    MoveCursorToEnd,
    MoveCursorToPreviousWord,
    MoveCursorToNextWord,
    /// Program completion at the cursor.
    ///
    /// With an identifier fragment before the cursor, cycles it through the
    /// in-scope names that share the prefix, most recently bound first,
    /// wrapping back to the fragment itself. A fragment qualified by a module
    /// projection (`pm.pia`) completes among that module's bindings instead,
    /// and a bare `pm.` cycles through all of them. Right after a `(`, inserts
    /// a parameter hint for the function being called instead, leaving the
    /// cursor on the first parameter.
    Complete,
    /// Report the type of the identifier under the cursor.
    ///
    /// A diagnostic aid: shows what the checker makes of a name where it
    /// stands, so a parameter's sort or an overloaded function's table can be
    /// read without provoking an error. The cursor may sit anywhere in the
    /// identifier, including just past its last character.
    ShowType,
    /// Restore the active program's text and cursor from before the most recent
    /// edit unit, remembering the current state for `Redo`.
    Undo,
    /// Restore the active program's text and cursor from the most recently
    /// undone edit unit.
    Redo,

    // --- sliders / level ---
    /// Set a slider on a program by normalized value [0.0, 1.0].
    SetSliderNormalized {
        program: usize,
        slider_index: usize,
        normalized: f32,
    },
    /// Set the level (in dB) of a program.
    SetLevelDb {
        program: usize,
        level_db: f32,
    },

    // --- mouse-driven sliders ---
    /// Adjust the X- or Y-axis slider on the active program by a relative
    /// amount (normalized delta in [-1, 1] roughly).
    AdjustMouseSlider {
        axis: usize, // 0 = X, 1 = Y
        delta: f32,
    },

    // --- other MIDI controller state ---
    /// Encoder mode changed on the controller.
    SetEncoderMode(launchkey::EncoderMode),
    /// Pad mode changed on the controller.
    ///
    /// Entering DAW mode announces the current DAW-pad sub-mode on the
    /// controller display and in the status message; re-selecting DAW while
    /// already in it cycles the sub-mode.
    PadModeChanged {
        previous: launchkey::PadMode,
        current: launchkey::PadMode,
    },
    /// Switch the clip launcher's top pads between `LaunchMode::Toggle` and
    /// `LaunchMode::Trigger`.
    ToggleLaunchMode,
    /// Turn the metronome click on or off.
    ToggleMetronome,
    /// Switch the screen between `scope::ScopeView::Snapshot` and
    /// `scope::ScopeView::Scan`.
    ToggleScopeView,

    // --- annotations ---
    /// Add the `keys` annotation to the program, or remove it, saving the
    /// change and evaluating the program again. A program that loses `keys`
    /// while installed as the keys instrument is uninstalled.
    ToggleKeysAnnotation(usize),
    /// Set the program's `loop_after_beats` annotation to `beats`, or remove it
    /// when `beats` is `None`, saving the change. Whatever is already playing
    /// keeps its period.
    SetLoopAfterBeats {
        program_index: usize,
        beats: Option<u32>,
    },
    /// Change the program's `skip_slots` by `delta`, which moves it and every
    /// later program by `delta` slots, then reload the file. The selection
    /// follows the program. Refused when it would move the program onto the
    /// slot before it or past the last slot.
    ChangeSkipSlots {
        program_index: usize,
        delta: i32,
    },

    // --- the Launchkey's Loop button ---
    /// Start holding Loop: until `ReleaseLoop`, the pads pick the active
    /// program's loop.
    HoldLoop,
    /// Pick the pad's loop for the active program, or "plays once" when the
    /// pad's loop is the one shown. Does nothing unless Loop is held and the
    /// active program's loop can be changed.
    PickLoop(LoopPad),
    /// Stop holding Loop, saving the picked loop to the active program if one
    /// was picked for it.
    ReleaseLoop,

    // --- prefix keys ---
    /// Wait for the next key to complete the prefix key, showing its prompt.
    StartPrefix(PrefixKey),
    /// Stop waiting on the pending prefix key, clearing its prompt.
    EndPrefix,

    // --- program-related I/O and other effects ---
    ShowMessage(String),
    /// Print the evaluated waveform of the program at the given index.
    ///
    /// For keys instruments, use an arbitrary note and velocity to generate an
    /// example waveform.
    PrintEvaluatedProgram(usize),
    Quit,
}

/// Side effects to perform after the reducer runs. The runner translates
/// these into MPSC sends, MIDI controller updates, etc.
#[derive(Clone, Debug)]
pub enum Effect {
    // --- tracker commands ---
    /// Send a Play command for the program at `program_index`, starting where
    /// `start` says, and post the play text unless the start is an instant.
    PlayProgram {
        program_index: usize,
        start: player::Start,
        loop_after_beats: Option<u32>,
    },
    /// Send a "stop" ramp for the program waveform.
    StopProgram(usize),
    /// Cancel the program's queued playback from the next cycle boundary
    /// on; anything already scheduled within the current cycle plays out.
    RemovePendingProgram(usize),
    /// Schedule one step of a live sequenceable program at the next
    /// occurrence of its sixteenth.
    PlaySequencerStep { program_index: usize, sixteenth: u8 },
    /// Remove one sequencer step's pending playback from the tracker.
    RemovePendingSequencerStep { program_index: usize, sixteenth: u8 },
    /// Re-record the marks of the program's steps from its current sequence,
    /// without playing them.
    RecordSequencerStepMarks(usize),
    /// Turn the metronome click on the Beats waveforms on or off.
    SetMetronome(bool),
    /// Send a Modify command to the tracker for the selected waveforms.
    ModifyWaveform {
        selector: WaveformSelector,
        mark_id: MarkId,
        waveform: waveform::Waveform<MarkId>,
    },

    /// Send the given program to the processing thread to be parsed and
    /// evaluated. Once the result is recorded, run `on_success`, or
    /// `on_failure` when the evaluation failed. A failure's diagnostics go to
    /// Edit mode when that is the mode `on_failure` leaves.
    EvaluateProgram {
        program_index: usize,
        on_success: Vec<Effect>,
        on_failure: Vec<Effect>,
    },

    /// Update the source file with the current text of the given program, then
    /// re-parse and refresh all bindings and program state.
    UpdateSource(usize),

    /// Interpret the program at the given index as a keys instrument function
    /// and install it as `state.keys`. If that program is already installed,
    /// uninstall it.
    InstallKeys(usize),

    /// Play the note-on waveform produced by the installed keys function.
    PlayNoteOn { key: u8, velocity: u8 },
    /// Modify the Level mark on the active key waveform with the note-off
    /// waveform that was stored at NoteOn time. Falls back to a stop-ramp if
    /// no waveform was stored.
    PlayNoteOff { key: u8 },

    /// Push a slider value change into the slider pipeline. The downstream
    /// worker thread coalesces these per quantum and sends `Command::Modify` to
    /// the tracker with a ramp from the previous value, so every sounding voice
    /// that embeds `mark` picks up the new value.
    UpdateSlider { mark: MarkId, value: f32 },

    // --- launchkey hardware ---
    /// Update the controller's encoder display text.
    SetEncoderDisplay {
        index: u8,
        name: String,
        value: String,
    },
    /// Push the current bank/program's encoder values back to the controller.
    /// Only emitted when the source-of-truth (program index, encoder mode)
    /// actually changes.
    SyncEncoders,
    /// Update the cached encoder mode on the Launchkey controller and
    /// re-sync the encoders. Runner skips the sync if the cached value
    /// already matches.
    SetLaunchkeyEncoderMode(launchkey::EncoderMode),
    /// Update the pad mode on the Launchkey controller.
    SetLaunchkeyPadMode(launchkey::PadMode),
    /// Show `name` above `text` on the controller's device screen.
    SetDawModeDisplay { name: String, text: String },

    // --- I/O ---
    /// Write the backing file with the program's binding given `skip_slots`,
    /// and send the new source to the processing thread as `ReloadSource` does,
    /// selecting slot `select` once the set is installed. A failed write
    /// changes nothing.
    MoveProgram {
        program_index: usize,
        skip_slots: u32,
        select: usize,
    },
    /// Re-read the backing file and send it to the processing thread to be
    /// rebuilt into a program set. Once the set is built, stop every voice on
    /// the tracker and install it. A file that can't be read or parsed leaves
    /// playback and state untouched.
    ReloadSource,
    /// Switch to the given mode. Only for a switch that waits on another
    /// effect's outcome (see `EvaluateProgram`); otherwise the reducer sets
    /// `state.mode` itself.
    SetMode(Mode),
    /// Post a user-visible status message.
    ShowMessage(Severity, String),
    /// Clear the current status message.
    ClearMessage,
    /// Show [`PROCESSING_MESSAGE`] until the next status message, without
    /// echoing it.
    ShowProcessing,
    /// Print the evaluated waveform of the program at the given index to
    /// stdout.
    ///
    /// For keys instruments, use an arbitrary note and velocity to generate an
    /// example waveform.
    PrintEvaluatedProgram(usize),
    /// Sets `state.should_quit = true`.
    Quit,
}

/// Applies an action to state, returning effects for the runner to execute.
///
/// Performs only the state mutation that needs no I/O, reading nothing beyond
/// `state` and `ctx`. Effects whose outcome depends on I/O (evaluating a
/// program, splicing source, playing notes) mutate state in the runner instead.
pub fn apply(state: &mut AppState, ctx: &Context, action: Action) -> Vec<Effect> {
    // The take owns the transport while it lives.
    if let (Action::Transport(transport), Mode::Record { .. }) = (&action, &state.mode) {
        return apply_take_transport(state, ctx, *transport);
    }
    if refused_by_ownership(state, ctx.status, ctx.now, &action) {
        return vec![];
    }
    if let Some(effects) = refused_by_processing(state, &action) {
        return effects;
    }
    match action {
        Action::PlayProgram {
            program_index,
            launch,
        } => launch_effects(state, program_index, launch),
        Action::StopProgram(i) => stop_program_effects(state, ctx, i),
        Action::RemovePendingProgram(i) => remove_pending_effects(state, ctx, i),
        Action::ToggleProgramPlayback(i) => {
            if ctx
                .status
                .has_active(ctx.now, &WaveformSelector::ProgramPlayback(i))
            {
                stop_program_effects(state, ctx, i)
            } else {
                launch_effects(state, i, Launch::Now)
            }
        }
        Action::ToggleProgramPendingPlayback(i) => {
            if ctx
                .status
                .has_pending(ctx.now, &WaveformSelector::ProgramPlayback(i))
            {
                remove_pending_effects(state, ctx, i)
            } else {
                launch_effects(state, i, Launch::Pending)
            }
        }

        Action::Transport(Transport::Play) => transport_play_effects(state, ctx),
        Action::Transport(Transport::Stop) => {
            remove_pending_effects(state, ctx, state.active_program_index)
        }
        Action::Transport(Transport::Record) => apply_arm(state, ctx),
        Action::TakeTick => apply_take_tick(state, ctx),

        Action::ToggleSequencerStep { sixteenth } => {
            apply_toggle_sequencer_step(state, ctx, sixteenth)
        }
        Action::ReloadSource => {
            // Reloading under an active edit session would discard it silently;
            // only Select mode may reload.
            if matches!(state.mode, Mode::Select) {
                vec![Effect::ReloadSource]
            } else {
                vec![]
            }
        }

        Action::ChangeSequencerPage(delta) => {
            state.sequencer_page = (state.sequencer_page as i16 + delta as i16)
                .clamp(0, sequencer::MAX_PAGE as i16) as u8;
            let first_beat = state.sequencer_page as u32 * 4 + 1;
            vec![Effect::ShowMessage(
                Severity::Info,
                format!("Sequencer beats {}–{}", first_beat, first_beat + 3),
            )]
        }

        Action::ToggleInstalledKeys(i) => apply_install_keys(state, i),
        Action::NoteOn {
            key,
            velocity,
            stamp,
        } => {
            if let Mode::Record { take, .. } = &mut state.mode {
                take.note_on(key, velocity, stamp);
            }
            if state.keys.is_some() {
                vec![Effect::PlayNoteOn { key, velocity }]
            } else {
                vec![]
            }
        }
        Action::NoteOff { key, stamp } => {
            if let Mode::Record { take, .. } = &mut state.mode {
                take.note_off(key, stamp);
            }
            vec![Effect::PlayNoteOff { key }]
        }

        Action::EnterEditMode => {
            // Editing on top of external changes would set up a conflict the
            // splice guard then has to refuse; reload first instead.
            if ctx.source_stale {
                return vec![Effect::ShowMessage(
                    Severity::Error,
                    "File changed on disk (reload before editing)".to_string(),
                )];
            }
            // Editing a program whose playback is still queued would be
            // confusing (the stale waveform would start mid-edit), so cancel
            // any pending playback on the way in.
            let effects = remove_pending_effects(state, ctx, state.active_program_index);
            // Re-entering edit starts fresh typing: the first keystroke must
            // open a new undo unit, not coalesce with pre-exit typing.
            if let Some(program) = state.programs.program_mut(state.active_program_index) {
                program.close_insert_run();
            }
            let program = state.active_program();
            let cursor = program.text().len();
            let errors = parse_program_errors(program.text());
            let sliders = state
                .programs
                .slider_display(state.active_program_index)
                .iter()
                .map(|s| format!("{}", s))
                .collect::<Vec<_>>()
                .join(", ");
            if !errors.is_empty() {
                state.messages.post_diagnostics(&errors);
            } else if !sliders.is_empty() {
                state.messages.post(Severity::Info, sliders);
            } else {
                state.messages.clear();
            }
            state.mode = Mode::Edit {
                cursor_position: cursor,
                errors,
                completion: None,
            };
            effects
        }
        Action::EvaluateAndLeaveEditMode {
            mode_on_failure,
            play,
        } => {
            let i = state.active_program_index;
            // The play reads the result, so it waits for it; the save does not,
            // so it runs now.
            let mut on_success = vec![Effect::SetMode(Mode::Select)];
            if let Some(launch) = play {
                on_success.push(launch_effect(state, i, launch));
            }
            vec![
                Effect::EvaluateProgram {
                    program_index: i,
                    on_success,
                    on_failure: vec![Effect::SetMode(mode_on_failure)],
                },
                Effect::UpdateSource(i),
            ]
        }
        Action::EnterSelectMode => {
            state.mode = Mode::Select;
            state.messages.clear();
            vec![]
        }
        Action::EnterMoveSlidersMode => {
            state.mode = Mode::MoveSliders;
            vec![]
        }
        Action::EnterKeysMode => {
            if state.keys.is_none() {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    "No keys instrument installed".to_string(),
                )];
            }
            state.mode = Mode::Keys;
            vec![Effect::ShowMessage(
                Severity::Info,
                "Piano keys enabled".to_string(),
            )]
        }

        Action::SelectProgram(i) => apply_select_program(state, ctx, i),
        Action::AdvanceProgram(delta) => {
            let len = state.programs.programs().len() as i32;
            if len == 0 {
                vec![]
            } else {
                let cur = state.active_program_index as i32;
                let new = ((cur + delta) % len + len) % len;
                apply_select_program(state, ctx, new as usize)
            }
        }

        Action::InsertText(text) => {
            edit_text_op(state, HistoryOp::Insert(&text), |current, cursor| {
                let mut new_text = current.to_string();
                new_text.insert_str(cursor, &text);
                Some((new_text, cursor + text.len()))
            })
        }
        Action::DeleteCharBeforeCursor => {
            edit_text_op(state, HistoryOp::Unit, |current, cursor| {
                if cursor == 0 {
                    return None;
                }
                let start = prev_char_boundary(current, cursor);
                let mut new_text = current.to_string();
                new_text.replace_range(start..cursor, "");
                Some((new_text, start))
            })
        }
        Action::DeleteCharAfterCursor => edit_text_op(state, HistoryOp::Unit, |current, cursor| {
            if cursor == current.len() {
                return None;
            }
            let end = next_char_boundary(current, cursor);
            let mut new_text = current.to_string();
            new_text.replace_range(cursor..end, "");
            Some((new_text, cursor))
        }),
        Action::DeleteWordBeforeCursor => {
            edit_text_op(state, HistoryOp::Unit, |current, cursor| {
                if cursor == 0 {
                    return None;
                }
                let new_cursor = prev_word_start(&current[..cursor]);
                let mut new_text = current.to_string();
                new_text.replace_range(new_cursor..cursor, "");
                Some((new_text, new_cursor))
            })
        }
        Action::DeleteWordAfterCursor => edit_text_op(state, HistoryOp::Unit, |current, cursor| {
            if cursor == current.len() {
                return None;
            }
            let end = cursor + next_word_end(&current[cursor..]);
            let mut new_text = current.to_string();
            new_text.replace_range(cursor..end, "");
            Some((new_text, cursor))
        }),
        Action::DeleteToEndOfLine => edit_text_op(state, HistoryOp::Unit, |current, cursor| {
            if cursor == current.len() {
                return None;
            }
            let end = match current[cursor..].find('\n') {
                // At the end of a line: delete the newline itself, joining
                // the next line onto this one.
                Some(0) => cursor + 1,
                Some(i) => cursor + i,
                None => current.len(),
            };
            let mut new_text = current.to_string();
            new_text.replace_range(cursor..end, "");
            Some((new_text, cursor))
        }),
        Action::MoveCursorBy(delta) => edit_cursor_op(state, |current, cursor| {
            let mut cursor = cursor;
            for _ in 0..delta.unsigned_abs() {
                cursor = if delta < 0 {
                    prev_char_boundary(current, cursor)
                } else {
                    next_char_boundary(current, cursor)
                };
            }
            cursor
        }),
        Action::MoveCursorToStart => edit_cursor_op(state, |_, _| 0),
        Action::MoveCursorToEnd => edit_cursor_op(state, |current, _| current.len()),
        Action::MoveCursorToPreviousWord => edit_cursor_op(state, |current, cursor| {
            if cursor == 0 {
                0
            } else {
                prev_word_start(&current[..cursor])
            }
        }),
        Action::MoveCursorToNextWord => edit_cursor_op(state, |current, cursor| {
            cursor + next_word_end(&current[cursor..])
        }),
        Action::Complete => apply_complete(state, ctx),
        Action::ShowType => apply_show_type(state, ctx),
        Action::Undo => {
            apply_history_restore(state, ctx, Program::undo, "Undid", "Nothing to undo")
        }
        Action::Redo => {
            apply_history_restore(state, ctx, Program::redo, "Redid", "Nothing to redo")
        }

        Action::SetSliderNormalized {
            program,
            slider_index,
            normalized,
        } => apply_slider(state, program, slider_index, normalized),

        Action::SetLevelDb { program, level_db } => apply_level_db(state, program, level_db),

        Action::AdjustMouseSlider { axis, delta } => apply_mouse_slider(state, axis, delta),

        Action::SetEncoderMode(new_mode) => {
            // encoder_mode now lives on Launchkey; the runner updates that
            // cache and re-syncs only if it actually changed.
            vec![Effect::SetLaunchkeyEncoderMode(new_mode)]
        }
        Action::PadModeChanged { previous, current } => {
            let mut effects = vec![Effect::SetLaunchkeyPadMode(current)];
            if current != launchkey::PadMode::DAW {
                // The loop editor lives on the DAW pads, so leaving them drops
                // it without saving.
                state.loop_hold = None;
            }
            if current == launchkey::PadMode::DAW {
                if previous == launchkey::PadMode::DAW {
                    state.daw_pad_mode = match state.daw_pad_mode {
                        DawPadMode::ClipLauncher => DawPadMode::KeysInstaller,
                        DawPadMode::KeysInstaller => DawPadMode::Sequencer,
                        DawPadMode::Sequencer => DawPadMode::ClipLauncher,
                    };
                }
                let label = state.daw_pad_mode.display_name().to_string();
                effects.push(Effect::SetDawModeDisplay {
                    name: label.clone(),
                    text: String::new(),
                });
                let message = if state.daw_pad_mode == DawPadMode::Sequencer
                    && sequencer::analyze(state.active_program().text()).is_none()
                {
                    format!(
                        "{}: {} is not [steps] | on_beats(w)",
                        label,
                        state.programs.display_name(state.active_program_index)
                    )
                } else {
                    label
                };
                effects.push(Effect::ShowMessage(Severity::Info, message));
            }
            effects
        }

        Action::ToggleLaunchMode => {
            state.launch_mode = match state.launch_mode {
                LaunchMode::Toggle => LaunchMode::Trigger,
                LaunchMode::Trigger => LaunchMode::Toggle,
            };
            vec![Effect::ShowMessage(
                Severity::Info,
                format!("Launch mode: {}", state.launch_mode.display_name()),
            )]
        }

        Action::ToggleScopeView => {
            state.scope_view = state.scope_view.toggled();
            vec![Effect::ShowMessage(
                Severity::Info,
                format!("Scope view: {}", state.scope_view.display_name()),
            )]
        }

        Action::ToggleMetronome => {
            state.metronome = !state.metronome;
            vec![
                Effect::SetMetronome(state.metronome),
                Effect::ShowMessage(
                    Severity::Info,
                    format!("Metronome {}", if state.metronome { "on" } else { "off" }),
                ),
            ]
        }

        Action::ToggleKeysAnnotation(i) => apply_toggle_keys_annotation(state, ctx, i),
        Action::SetLoopAfterBeats {
            program_index,
            beats,
        } => apply_set_loop_after_beats(state, ctx, program_index, beats),
        Action::ChangeSkipSlots {
            program_index,
            delta,
        } => apply_change_skip_slots(state, ctx, program_index, delta),

        Action::HoldLoop => {
            state.loop_hold = Some(LoopHold {
                program_index: state.active_program_index,
                picked: None,
            });
            held_loop_effects(state, ctx.source_stale)
        }
        Action::PickLoop(pad) => apply_pick_loop(state, ctx, pad),
        Action::ReleaseLoop => apply_release_loop(state, ctx),

        Action::StartPrefix(prefix) => {
            let i = state.active_program_index;
            if prefix == PrefixKey::Loop
                && let Some(refusal) = loop_refusal(state, ctx.source_stale, i)
            {
                return vec![Effect::ShowMessage(Severity::Warning, refusal)];
            }
            state.pending_prefix = Some(prefix);
            state
                .messages
                .hold(prefix.prompt(&state.programs.display_name(i)));
            vec![]
        }
        Action::EndPrefix => {
            state.pending_prefix = None;
            state.messages.clear();
            vec![]
        }

        Action::ShowMessage(message) => vec![Effect::ShowMessage(Severity::Info, message)],
        Action::PrintEvaluatedProgram(program_index) => {
            vec![Effect::PrintEvaluatedProgram(program_index)]
        }
        Action::Quit => vec![
            Effect::UpdateSource(state.active_program_index),
            Effect::Quit,
        ],
    }
}

/// Returns whether the editor mode owns the active program.
///
/// While it does, changes that would affect or depend on the active
/// program's text are refused.
fn owns_active_program(state: &AppState) -> bool {
    matches!(state.mode, Mode::Edit { .. } | Mode::Record { .. })
}

/// Returns whether `action` is refused, silently, because the editor mode owns
/// the active program.
///
/// Stopping the owned program's playback, removing its pending playback, or
/// uninstalling it as the keys instrument are allowed: they act on an
/// already-evaluated waveform or instrument.
pub fn refused_by_ownership(
    state: &AppState,
    status: &tracker::Status<WaveformId>,
    now: Instant,
    action: &Action,
) -> bool {
    if !owns_active_program(state) {
        return false;
    }
    let owned = state.active_program_index;
    let playback = WaveformSelector::ProgramPlayback(owned);
    match *action {
        Action::SelectProgram(_)
        | Action::AdvanceProgram(_)
        | Action::EnterEditMode
        | Action::ToggleSequencerStep { .. }
        | Action::ToggleKeysAnnotation(_)
        | Action::SetLoopAfterBeats { .. }
        | Action::ChangeSkipSlots { .. } => true,
        // Refused only when it would install; uninstalling drops an
        // already-evaluated instrument.
        Action::ToggleInstalledKeys(i) => {
            i == owned && !state.keys.as_ref().is_some_and(|k| k.id == owned)
        }
        Action::PlayProgram { program_index, .. } => program_index == owned,
        Action::Transport(Transport::Play) => true,
        // The toggles are refused only when they would start or queue.
        Action::ToggleProgramPlayback(i) => i == owned && !status.has_active(now, &playback),
        Action::ToggleProgramPendingPlayback(i) => {
            i == owned && !status.has_pending(now, &playback)
        }
        // Actions that check the editor mode themselves, such as reload and
        // undo, refuse there.
        _ => false,
    }
}

/// Returns the effects of refusing `action` because a job is waiting on the
/// processing thread, or `None` when it isn't refused.
///
/// While a program set is loading, the actions that would change the source
/// (entering Edit mode, toggling a sequencer step, arming a take, undo and
/// redo, changing an annotation, and another reload) are refused with a message, since the loaded set
/// replaces the source they would change.
///
/// While an evaluation of the active program is waiting, entering Edit mode is
/// refused with a message. In Edit mode, the keyboard actions that would change
/// the text, move the cursor, or evaluate again are dropped silently, so the
/// text the result answers is the text on screen. Showing a type only reads, so
/// it stays allowed.
fn refused_by_processing(state: &AppState, action: &Action) -> Option<Vec<Effect>> {
    if state.is_loading()
        && matches!(
            action,
            Action::EnterEditMode
                | Action::ToggleSequencerStep { .. }
                | Action::Transport(Transport::Record)
                | Action::Undo
                | Action::Redo
                | Action::ToggleKeysAnnotation(_)
                | Action::SetLoopAfterBeats { .. }
                | Action::ChangeSkipSlots { .. }
                | Action::ReloadSource
        )
    {
        return Some(vec![Effect::ShowProcessing]);
    }
    if !state.is_processing(state.active_program_index) {
        return None;
    }
    match action {
        Action::EnterEditMode => Some(vec![Effect::ShowProcessing]),
        Action::InsertText(_)
        | Action::DeleteCharBeforeCursor
        | Action::DeleteCharAfterCursor
        | Action::DeleteWordBeforeCursor
        | Action::DeleteWordAfterCursor
        | Action::DeleteToEndOfLine
        | Action::MoveCursorBy(_)
        | Action::MoveCursorToStart
        | Action::MoveCursorToEnd
        | Action::MoveCursorToPreviousWord
        | Action::MoveCursorToNextWord
        | Action::Complete
        | Action::Undo
        | Action::Redo
        | Action::EvaluateAndLeaveEditMode { .. }
            if matches!(state.mode, Mode::Edit { .. }) =>
        {
            Some(vec![])
        }
        _ => None,
    }
}

/// Returns the effects of the Play transport press outside Record mode: queue
/// the active program at the next measure, unless its playback is already
/// pending.
fn transport_play_effects(state: &AppState, ctx: &Context) -> Vec<Effect> {
    let i = state.active_program_index;
    if ctx
        .status
        .has_pending(ctx.now, &WaveformSelector::ProgramPlayback(i))
    {
        vec![]
    } else {
        launch_effects(state, i, Launch::Pending)
    }
}

/// Returns the measure boundary a transport press at `ctx.now` refers to (see
/// [`recorder::boundary_for_press`]), or `None` when no boundary after now is
/// known.
fn press_boundary(ctx: &Context) -> Option<Instant> {
    // Unlike notes, transport presses carry no stamp from the MIDI callback,
    // so a press is timed when the reducer runs, up to one main-loop pass late.
    let next = player::next_measure_start(ctx.status, ctx.now)?;
    let previous = player::previous_measure_start(ctx.status, ctx.now);
    Some(recorder::boundary_for_press(
        ctx.now, previous, next, ctx.tempo,
    ))
}

/// Arms a take on the active program from Select mode, or tells why it can't.
///
/// Refuses silently outside Select mode. The take starts at the press's
/// measure boundary; the active program's pending playback is removed.
fn apply_arm(state: &mut AppState, ctx: &Context) -> Vec<Effect> {
    if !matches!(state.mode, Mode::Select) {
        return vec![];
    }
    let refuse = |message: String| vec![Effect::ShowMessage(Severity::Warning, message)];
    let i = state.active_program_index;
    let Some(keys_program) = state.keys.as_ref().map(|k| k.id) else {
        return refuse("No keys instrument installed".to_string());
    };
    if i == keys_program {
        return refuse("Can't record into the keys program".to_string());
    }
    let Some(keys_name) = state.programs.binding_name(keys_program) else {
        return refuse("Keys program has no name".to_string());
    };
    let keys_name = keys_name.to_string();
    let display_name = state.programs.display_name(i);
    if state.programs.resolve_name(ctx.environment, i, &keys_name) != BoundTo::Program(keys_program)
    {
        return refuse(format!("{} isn't in scope at {}", keys_name, display_name));
    }
    if state
        .programs
        .resolve_name(ctx.environment, i, recorder::PHRASE_HELPER)
        == BoundTo::Unbound
    {
        return refuse(format!(
            "{} not in scope (open std)",
            recorder::PHRASE_HELPER
        ));
    }
    if ctx.source_stale {
        return vec![Effect::ShowMessage(
            Severity::Error,
            "File changed on disk (reload before recording)".to_string(),
        )];
    }
    let Some(start) = press_boundary(ctx) else {
        return vec![];
    };
    let take = Take::arm(keys_name.clone(), ctx.tempo, ctx.now, start);
    let message = match take.phase() {
        Phase::Armed => format!("Armed: recording {} into {}", keys_name, display_name),
        _ => format!("Recording {} into {}", keys_name, display_name),
    };
    // A queued playback would keep playing the old text through the take and
    // after the write.
    let mut effects = remove_pending_effects(state, ctx, i);
    effects.push(Effect::ShowMessage(Severity::Info, message));
    state.mode = Mode::Record { take, keys_program };
    effects
}

/// Hands a transport press in Record mode to the take.
fn apply_take_transport(state: &mut AppState, ctx: &Context, transport: Transport) -> Vec<Effect> {
    let Mode::Record { take, keys_program } = &mut state.mode else {
        return vec![];
    };
    let keys_program = *keys_program;
    let finish = if transport == Transport::Play {
        Finish::Play
    } else {
        Finish::Silent
    };
    let response = match transport {
        Transport::Stop => take.stop(),
        Transport::Record | Transport::Play => {
            let Some(boundary) = press_boundary(ctx) else {
                return vec![];
            };
            take.finish(finish, ctx.now, boundary)
        }
    };
    let display_name = state.programs.display_name(state.active_program_index);
    match response {
        Response::Disarmed { play } => {
            state.mode = Mode::Select;
            if play {
                transport_play_effects(state, ctx)
            } else {
                vec![Effect::ShowMessage(Severity::Info, "Disarmed".to_string())]
            }
        }
        // The phrase isn't queued until the write, so the text a queue or an
        // un-queue would post is posted here.
        Response::Finishing { previous } => match (finish, previous) {
            (Finish::Play, _) => vec![Effect::ShowMessage(
                Severity::Info,
                player::play_message(
                    player::Played::Waveform,
                    &display_name,
                    state
                        .programs
                        .program(state.active_program_index)
                        .and_then(|p| p.loop_after_beats()),
                ),
            )],
            (Finish::Silent, Some(Finish::Play)) => vec![Effect::ShowMessage(
                Severity::Info,
                format!("Removed pending waveform for program {}", display_name),
            )],
            (Finish::Silent, _) => vec![],
        },
        Response::Closed(closed) => write_take(state, ctx, keys_program, closed),
        Response::Discarded { notes } => {
            state.mode = Mode::Select;
            vec![Effect::ShowMessage(
                Severity::Info,
                format!("Discarded take ({})", note_count(notes)),
            )]
        }
    }
}

/// Advances the take in Record mode to `ctx.now`.
fn apply_take_tick(state: &mut AppState, ctx: &Context) -> Vec<Effect> {
    let Mode::Record { take, keys_program } = &mut state.mode else {
        return vec![];
    };
    let keys_program = *keys_program;
    match take.tick(ctx.now) {
        Tick::Waiting => vec![],
        Tick::Started => vec![Effect::ShowMessage(
            Severity::Info,
            format!(
                "Recording {} into {}",
                take.keys_name(),
                state.programs.display_name(state.active_program_index)
            ),
        )],
        Tick::Closed(closed) => write_take(state, ctx, keys_program, closed),
    }
}

/// Writes a closed take into the active program and returns to Select mode.
///
/// An empty take leaves the program untouched. Otherwise the phrase replaces
/// the program's text as one undo unit, and an empty slot takes the level of
/// the program at `keys_program`. With the play outcome, the phrase starts
/// repeating from the take's end boundary; an empty take queues the program
/// as the Play press does.
fn write_take(
    state: &mut AppState,
    ctx: &Context,
    keys_program: usize,
    closed: Closed,
) -> Vec<Effect> {
    // The take closes one margin before its end boundary, so a transport
    // press in that last margin lands in Select mode and acts on the written
    // program as it would outside a take.
    state.mode = Mode::Select;
    if closed.notes == 0 {
        let mut effects = vec![Effect::ShowMessage(
            Severity::Info,
            "Nothing recorded".to_string(),
        )];
        if closed.finish == Finish::Play {
            effects.extend(transport_play_effects(state, ctx));
        }
        return effects;
    }
    let i = state.active_program_index;
    let display_name = state.programs.display_name(i);
    let keys_level_db = state.programs.program(keys_program).map(|p| p.level_db());
    let Some(program) = state.programs.program_mut(i) else {
        return vec![];
    };
    if program.is_empty()
        && let Some(level_db) = keys_level_db
    {
        program.set_level_db(level_db);
    }
    let cursor = program.text().len();
    program.record_edit(cursor);
    program.set_text(closed.text);
    let mut on_success = Vec::new();
    if closed.finish == Finish::Play {
        on_success.push(Effect::PlayProgram {
            program_index: i,
            start: player::Start::At(closed.end),
            loop_after_beats: state.programs.program(i).and_then(|p| p.loop_after_beats()),
        });
    }
    vec![
        // Posted first so that an evaluation error or a refused save, which
        // set their own message, stay on screen. A play from an instant
        // posts nothing, so this is still the last message on success.
        Effect::ShowMessage(
            Severity::Info,
            format!(
                "Recorded {} into {}",
                note_count(closed.notes),
                display_name
            ),
        ),
        Effect::EvaluateProgram {
            program_index: i,
            on_success,
            on_failure: vec![],
        },
        Effect::UpdateSource(i),
    ]
}

/// Returns `n` notes as text, e.g. "1 note" or "7 notes".
fn note_count(n: usize) -> String {
    if n == 1 {
        "1 note".to_string()
    } else {
        format!("{} notes", n)
    }
}

/// Returns the effect that plays the given program as `launch` says.
// TODO do we need this and launch_effects?
fn launch_effect(state: &AppState, program_index: usize, launch: Launch) -> Effect {
    let (start, loop_after_beats) = match launch {
        Launch::Pending => (
            player::Start::NextMeasure,
            state
                .programs
                .program(program_index)
                .and_then(|p| p.loop_after_beats()),
        ),
        Launch::Now => (player::Start::Now, None),
    };
    Effect::PlayProgram {
        program_index,
        start,
        loop_after_beats,
    }
}

/// Returns the effects that play the given program as `launch` says and
/// persist its source.
fn launch_effects(state: &AppState, program_index: usize, launch: Launch) -> Vec<Effect> {
    vec![
        launch_effect(state, program_index, launch),
        Effect::UpdateSource(program_index),
    ]
}

/// Returns the effects that stop the given program and persist its source,
/// or nothing if it isn't currently playing.
///
/// `UpdateSource` runs last so that a failed save's error message isn't
/// overwritten by the "Stopped program" status.
fn stop_program_effects(state: &AppState, ctx: &Context, i: usize) -> Vec<Effect> {
    if !ctx
        .status
        .has_active(ctx.now, &WaveformSelector::ProgramPlayback(i))
    {
        return vec![];
    }
    vec![
        Effect::StopProgram(i),
        Effect::ShowMessage(
            Severity::Info,
            format!("Stopped program {}", state.programs.display_name(i)),
        ),
        Effect::UpdateSource(i),
    ]
}

/// Returns the effects that remove the given program's pending playback and
/// persist its source, or nothing if no playback is pending.
///
/// `UpdateSource` runs last so that a failed save's error message isn't
/// overwritten by the "Removed pending" status.
fn remove_pending_effects(state: &AppState, ctx: &Context, i: usize) -> Vec<Effect> {
    if !ctx
        .status
        .has_pending(ctx.now, &WaveformSelector::ProgramPlayback(i))
    {
        return vec![];
    }
    vec![
        Effect::RemovePendingProgram(i),
        Effect::ShowMessage(
            Severity::Info,
            format!(
                "Removed pending waveform for program {}",
                state.programs.display_name(i)
            ),
        ),
        Effect::UpdateSource(i),
    ]
}

fn apply_select_program(state: &mut AppState, ctx: &Context, i: usize) -> Vec<Effect> {
    if i >= state.programs.programs().len() {
        return vec![];
    }
    let previous = state.active_program_index;
    let changed = previous != i;
    state.active_program_index = i;
    // Replace the previous status with the newly-selected program's
    // selection message. Navigation represents a fresh context, so any prior
    // "Removed pending..." / "Playing..." etc. shouldn't carry over.
    let mut effects = vec![selection_effect(state, i)];
    if changed {
        effects.push(Effect::SyncEncoders);
        // While Loop is held, the pads move on to the new program and drop
        // what was picked for the old one.
        if let Some(hold) = &mut state.loop_hold {
            hold.picked = None;
            effects.extend(held_loop_effects(state, ctx.source_stale));
        }
    }
    // Navigation goes on when the file is stale; only the save is skipped, so
    // that each move doesn't replace the selection with the stale error. Last,
    // so that a failed save's error isn't replaced by the selection.
    if !ctx.source_stale {
        effects.push(Effect::UpdateSource(previous));
    }
    effects
}

/// Toggles a sixteenth of the active program's step list: rewrites the list
/// literal in the program's text, re-evaluates and persists it, and — when the
/// program is playing — schedules or removes that one step so the change sounds
/// as soon as possible.
fn apply_toggle_sequencer_step(state: &mut AppState, ctx: &Context, sixteenth: u8) -> Vec<Effect> {
    if sixteenth >= (sequencer::MAX_PAGE + 1) * sequencer::SIXTEENTHS_PER_PAGE {
        return vec![];
    }
    // A toggle both edits and persists; refuse on top of external changes.
    if ctx.source_stale {
        return vec![Effect::ShowMessage(
            Severity::Error,
            "File changed on disk (reload before editing)".to_string(),
        )];
    }
    let i = state.active_program_index;
    let display_name = state.programs.display_name(i);
    let Some(program) = state.programs.program(i) else {
        return vec![];
    };
    let Some(shape) = sequencer::analyze(program.text()) else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!(
                "{} is not sequenceable (expected [steps] | on_beats(w))",
                display_name
            ),
        )];
    };
    let edit = sequencer::toggle_sixteenth_text(program.text(), &shape, sixteenth);

    let program = state
        .programs
        .program_mut(i)
        .expect("program existed above");
    program.record_edit(program.text().len());
    program.set_text(edit.new_text);

    let live = sequence_is_live(ctx, i);

    // The message waits for success so that a failure's error stays on screen,
    // and the play because it reads the result. A removal reads nothing, so it
    // runs either way.
    let mut on_success = vec![Effect::ShowMessage(
        Severity::Info,
        format!(
            "{} beat {} {}",
            display_name,
            edit.beat,
            if edit.turned_on { "on" } else { "off" }
        ),
    )];
    let mut on_failure = Vec::new();
    if live {
        // Steps already playing keep repeating without another Play, so their
        // marks must follow the new text here.
        on_success.push(Effect::RecordSequencerStepMarks(i));
        if edit.turned_on {
            on_success.push(Effect::PlaySequencerStep {
                program_index: i,
                sixteenth,
            });
        } else {
            for effects in [&mut on_success, &mut on_failure] {
                effects.push(Effect::RemovePendingSequencerStep {
                    program_index: i,
                    sixteenth,
                });
            }
        }
    }
    vec![
        Effect::EvaluateProgram {
            program_index: i,
            on_success,
            on_failure,
        },
        Effect::UpdateSource(i),
    ]
}

/// Returns whether the program at `program_index` is playing as a sequence:
/// its anchor step is sounding or queued.
fn sequence_is_live(ctx: &Context, program_index: usize) -> bool {
    let anchor = WaveformSelector::Only(WaveformId::Step {
        program: program_index,
        sixteenth: ANCHOR_SIXTEENTH,
    });
    ctx.status.has_active(ctx.now, &anchor) || ctx.status.has_pending(ctx.now, &anchor)
}

/// Returns the sixteenths holding a step of `text`, or none when `text` isn't
/// sequenceable.
fn step_sixteenths(text: &str) -> BTreeSet<u8> {
    sequencer::analyze(text)
        .map(|shape| {
            shape
                .steps
                .iter()
                .map(|&(beat, _)| sequencer::sixteenth_for_beat(beat))
                .collect()
        })
        .unwrap_or_default()
}

fn apply_install_keys(state: &mut AppState, program_index: usize) -> Vec<Effect> {
    // Applying with the currently-installed program uninstalls it; for any
    // other program, tries to install that one in its place.
    if let Some(keys) = &state.keys
        && keys.id == program_index
    {
        state.keys = None;
        return vec![
            // Stop every held key; their stored note-off waveforms are gone
            // with state.keys.
            Effect::ModifyWaveform {
                selector: WaveformSelector::AllKeys,
                mark_id: MarkId::Terminator,
                waveform: player::stop_ramp(),
            },
            Effect::ShowMessage(Severity::Info, "Uninstalled keys".to_string()),
        ];
    }
    vec![Effect::InstallKeys(program_index)]
}

/// Applies `Action::ToggleKeysAnnotation`.
fn apply_toggle_keys_annotation(
    state: &mut AppState,
    ctx: &Context,
    program_index: usize,
) -> Vec<Effect> {
    let name = state.programs.display_name(program_index);
    if state.programs.skip_slots(program_index).is_none() {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!("{} is empty", name),
        )];
    }
    if ctx.source_stale {
        return vec![Effect::ShowMessage(
            Severity::Warning,
            state.programs.stale_message(),
        )];
    }
    let Some(program) = state.programs.program_mut(program_index) else {
        return vec![];
    };
    if program.loop_after_beats().is_some() {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!("Remove {}'s loop first", name),
        )];
    }
    let mut effects = vec![];
    let message = match program.kind() {
        programs::ProgramKind::Waveform => {
            program.set_kind(programs::ProgramKind::Keys);
            format!("Added keys to {}", name)
        }
        programs::ProgramKind::Keys => {
            program.set_kind(programs::ProgramKind::Waveform);
            if state.keys.as_ref().is_some_and(|k| k.id == program_index) {
                effects = apply_install_keys(state, program_index);
                // Keys mode plays the instrument just uninstalled.
                if matches!(state.mode, Mode::Keys) {
                    state.mode = Mode::Select;
                }
                format!("Removed keys from {} and uninstalled it", name)
            } else {
                format!("Removed keys from {}", name)
            }
        }
    };
    effects.extend([
        Effect::ShowMessage(Severity::Info, message),
        Effect::EvaluateProgram {
            program_index,
            on_success: vec![],
            on_failure: vec![],
        },
        Effect::UpdateSource(program_index),
    ]);
    effects
}

/// Returns the effect that shows the selection message of the program at
/// `index`, or clears the message when it has none.
fn selection_effect(state: &AppState, index: usize) -> Effect {
    let message = state.programs.selection_message(index);
    if message.is_empty() {
        Effect::ClearMessage
    } else {
        Effect::ShowMessage(Severity::Info, message)
    }
}

/// Returns why the loop of the program at `program_index` can't be changed: the
/// slot is empty, the backing file is stale (`source_stale`), or the program
/// plays keys. Returns `None` when it can be changed.
pub fn loop_refusal(state: &AppState, source_stale: bool, program_index: usize) -> Option<String> {
    let name = state.programs.display_name(program_index);
    if state.programs.skip_slots(program_index).is_none() {
        return Some(format!("{} is empty", name));
    }
    if source_stale {
        return Some(state.programs.stale_message());
    }
    let program = state.programs.program(program_index)?;
    (program.kind() == programs::ProgramKind::Keys)
        .then(|| format!("{} plays keys, so it can't loop", name))
}

/// Returns the message for setting the loop of the program named `program_name`
/// to `beats`, or to play once when `beats` is `None`.
///
/// While the program is `playing`, the message says the change waits for its
/// next launch.
fn loop_message(program_name: &str, beats: Option<u32>, playing: bool) -> String {
    let setting = match beats {
        Some(beats) => format!("loops every {} beats", beats),
        None => "plays once".to_string(),
    };
    let when = if playing { " from its next launch" } else { "" };
    format!("{} {}{}", program_name, setting, when)
}

/// Applies `Action::SetLoopAfterBeats`.
fn apply_set_loop_after_beats(
    state: &mut AppState,
    ctx: &Context,
    program_index: usize,
    beats: Option<u32>,
) -> Vec<Effect> {
    if let Some(refusal) = loop_refusal(state, ctx.source_stale, program_index) {
        return vec![Effect::ShowMessage(Severity::Info, refusal)];
    }
    let name = state.programs.display_name(program_index);
    let Some(program) = state.programs.program_mut(program_index) else {
        return vec![];
    };
    program.set_loop_after_beats(beats);
    let playback = WaveformSelector::ProgramPlayback(program_index);
    let playing =
        ctx.status.has_active(ctx.now, &playback) || ctx.status.has_pending(ctx.now, &playback);
    vec![
        Effect::ShowMessage(Severity::Info, loop_message(&name, beats, playing)),
        Effect::UpdateSource(program_index),
    ]
}

/// Returns why the active program's loop can't be changed with the Launchkey's
/// Loop button: the editor mode isn't Select or Keys, or one of
/// [`loop_refusal`]'s reasons. Returns `None` when it can be changed.
pub fn held_loop_refusal(state: &AppState, source_stale: bool) -> Option<String> {
    if !matches!(state.mode, Mode::Select | Mode::Keys) {
        return Some("Loop changes only in Select and Keys modes".to_string());
    }
    loop_refusal(state, source_stale, state.active_program_index)
}

/// Returns the effects that show, on the device screen and the status line, the
/// active program's held Loop or why it can't be changed.
fn held_loop_effects(state: &AppState, source_stale: bool) -> Vec<Effect> {
    let name = state.programs.display_name(state.active_program_index);
    let (text, message) = match held_loop_refusal(state, source_stale) {
        Some(refusal) => (refusal.clone(), refusal),
        None => {
            let value = match state.held_loop().flatten() {
                Some(beats) => format!("{} beats", beats),
                None => "once".to_string(),
            };
            (
                format!("Loop: {}", value),
                format!("Loop {}: {}", name, value),
            )
        }
    };
    vec![
        Effect::SetDawModeDisplay { name, text },
        Effect::ShowMessage(Severity::Info, message),
    ]
}

/// Applies `Action::PickLoop`.
fn apply_pick_loop(state: &mut AppState, ctx: &Context, pad: LoopPad) -> Vec<Effect> {
    if state.loop_hold.is_none() || held_loop_refusal(state, ctx.source_stale).is_some() {
        return vec![];
    }
    let beats = pad.beats(ctx.beats_per_measure);
    let picked = (state.held_loop().flatten() != Some(beats)).then_some(beats);
    state.loop_hold = Some(LoopHold {
        program_index: state.active_program_index,
        picked: Some(picked),
    });
    held_loop_effects(state, ctx.source_stale)
}

/// Applies `Action::ReleaseLoop`.
fn apply_release_loop(state: &mut AppState, ctx: &Context) -> Vec<Effect> {
    let Some(hold) = state.loop_hold.take() else {
        return vec![];
    };
    let mut effects = vec![Effect::SetDawModeDisplay {
        name: state.daw_pad_mode.display_name().to_string(),
        text: String::new(),
    }];
    let i = state.active_program_index;
    if let Some(refusal) = held_loop_refusal(state, ctx.source_stale) {
        effects.push(Effect::ShowMessage(Severity::Info, refusal));
        return effects;
    }
    match hold.picked {
        Some(_) if state.is_loading() => {
            effects.push(Effect::ShowProcessing);
        }
        Some(beats) if hold.program_index == i => {
            effects.extend(apply_set_loop_after_beats(state, ctx, i, beats));
        }
        _ => effects.push(selection_effect(state, i)),
    }
    effects
}

/// Applies `Action::ChangeSkipSlots`.
fn apply_change_skip_slots(
    state: &mut AppState,
    ctx: &Context,
    program_index: usize,
    delta: i32,
) -> Vec<Effect> {
    let name = state.programs.display_name(program_index);
    let Some(skip_slots) = state.programs.skip_slots(program_index) else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!("{} is empty", name),
        )];
    };
    if ctx.source_stale {
        return vec![Effect::ShowMessage(
            Severity::Warning,
            state.programs.stale_message(),
        )];
    }
    let Some(new_skip_slots) = skip_slots.checked_add_signed(delta) else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!("Can't move {} up: no empty slot above it", name),
        )];
    };
    let last_slot = state.programs.last_slot().unwrap_or(program_index);
    if last_slot as i64 + delta as i64 >= state.programs.programs().len() as i64 {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!(
                "Can't move {} down: a program would pass the last slot",
                name
            ),
        )];
    }
    vec![Effect::MoveProgram {
        program_index,
        skip_slots: new_skip_slots,
        select: (program_index as i64 + delta as i64) as usize,
    }]
}

/// Re-parses `text` and returns its syntax errors as diagnostics. Empty
/// `text` is treated as a clean parse (renderer would have nothing to
/// highlight anyway).
fn parse_program_errors(text: &str) -> Vec<Diagnostic> {
    use crate::parser;
    // Empty (or whitespace-only) text is a pending deletion, not a parse error.
    if text.trim().is_empty() {
        Vec::new()
    } else {
        match parser::parse_program::<MarkId, _>(text, Source::Program) {
            Ok(_) => Vec::new(),
            Err(es) => es
                .into_iter()
                .map(|e| match e.range() {
                    Some(range) => Diagnostic::in_program(e.message().to_string(), range, text),
                    None => Diagnostic::message_only(e.message().to_string()),
                })
                .collect(),
        }
    }
}

/// Applies `Action::Complete` in Edit mode; does nothing in other modes.
///
/// Continues an in-progress cycle when one is stored; otherwise dispatches on
/// the text before the cursor: an identifier fragment (optionally qualified by
/// a `module.` projection) starts a completion cycle or a `(` inserts a
/// parameter hint. See [`Action::Complete`] for the user-facing behavior.
fn apply_complete(state: &mut AppState, ctx: &Context) -> Vec<Effect> {
    let Mode::Edit {
        cursor_position,
        completion,
        ..
    } = &state.mode
    else {
        return vec![];
    };
    let cursor = *cursor_position;

    // Continue a cycle: replace the previous insertion with the next ring
    // entry. The text from `start` to the cursor still holds the previous
    // insertion — every other text or cursor action clears `completion`.
    if let Some(cycle) = completion.clone() {
        let replacement = cycle
            .candidates
            .get(cycle.next)
            .unwrap_or(&cycle.original)
            .clone();
        let start = cycle.start;
        // Skip history: the whole cycle is one undo unit, recorded when the
        // cycle's first press replaced the fragment.
        edit_text_op(state, HistoryOp::Skip, |current, cursor| {
            let text = format!("{}{}{}", &current[..start], replacement, &current[cursor..]);
            Some((text, start + replacement.len()))
        });
        if let Mode::Edit { completion, .. } = &mut state.mode {
            *completion = Some(Completion {
                next: (cycle.next + 1) % (cycle.candidates.len() + 1),
                ..cycle
            });
        }
        return vec![];
    }

    let text = state.active_program().text();
    let before = &text[..cursor];
    let fragment_start = before.trim_end_matches(is_word_char).len();
    let qualifier = projection_qualifier(before, fragment_start);
    if fragment_start == cursor && qualifier.is_none() {
        if before.ends_with('(') {
            return apply_parameter_hint(state, ctx, cursor);
        }
        return vec![Effect::ShowMessage(
            Severity::Info,
            "Nothing to complete (the cursor must follow an identifier or \"(\")".to_string(),
        )];
    }

    // A fragment (possibly empty when after a `.`) ends at the cursor: start a
    // new cycle.
    let fragment = before[fragment_start..].to_string();
    let context = match ctx
        .environment
        .program_context(&state.programs, state.active_program_index)
    {
        Ok(context) => context,
        Err(error) => {
            return vec![Effect::ShowMessage(
                Severity::Info,
                format!("Can't complete: {}", error),
            )];
        }
    };
    // A fragment after a `.` is a projection name and completes only among
    // the qualifying module's bindings — when the qualifier doesn't resolve
    // to a module value there is nothing the projection could mean, so
    // nothing to offer (`time.f`, `.sq`, or the `0.` inside a float). A
    // fragment without a `.` completes among the in-scope names.
    let candidates: Vec<String> = match &qualifier {
        Some(path) => match resolve_module_path(&context, path) {
            Some(entries) => entries
                .iter()
                .rev()
                .filter(|(name, _)| name.starts_with(&fragment) && *name != fragment)
                .map(|(name, _)| name.clone())
                .collect(),
            None if path.is_empty() => {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    "Nothing to complete (no module name before '.')".to_string(),
                )];
            }
            None => {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    format!("\"{}\" is not a module", path.join(".")),
                )];
            }
        },
        None => {
            let mut seen = HashSet::new();
            let mut candidates = Vec::new();
            for (name, _) in context.iter().rev() {
                // Walking from the end, the first occurrence of a name is the
                // live binding; any earlier occurrence is shadowed.
                if seen.insert(name.clone()) && name.starts_with(&fragment) && *name != fragment {
                    candidates.push(name.clone());
                }
            }
            candidates
        }
    };
    if candidates.is_empty() {
        let message = match &qualifier {
            Some(path) => format!(
                "No completions for \"{}\" in module \"{}\"",
                fragment,
                path.join(".")
            ),
            None => format!("No completions for \"{}\"", fragment),
        };
        return vec![Effect::ShowMessage(Severity::Info, message)];
    }

    let replacement = candidates[0].clone();
    edit_text_op(state, HistoryOp::Unit, |current, cursor| {
        let text = format!(
            "{}{}{}",
            &current[..fragment_start],
            replacement,
            &current[cursor..]
        );
        Some((text, fragment_start + replacement.len()))
    });
    if let Mode::Edit { completion, .. } = &mut state.mode {
        *completion = Some(Completion {
            start: fragment_start,
            original: fragment,
            candidates,
            next: 1,
        });
    }
    vec![]
}

/// The range of the token around `cursor`: the run of like characters the
/// cursor sits in or just past, or `None` where it touches neither kind.
///
/// Names and operators are separate runs, so a cursor between the two names
/// whichever it just left — `x*|y` is the operator, `x|*y` the name. Both
/// are variables to the checker, so both have a type worth reporting.
fn token_at(text: &str, cursor: usize) -> Option<Range<usize>> {
    let before = text[..cursor].chars().next_back();
    let at = text[cursor..].chars().next();
    let class: fn(char) -> bool = match (before, at) {
        (Some(c), _) if is_word_char(c) => is_word_char,
        (Some(c), _) if is_operator_char(c) => is_operator_char,
        (_, Some(c)) if is_word_char(c) => is_word_char,
        (_, Some(c)) if is_operator_char(c) => is_operator_char,
        _ => return None,
    };
    let start = text[..cursor].trim_end_matches(class).len();
    let after = &text[cursor..];
    let end = cursor + after.len() - after.trim_start_matches(class).len();
    (start < end).then_some(start..end)
}

/// Applies `Action::ShowType` in Edit mode; does nothing in other modes.
///
/// Reports the type of the name or operator the cursor is in, or just past.
/// See [`Action::ShowType`] for the user-facing behavior.
fn apply_show_type(state: &mut AppState, ctx: &Context) -> Vec<Effect> {
    let Mode::Edit {
        cursor_position, ..
    } = &state.mode
    else {
        return vec![];
    };
    let cursor = *cursor_position;
    let text = state.active_program().text();
    let Some(token) = token_at(text, cursor) else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            "No name or operator under the cursor".to_string(),
        )];
    };
    let name = text[token.clone()].to_string();
    match ctx
        .environment
        .type_at(&state.programs, state.active_program_index, token.start)
    {
        Some(ty) => vec![Effect::ShowMessage(
            Severity::Info,
            format!("{} : {}", name, ty),
        )],
        None => vec![Effect::ShowMessage(
            Severity::Info,
            format!("No type for \"{}\"", name),
        )],
    }
}

/// Inserts a parameter hint for the call being typed: with the Edit-mode
/// `cursor` just after `(` and the identifier before it (possibly a module
/// projection) bound to a function, inserts that function's positional
/// parameters, its named parameters as `name = <default value>` pairs, and a
/// closing `)`.
fn apply_parameter_hint(state: &mut AppState, ctx: &Context, cursor: usize) -> Vec<Effect> {
    let text = state.active_program().text();
    let head = &text[..cursor - 1];
    let name_start = head.trim_end_matches(is_word_char).len();
    let name = head[name_start..].to_string();
    if name.is_empty() {
        return vec![Effect::ShowMessage(
            Severity::Info,
            "Nothing to complete".to_string(),
        )];
    }
    let qualifier = projection_qualifier(head, name_start);
    let context = match ctx
        .environment
        .program_context(&state.programs, state.active_program_index)
    {
        Ok(context) => context,
        Err(error) => {
            return vec![Effect::ShowMessage(
                Severity::Info,
                format!("Can't complete: {}", error),
            )];
        }
    };
    // A name qualified by a projection (`pm.osc(`) is looked up in that
    // module's bindings — a `.` whose qualifier doesn't resolve to a module
    // value can't be hinted; otherwise the last occurrence of the name in
    // the context is the live binding.
    let (display, value) = match &qualifier {
        Some(path) => match resolve_module_path(&context, path) {
            Some(entries) => {
                let display = format!("{}.{}", path.join("."), name);
                match entries.iter().find(|(n, _)| *n == name) {
                    Some((_, value)) => (display, value),
                    None => {
                        return vec![Effect::ShowMessage(
                            Severity::Info,
                            format!("\"{}\" is not defined", display),
                        )];
                    }
                }
            }
            None if path.is_empty() => {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    "Nothing to complete (no module name before '.')".to_string(),
                )];
            }
            None => {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    format!("\"{}\" is not a module", path.join(".")),
                )];
            }
        },
        None => match context.iter().rev().find(|(n, _)| *n == name) {
            Some((_, value)) => (name.clone(), value),
            None => {
                return vec![Effect::ShowMessage(
                    Severity::Info,
                    format!("\"{}\" is not defined", name),
                )];
            }
        },
    };
    match &value.expr {
        expr::Expr::Function {
            positional, named, ..
        } => {
            // Named defaults were evaluated when the function was defined,
            // so they print as values even when the source wrote an
            // expression (`y = 10 + 1` hints as `y = 11`).
            let mut parts: Vec<String> = positional.iter().map(|p| p.to_string()).collect();
            parts.extend(named.iter().map(|(n, v)| format!("{} = {}", n, v)));
            let hint = format!("{})", parts.join(", "));
            // Land the cursor after the first parameter, ready for a
            // delete-word to kill the placeholder and type the real
            // argument; with no parameters the call is complete, so land
            // after the ")".
            let advance = parts.first().map_or(hint.len(), |p| p.len());
            edit_text_op(state, HistoryOp::Unit, |current, cursor| {
                let mut new_text = current.to_string();
                new_text.insert_str(cursor, &hint);
                Some((new_text, cursor + advance))
            })
        }
        // TODO built-ins don't carry parameter names or arity; give BuiltIn
        // signature metadata so calls like `phase(` can be hinted too.
        expr::Expr::BuiltIn { name, .. } => vec![Effect::ShowMessage(
            Severity::Info,
            format!("No parameter hint for built-in \"{}\"", name),
        )],
        _ => vec![Effect::ShowMessage(
            Severity::Info,
            format!("\"{}\" is not a function", display),
        )],
    }
}

/// Applies `Action::Undo` or `Action::Redo`: `restore` moves the active
/// program's state between its undo and redo stacks and returns the restored
/// cursor.
///
/// In Edit mode, the Edit-mode cursor, parse errors, status message, and
/// completion cycle are refreshed, mirroring `edit_text_op`. In Record mode it
/// does nothing. In every other mode the restored text is re-evaluated and
/// persisted, and `verb` names the change in the status message ("Undid change
/// to kick"). When there is nothing to restore, shows `empty_message`.
fn apply_history_restore(
    state: &mut AppState,
    ctx: &Context,
    restore: impl FnOnce(&mut Program, usize) -> Option<usize>,
    verb: &str,
    empty_message: &str,
) -> Vec<Effect> {
    let cursor = match &state.mode {
        Mode::Edit {
            cursor_position, ..
        } => *cursor_position,
        Mode::Record { .. } => return vec![],
        _ => return apply_committed_history_restore(state, ctx, restore, verb, empty_message),
    };
    let program = state
        .programs
        .program_mut(state.active_program_index)
        .unwrap();
    let Some(new_cursor) = restore(program, cursor) else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            empty_message.to_string(),
        )];
    };
    if let Mode::Edit {
        cursor_position,
        completion,
        ..
    } = &mut state.mode
    {
        *cursor_position = new_cursor;
        *completion = None;
    }
    refresh_edit_errors(state);
    state.messages.clear();
    vec![]
}

/// Applies `restore` to the active program outside Edit mode, then re-evaluates
/// and persists the restored text.
///
/// When the program is playing as a sequence, steps the restore added are
/// scheduled and steps it removed have their queued repeats cancelled, as for
/// `Action::ToggleSequencerStep`. Refuses when the source file has changed on
/// disk.
fn apply_committed_history_restore(
    state: &mut AppState,
    ctx: &Context,
    restore: impl FnOnce(&mut Program, usize) -> Option<usize>,
    verb: &str,
    empty_message: &str,
) -> Vec<Effect> {
    // A restore both edits and persists; refuse on top of external changes.
    if ctx.source_stale {
        return vec![Effect::ShowMessage(
            Severity::Error,
            "File changed on disk (reload before editing)".to_string(),
        )];
    }
    let i = state.active_program_index;
    let display_name = state.programs.display_name(i);
    let Some(program) = state.programs.program_mut(i) else {
        return vec![];
    };
    // There is no Edit-mode cursor to save, so the redo snapshot's cursor is
    // the end of the text, as for a recorded take.
    let cursor = program.text().len();
    let old_text = program.text().to_string();
    if restore(program, cursor).is_none() {
        return vec![Effect::ShowMessage(
            Severity::Info,
            empty_message.to_string(),
        )];
    }
    // Playing steps repeat independently of the text, so bring them in line
    // with the restored step list. A play reads the result, so it waits for
    // success; a removal reads nothing, so it runs either way.
    let mut on_success = Vec::new();
    let mut on_failure = Vec::new();
    if sequence_is_live(ctx, i) {
        let old_steps = step_sixteenths(&old_text);
        let new_steps = step_sixteenths(state.active_program().text());
        // Steps already playing keep repeating without another Play, so their
        // marks must follow the restored text here.
        on_success.push(Effect::RecordSequencerStepMarks(i));
        on_success.extend(new_steps.difference(&old_steps).map(|&sixteenth| {
            Effect::PlaySequencerStep {
                program_index: i,
                sixteenth,
            }
        }));
        for effects in [&mut on_success, &mut on_failure] {
            effects.extend(old_steps.difference(&new_steps).map(|&sixteenth| {
                Effect::RemovePendingSequencerStep {
                    program_index: i,
                    sixteenth,
                }
            }));
        }
    }
    vec![
        // Posted first so that an evaluation error or a refused save, which
        // set their own message, stay on screen.
        Effect::ShowMessage(
            Severity::Info,
            format!("{} change to {}", verb, display_name),
        ),
        Effect::EvaluateProgram {
            program_index: i,
            on_success,
            on_failure,
        },
        Effect::UpdateSource(i),
    ]
}

/// Refreshes `Mode::Edit.errors` from the active program's text. Called
/// after every keystroke in Edit mode so the renderer's per-character
/// syntax highlighting stays in sync. Leaves `cursor_position` and
/// `message` untouched.
fn refresh_edit_errors(state: &mut AppState) {
    let new_errors = parse_program_errors(state.active_program().text());
    if let Mode::Edit { errors, .. } = &mut state.mode {
        *errors = new_errors;
    }
}

/// How a text edit participates in the active program's undo history.
enum HistoryOp<'a> {
    /// Typed text: extends an open insert run, starting a new undo unit only at
    /// a word boundary.
    Insert(&'a str),
    /// A standalone edit that always forms its own undo unit and closes any
    /// open insert run.
    Unit,
    /// An edit that must leave history untouched (e.g. one that itself restores
    /// or replays a recorded state).
    Skip,
}

/// Applies a text edit to the active program's Edit-mode text.
///
/// Calls `f` with the current text and cursor position; when `f` returns a new
/// (text, cursor) pair, records the pre-edit state in the program's undo
/// history per `history`, writes both back, refreshes the Edit-mode parse
/// errors, and clears the status message and any completion cycle (both
/// describe text that just changed). Does nothing outside Edit mode or when `f`
/// returns `None` — except that a `HistoryOp::Unit` edit still closes any open
/// insert run, so e.g. a no-op delete stops the next keystroke from coalescing
/// with earlier typing.
fn edit_text_op(
    state: &mut AppState,
    history: HistoryOp,
    f: impl FnOnce(&str, usize) -> Option<(String, usize)>,
) -> Vec<Effect> {
    let cursor = match &state.mode {
        Mode::Edit {
            cursor_position, ..
        } => *cursor_position,
        _ => return vec![],
    };
    let program = state
        .programs
        .program_mut(state.active_program_index)
        .unwrap();
    if let Some((new_text, new_cursor)) = f(program.text(), cursor) {
        // Record before set_text: the snapshot is the pre-edit text.
        match history {
            HistoryOp::Insert(text) => {
                if let (Some(first), Some(last)) = (text.chars().next(), text.chars().next_back()) {
                    // A new undo unit starts at each word start (a word char
                    // typed right after a non-word char); anything else extends
                    // the open run.
                    let new_unit = match program.last_inserted() {
                        None => true,
                        Some(prev) => is_word_char(first) && !is_word_char(prev),
                    };
                    program.record_insert(new_unit, last, cursor);
                }
            }
            HistoryOp::Unit => program.record_edit(cursor),
            HistoryOp::Skip => {}
        }
        program.set_text(new_text);
        if let Mode::Edit {
            cursor_position,
            completion,
            ..
        } = &mut state.mode
        {
            *cursor_position = new_cursor;
            *completion = None;
        }
        refresh_edit_errors(state);
        state.messages.clear();
    } else if let HistoryOp::Unit = history {
        program.close_insert_run();
    }
    vec![]
}

/// Moves the Edit-mode cursor: `f` maps (text, cursor) to the new position,
/// which is clamped to the text's length. Clears any completion cycle (the
/// cycle's insertion ends at the cursor, so moving it breaks the cycle) and
/// closes any insert-coalescing run (typing resumed elsewhere is a new undo
/// unit). Does nothing outside Edit mode.
fn edit_cursor_op(state: &mut AppState, f: impl FnOnce(&str, usize) -> usize) -> Vec<Effect> {
    let cursor = match &state.mode {
        Mode::Edit {
            cursor_position, ..
        } => *cursor_position,
        _ => return vec![],
    };
    let text = state.programs.programs()[state.active_program_index].text();
    let new_cursor = f(text, cursor).min(text.len());
    if let Some(program) = state.programs.program_mut(state.active_program_index) {
        program.close_insert_run();
    }
    if let Mode::Edit {
        cursor_position,
        completion,
        ..
    } = &mut state.mode
    {
        *cursor_position = new_cursor;
        *completion = None;
    }
    vec![]
}

/// Returns the byte offset of the start of the character before `cursor`, or 0
/// when the cursor is at the start of `text`.
///
/// `cursor` must lie on a char boundary of `text`.
fn prev_char_boundary(text: &str, cursor: usize) -> usize {
    text[..cursor]
        .chars()
        .next_back()
        .map_or(0, |c| cursor - c.len_utf8())
}

/// Returns the byte offset just past the character at `cursor`, or `text.len()`
/// when the cursor is already at the end of `text`.
///
/// `cursor` must lie on a char boundary of `text`.
fn next_char_boundary(text: &str, cursor: usize) -> usize {
    text[cursor..]
        .chars()
        .next()
        .map_or(text.len(), |c| cursor + c.len_utf8())
}

/// Returns true if `c` can appear in a word for cursor word operations.
///
/// Word characters are the characters that can appear in identifiers
/// (alphanumerics, `_`, and `#` — as in the note name `c#4`); everything
/// else (whitespace, operators, punctuation) separates words.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '#'
}

/// Whether `c` can appear in an operator.
///
/// The union of the characters the parser's binary and unary operator tags
/// are spelled from, so a run of them covers the longest operator the cursor
/// could be sitting in (`<=`, `~*`, `!=`).
fn is_operator_char(c: char) -> bool {
    matches!(
        c,
        '*' | '/' | '~' | '+' | '-' | '&' | '=' | '!' | '<' | '>' | '|' | '\\' | '@' | '$' | '%'
    ) || c == '?'
}

/// Returns the dotted path qualifying the word starting at `start` in `text`
/// (the `["a", "b"]` in `a.b.osc`) outermost component first.
///
/// `None` when the word doesn't follow a `.` at all; `Some(vec![])` when it
/// does but no module name precedes the dot (`.x`, or `f(x).y` where the
/// module is not a name), so the projection has no resolvable path.
fn projection_qualifier(text: &str, start: usize) -> Option<Vec<String>> {
    if !text[..start].ends_with('.') {
        return None;
    }
    let mut path = Vec::new();
    let mut end = start;
    while let Some(head) = text[..end].strip_suffix('.') {
        let word_start = head.trim_end_matches(is_word_char).len();
        if word_start == head.len() {
            break;
        }
        path.insert(0, head[word_start..].to_string());
        end = word_start;
    }
    Some(path)
}

/// Returns the bindings of the module value that `path` names in `context`: the
/// last binding of the path's first component, projected through nested module
/// values for the remaining components. `None` when `path` is empty or any step
/// is unbound or not a module value.
fn resolve_module_path<'a, M, S>(
    context: &'a [expr::NamedExpr<M, S>],
    path: &[String],
) -> Option<&'a [expr::NamedExpr<M, S>]> {
    let (first, rest) = path.split_first()?;
    // The last occurrence of the name is the live binding.
    let (_, value) = context.iter().rev().find(|(n, _)| n == first)?;
    let mut entries = match &value.expr {
        expr::Expr::BoundModule(entries) => entries.as_slice(),
        _ => return None,
    };
    for component in rest {
        // Module entries have unique names, so any occurrence is the binding.
        let (_, value) = entries.iter().find(|(n, _)| n == component)?;
        entries = match &value.expr {
            expr::Expr::BoundModule(entries) => entries.as_slice(),
            _ => return None,
        };
    }
    Some(entries)
}

/// Returns the byte offset where the word preceding the end of `prefix`
/// starts: skips any trailing non-word characters, then scans back over one
/// run of word characters (emacs `backward-word`). Returns 0 when `prefix`
/// contains no word characters.
fn prev_word_start(prefix: &str) -> usize {
    prefix
        .trim_end_matches(|c: char| !is_word_char(c))
        .trim_end_matches(is_word_char)
        .len()
}

/// Returns the byte offset just past the word at the start of `suffix`:
/// skips any leading non-word characters, then scans over one run of word
/// characters (emacs `forward-word`). Returns `suffix.len()` when `suffix`
/// contains no word characters.
fn next_word_end(suffix: &str) -> usize {
    let rest = suffix
        .trim_start_matches(|c: char| !is_word_char(c))
        .trim_start_matches(is_word_char);
    suffix.len() - rest.len()
}

fn apply_mouse_slider(state: &mut AppState, axis: usize, delta: f32) -> Vec<Effect> {
    let program_index = state.active_program_index;
    let Some(current) = state.programs.slider_normalized(program_index, axis) else {
        return vec![];
    };
    let new = (current + delta).clamp(0.0, 1.0);
    apply_slider(state, program_index, axis, new)
}

fn apply_slider(
    state: &mut AppState,
    program_index: usize,
    slider_index: usize,
    normalized: f32,
) -> Vec<Effect> {
    let Some(change) =
        state
            .programs
            .set_slider_normalized(program_index, slider_index, normalized)
    else {
        return vec![Effect::ShowMessage(
            Severity::Info,
            format!("No slider with index {}", slider_index),
        )];
    };
    let label = change.label;
    let actual_value = change.value;

    let mut effects = vec![Effect::UpdateSlider {
        mark: MarkId::Slider {
            program: program_index,
            label: label.clone(),
        },
        value: actual_value,
    }];

    let formatted_value = programs::format_sig_digits(actual_value, 3);

    // Refresh the controller's display for this encoder. In Plugin mode
    // the 8 encoders map 1:1 to the active program's sliders, so the
    // slider_index IS the encoder index. (Format matches sync_encoders.)
    effects.push(Effect::SetEncoderDisplay {
        index: slider_index as u8,
        name: label.clone(),
        value: formatted_value.clone(),
    });

    effects.push(Effect::ShowMessage(
        Severity::Info,
        format!("{}({}) = {}", label, slider_index, formatted_value,),
    ));
    effects
}

fn apply_level_db(state: &mut AppState, program_index: usize, level_db: f32) -> Vec<Effect> {
    let program = match state.programs.program_mut(program_index) {
        Some(p) => p,
        None => return vec![],
    };
    program.set_level_db(level_db);
    let amplitude = player::amplitude(level_db);

    let mut effects = vec![Effect::ModifyWaveform {
        selector: WaveformSelector::ProgramVoices(program_index),
        mark_id: MarkId::Amplitude,
        waveform: amplitude.clone(),
    }];

    // Mirror onto installed keys.
    //
    // XXX Should this go through the slider pipeline like slider updates do
    // (coalesce per quantum, ramp from prior value)? Currently each call
    // sends a Const directly to the tracker, which can cause a step change.
    if let Some(keys) = state.keys.as_mut()
        && keys.id == program_index
    {
        effects.push(Effect::ModifyWaveform {
            selector: WaveformSelector::AllKeys,
            mark_id: MarkId::Amplitude,
            waveform: amplitude,
        });
    }

    // Bank-relative encoder index for the display update.
    let bank_start = program_index - (program_index % PROGRAMS_PER_BANK);
    let encoder_index = (program_index - bank_start) as u8;
    let formatted_level = programs::format_level_db(level_db);
    effects.push(Effect::SetEncoderDisplay {
        index: encoder_index,
        name: "level".to_string(),
        value: formatted_level.clone(),
    });
    effects.push(Effect::ShowMessage(
        Severity::Info,
        format!(
            "level({}) = {}",
            state.programs.display_name(program_index),
            formatted_level
        ),
    ));
    effects
}

#[cfg(test)]
mod tests {
    use super::*;
    use mock_instant::thread_local::MockClock;
    use std::collections::HashMap;
    use std::fs;
    use std::path::PathBuf;
    use std::time::Duration;

    use crate::effects::testing::{self, Channels, empty_status};
    use crate::effects::{EffectRunner, SliderEvent, World};
    use crate::slider;
    use crate::slider_analysis;

    /// Returns the text of `state`'s current message, or "" when there is none.
    fn current_message(state: &AppState) -> &str {
        state.messages.current().map_or("", |m| m.text.as_str())
    }

    /// What one dispatch cycle did besides changing the state.
    struct Cycle {
        /// Every effect the cycle ran, oldest first.
        ran: Vec<Effect>,
        /// The commands the cycle sent to the tracker, with batches unpacked.
        commands: Vec<tracker::Command<WaveformId, MarkId>>,
        /// The events the cycle sent to the slider worker.
        sliders: Vec<SliderEvent>,
    }

    impl Cycle {
        /// Returns what `runner` ran and sent on `channels` since it was last
        /// asked, and forgets it.
        fn take(runner: &mut EffectRunner, channels: &Channels) -> Cycle {
            fn unpack(
                command: tracker::Command<WaveformId, MarkId>,
            ) -> Vec<tracker::Command<WaveformId, MarkId>> {
                match command {
                    tracker::Command::Batch(commands) => {
                        commands.into_iter().flat_map(unpack).collect()
                    }
                    command => vec![command],
                }
            }
            Cycle {
                ran: testing::take_ran(runner),
                commands: channels.commands.try_iter().flat_map(unpack).collect(),
                sliders: channels.sliders.try_iter().collect(),
            }
        }

        /// Returns a short description of each command the tracker got, for
        /// failure messages.
        fn described(&self) -> Vec<String> {
            self.commands
                .iter()
                .map(|command| match command {
                    tracker::Command::Play {
                        id,
                        start,
                        repeat_every,
                        ..
                    } => format!("Play {id:?} at {start:?} every {repeat_every:?}"),
                    tracker::Command::Modify {
                        selector, mark_id, ..
                    } => format!("Modify {mark_id:?} of {selector:?}"),
                    tracker::Command::RemovePending { selector, after } => {
                        format!("RemovePending {selector:?} after {after:?}")
                    }
                    tracker::Command::Batch(_) => "Batch".to_string(),
                })
                .collect()
        }

        /// Returns the text of each `ShowMessage` effect the cycle ran, oldest
        /// first.
        fn shown(&self) -> Vec<&str> {
            self.ran
                .iter()
                .filter_map(|effect| match effect {
                    Effect::ShowMessage(_, text) => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        }

        /// Returns whether the cycle showed a message containing `fragment`.
        fn showed(&self, fragment: &str) -> bool {
            self.shown().iter().any(|text| text.contains(fragment))
        }

        /// Returns whether the cycle sent nothing to the tracker or the slider
        /// worker and ran no message effect.
        fn is_quiet(&self) -> bool {
            self.commands.is_empty()
                && self.sliders.is_empty()
                && !self.ran.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::ShowMessage(..) | Effect::ClearMessage | Effect::ShowProcessing
                    )
                })
        }

        /// Returns the id, start and repeat of each `Play` the tracker got,
        /// oldest first.
        fn plays(&self) -> Vec<(WaveformId, tracker::Start, Option<Duration>)> {
            self.commands
                .iter()
                .filter_map(|command| match command {
                    tracker::Command::Play {
                        id,
                        start,
                        repeat_every,
                        ..
                    } => Some((id.clone(), *start, *repeat_every)),
                    _ => None,
                })
                .collect()
        }

        /// Returns the selector and bound of each `RemovePending` the tracker
        /// got, oldest first.
        fn removals(&self) -> Vec<(WaveformSelector, Option<Instant>)> {
            self.commands
                .iter()
                .filter_map(|command| match command {
                    tracker::Command::RemovePending { selector, after } => {
                        Some((selector.clone(), *after))
                    }
                    _ => None,
                })
                .collect()
        }

        /// Returns the replacement in each `Modify` of `mark_id` on the
        /// waveforms `selector` matches that the tracker got, oldest first.
        fn modifications(
            &self,
            selector: &WaveformSelector,
            mark_id: &MarkId,
        ) -> Vec<&waveform::Waveform<MarkId>> {
            self.commands
                .iter()
                .filter_map(|command| match command {
                    tracker::Command::Modify {
                        selector: s,
                        mark_id: m,
                        waveform,
                    } if s == selector && m == mark_id => Some(waveform),
                    _ => None,
                })
                .collect()
        }
    }

    /// Sets the mock clock so that `Instant::now()` returns `to`.
    fn set_clock(to: Instant) {
        let now = Instant::now();
        if to >= now {
            MockClock::advance(to - now);
        } else {
            MockClock::set_time(MockClock::time() - (now - to));
        }
    }

    /// Dispatches `action` into a runner playing at 60 bpm in 4/4 that
    /// resolves modules under `library_root`, while the tracker reports
    /// `status`, without answering the evaluations it starts. Returns the
    /// runner and its channels.
    fn dispatch_unanswered(
        state: &mut AppState,
        status: &tracker::Status<WaveformId>,
        library_root: PathBuf,
        action: Action,
    ) -> (EffectRunner, Channels) {
        let (mut runner, channels) = testing::runner_with_jobs(60, library_root);
        let mut world = World {
            launchkey: None,
            status,
        };
        runner.dispatch(state, &mut world, vec![action]);
        (runner, channels)
    }

    /// Answers every evaluation `runner` has sent on `channels`, while the
    /// tracker reports `status`, and returns what `runner` did since it was
    /// last asked.
    fn answer(
        runner: &mut EffectRunner,
        channels: &Channels,
        state: &mut AppState,
        status: &tracker::Status<WaveformId>,
    ) -> Cycle {
        let mut world = World {
            launchkey: None,
            status,
        };
        testing::process_jobs(runner, state, &mut world, &channels.jobs);
        Cycle::take(runner, channels)
    }

    /// Dispatches `action` as [`dispatch_unanswered`] does, then answers the
    /// evaluations it starts.
    fn dispatch_in(
        state: &mut AppState,
        status: &tracker::Status<WaveformId>,
        library_root: PathBuf,
        action: Action,
    ) -> Cycle {
        let (mut runner, channels) = dispatch_unanswered(state, status, library_root, action);
        answer(&mut runner, &channels, state, status)
    }

    /// Dispatches `action` while the tracker reports `status`.
    fn dispatch_with_status(
        state: &mut AppState,
        status: &tracker::Status<WaveformId>,
        action: Action,
    ) -> Cycle {
        dispatch_in(state, status, PathBuf::new(), action)
    }

    /// Dispatches `action` while nothing plays.
    fn dispatch(state: &mut AppState, action: Action) -> Cycle {
        dispatch_with_status(state, &empty_status(), action)
    }

    /// Returns `source` built into a program set as at startup, with every
    /// program evaluated, backed by `input_path`.
    fn loaded_at(source: &str, input_path: PathBuf) -> AppState {
        let mut state = AppState::from_source(source.to_string(), input_path)
            .expect("test source should parse");
        let (mut runner, channels) = testing::runner_with_jobs(60, PathBuf::new());
        runner.load(&mut state, source.to_string(), true, None);
        answer(&mut runner, &channels, &mut state, &empty_status());
        state
    }

    /// Returns `source` built into a program set as at startup, with every
    /// program evaluated. Saving it writes no file.
    fn loaded(source: &str) -> AppState {
        loaded_at(source, PathBuf::new())
    }

    /// Returns `source` built into a program set as at startup, backed by a
    /// fresh temporary file named for `test`, and that file's path.
    fn loaded_from_file(test: &str, source: &str) -> (AppState, PathBuf) {
        let (_, path) = testing::file_backed_state(test, source);
        (loaded_at(source, path.clone()), path)
    }

    /// Installs the keys program at `index` as the keys instrument.
    #[track_caller]
    fn install_keys(state: &mut AppState, index: usize) {
        dispatch(state, Action::ToggleInstalledKeys(index));
        assert_eq!(
            state.keys.as_ref().map(|keys| keys.id),
            Some(index),
            "the program at {index} should install"
        );
    }

    /// A status with program 0's waveform starting at `start` (before now =
    /// active, after now = pending).
    fn status_with_start(start: Instant) -> tracker::Status<WaveformId> {
        let mut status = empty_status();
        status.start_times.push((WaveformId::Program(0), start));
        status
    }

    /// A status whose measure boundaries (4 beats at 60 bpm) fall at `t0`
    /// plus 0, 4, 8 and 12 seconds.
    fn measures(t0: Instant) -> tracker::Status<WaveformId> {
        let mut status = empty_status();
        for k in 0..4 {
            status.start_times.push((
                WaveformId::Beats(k % 2 == 1),
                t0 + Duration::from_secs(4 * k),
            ));
        }
        status
    }

    /// Dispatches `action` at `seconds` past `t0` against
    /// [`measures`]`(t0)`, leaving the clock there.
    fn dispatch_at(state: &mut AppState, t0: Instant, seconds: f64, action: Action) -> Cycle {
        set_clock(t0 + Duration::from_secs_f64(seconds));
        dispatch_with_status(state, &measures(t0), action)
    }

    /// Source text for a waveform program that evaluates to one second of a
    /// constant.
    const PLAYS: &str = "1 | fin(time - 1)";

    /// Returns a state whose slot 1 holds an evaluated waveform program
    /// bound to `_` (so navigation shows no name). Saving it writes no file.
    fn test_state() -> AppState {
        loaded(&format!("#{{level_db=0}}\n_ = {PLAYS};"))
    }

    /// Returns a state whose one program loops every 8 beats.
    fn looping_state() -> AppState {
        loaded(&format!("#{{loop_after_beats=8}}\n_ = {PLAYS};"))
    }

    /// A waveform program and a keys program with a keys program installed.
    const KEYS_SOURCE: &str = "#{level_db=0}\nw = 1 | fin(time - 1);\n\
        #{keys, level_db=0}\nk = fn(note, vel) => (0, 0);\n";

    /// Returns whether `waveform` is an `Amplitude` mark over `amplitude`.
    fn is_amplitude(waveform: &waveform::Waveform<MarkId>, amplitude: f32) -> bool {
        is_marked_const(waveform, &MarkId::Amplitude, amplitude)
    }

    /// Returns whether `waveform` is a `mark` mark over the constant `value`.
    fn is_marked_const(waveform: &waveform::Waveform<MarkId>, mark: &MarkId, value: f32) -> bool {
        matches!(
            waveform,
            waveform::Waveform::Marked { id, waveform }
                if id == mark
                    && matches!(**waveform, waveform::Waveform::Const(a) if (a - value).abs() < 1e-6)
        )
    }

    /// Setting a program's level changes the amplitude of what it plays: its
    /// own voices and, when it is the installed keys program, every key.
    #[test]
    fn set_level_db_sets_the_amplitude_of_what_the_program_plays() {
        for (case, program, keys) in [("waveform", 0, false), ("installed keys", 1, true)] {
            let mut state = loaded(KEYS_SOURCE);
            install_keys(&mut state, 1);
            let cycle = dispatch(
                &mut state,
                Action::SetLevelDb {
                    program,
                    level_db: -20.0,
                },
            );
            assert!(
                (state.programs.programs()[program].level_db() - -20.0).abs() < 1e-6,
                "{case}"
            );
            let voices = cycle.modifications(
                &WaveformSelector::ProgramVoices(program),
                &MarkId::Amplitude,
            );
            assert!(
                matches!(&voices[..], [w] if is_amplitude(w, 0.1)),
                "{case}: {voices:?}"
            );
            let all_keys = cycle.modifications(&WaveformSelector::AllKeys, &MarkId::Amplitude);
            if keys {
                assert!(
                    matches!(&all_keys[..], [w] if is_amplitude(w, 0.1)),
                    "{case}: {all_keys:?}"
                );
            } else {
                assert!(all_keys.is_empty(), "{case}: {all_keys:?}");
            }
        }
    }

    /// Toggling the installed keys program uninstalls it and stops every
    /// held key; toggling another keys program installs it.
    #[test]
    fn toggling_installed_keys_installs_or_uninstalls_and_stops_held_keys() {
        let mut state = loaded(KEYS_SOURCE);
        let cycle = dispatch(&mut state, Action::ToggleInstalledKeys(1));
        assert_eq!(state.keys.as_ref().map(|keys| keys.id), Some(1));
        assert!(cycle.commands.is_empty(), "{:?}", cycle.described());

        let cycle = dispatch(&mut state, Action::ToggleInstalledKeys(1));
        assert!(state.keys.is_none());
        assert_eq!(
            cycle
                .modifications(&WaveformSelector::AllKeys, &MarkId::Terminator)
                .len(),
            1,
            "{:?}",
            cycle.described()
        );
        assert!(cycle.showed("Uninstalled keys"), "{:?}", cycle.shown());
    }

    #[test]
    fn insert_text_refreshes_edit_mode_errors() {
        // Start in Edit mode with a clean program and a snapshot saying
        // "no errors" (as `Action::EnterEditMode` would have populated).
        // Typing a character that breaks the parse should be reflected
        // in `Mode::Edit.errors`, otherwise the renderer's per-character
        // highlighting goes stale.
        let mut state =
            AppState::from_source(String::new(), std::path::PathBuf::new()).expect("empty source");
        state.mode = Mode::Edit {
            cursor_position: 0,
            errors: vec![],
            completion: None,
        };
        dispatch(&mut state, Action::InsertText("(".to_string()));
        let Mode::Edit { errors, .. } = &state.mode else {
            panic!("expected Edit mode after InsertText");
        };
        assert!(
            !errors.is_empty(),
            "expected parse errors after inserting an unbalanced '('"
        );
        // Now type the closing paren — errors should clear.
        dispatch(&mut state, Action::InsertText("1)".to_string()));
        let Mode::Edit { errors, .. } = &state.mode else {
            panic!("expected Edit mode after second InsertText");
        };
        assert!(
            errors.is_empty(),
            "expected no errors once parens are balanced, got {:?}",
            errors
        );
    }

    #[test]
    fn cursor_ops_respect_multibyte_char_boundaries() {
        // Arrow keys must move over whole characters, not bytes:
        // stepping left over a 2-byte char and typing used to panic
        // in `insert_str` with a mid-char cursor.
        let mut state =
            AppState::from_source(String::new(), std::path::PathBuf::new()).expect("empty source");
        state.mode = Mode::Edit {
            cursor_position: 0,
            errors: vec![],
            completion: None,
        };
        dispatch(&mut state, Action::InsertText("π".to_string()));
        dispatch(&mut state, Action::MoveCursorBy(-1));
        let Mode::Edit {
            cursor_position, ..
        } = state.mode
        else {
            panic!("expected Edit mode");
        };
        assert_eq!(cursor_position, 0);
        dispatch(&mut state, Action::InsertText("x".to_string()));
        assert_eq!(state.active_program().text(), "xπ");
    }

    /// Deleting the character before or after the cursor removes a whole
    /// multibyte character, and deleting past the end of the text does
    /// nothing.
    #[test]
    fn deleting_a_char_removes_a_whole_multibyte_char() {
        // Removing at a byte offset used to panic mid-char.
        for (case, text, cursor, action, expected) in [
            (
                "backspace",
                "aπ",
                3,
                Action::DeleteCharBeforeCursor,
                ("a", 1),
            ),
            ("delete", "πa", 0, Action::DeleteCharAfterCursor, ("a", 0)),
            (
                "delete at the end",
                "a",
                1,
                Action::DeleteCharAfterCursor,
                ("a", 1),
            ),
        ] {
            let mut state = edit_state(EDIT_SOURCE, text, cursor);
            dispatch(&mut state, action);
            assert_eq!(
                edit_text_and_cursor(&state),
                (expected.0.to_string(), expected.1),
                "{case}"
            );
        }
    }

    #[test]
    fn delete_word_handles_multibyte_whitespace() {
        // `prev_word_start` must skip past the full whitespace char
        // even when it's multi-byte (e.g. a non-breaking space).
        let mut state =
            AppState::from_source(String::new(), std::path::PathBuf::new()).expect("empty source");
        state.mode = Mode::Edit {
            cursor_position: 0,
            errors: vec![],
            completion: None,
        };
        dispatch(&mut state, Action::InsertText("a\u{a0}bc".to_string()));
        dispatch(&mut state, Action::DeleteWordBeforeCursor);
        assert_eq!(state.active_program().text(), "a\u{a0}");
    }

    /// Moving by word skips characters that can't be in an identifier, then
    /// one run of characters that can (letters, digits, `_` and `#`).
    #[test]
    fn move_cursor_by_word_stops_at_identifier_boundaries() {
        for (text, cursor, action, expected) in [
            ("sine(440)", 9, Action::MoveCursorToPreviousWord, 5),
            ("sine(", 5, Action::MoveCursorToPreviousWord, 0),
            ("a + b", 5, Action::MoveCursorToPreviousWord, 4),
            ("a + ", 4, Action::MoveCursorToPreviousWord, 0),
            ("c#4", 3, Action::MoveCursorToPreviousWord, 0),
            ("x_1", 3, Action::MoveCursorToPreviousWord, 0),
            ("+-*/", 4, Action::MoveCursorToPreviousWord, 0),
            ("", 0, Action::MoveCursorToPreviousWord, 0),
            ("sine(440)", 0, Action::MoveCursorToNextWord, 4),
            ("sine(440)", 4, Action::MoveCursorToNextWord, 8),
            (" + b", 0, Action::MoveCursorToNextWord, 4),
            ("+-*/", 0, Action::MoveCursorToNextWord, 4),
            ("", 0, Action::MoveCursorToNextWord, 0),
        ] {
            let case = format!("{action:?} in {text:?} from {cursor}");
            let mut state = edit_state(EDIT_SOURCE, text, cursor);
            dispatch(&mut state, action);
            assert_eq!(
                edit_text_and_cursor(&state),
                (text.to_string(), expected),
                "{case}"
            );
        }
    }

    #[test]
    fn delete_word_after_cursor_deletes_through_next_word() {
        let mut state =
            AppState::from_source(String::new(), std::path::PathBuf::new()).expect("empty source");
        state.mode = Mode::Edit {
            cursor_position: 0,
            errors: vec![],
            completion: None,
        };
        dispatch(&mut state, Action::InsertText("sine(440)".to_string()));
        dispatch(&mut state, Action::MoveCursorToStart);
        dispatch(&mut state, Action::DeleteWordAfterCursor);
        assert_eq!(state.active_program().text(), "(440)");
        dispatch(&mut state, Action::DeleteWordAfterCursor);
        assert_eq!(state.active_program().text(), ")");
        // No word after the cursor: delete to the end of the text.
        dispatch(&mut state, Action::DeleteWordAfterCursor);
        assert_eq!(state.active_program().text(), "");
        // No-op on empty text.
        dispatch(&mut state, Action::DeleteWordAfterCursor);
        assert_eq!(state.active_program().text(), "");
    }

    #[test]
    fn delete_to_end_of_line_deletes_rest_then_newline() {
        let mut state =
            AppState::from_source(String::new(), std::path::PathBuf::new()).expect("empty source");
        state.mode = Mode::Edit {
            cursor_position: 0,
            errors: vec![],
            completion: None,
        };
        dispatch(&mut state, Action::InsertText("ab\ncd".to_string()));
        dispatch(&mut state, Action::MoveCursorToStart);
        dispatch(&mut state, Action::MoveCursorBy(1));
        dispatch(&mut state, Action::DeleteToEndOfLine);
        assert_eq!(state.active_program().text(), "a\ncd");
        // At the end of a line: the newline itself is deleted.
        dispatch(&mut state, Action::DeleteToEndOfLine);
        assert_eq!(state.active_program().text(), "acd");
        dispatch(&mut state, Action::DeleteToEndOfLine);
        assert_eq!(state.active_program().text(), "a");
        // No-op at the end of the text.
        dispatch(&mut state, Action::DeleteToEndOfLine);
        assert_eq!(state.active_program().text(), "a");
    }

    /// Source for a state with one waveform program, for editing.
    const EDIT_SOURCE: &str = "#{level_db=0}\n_ = 1 | fin(time - 1);";

    /// Builds a state from `source` whose slot-0 program text is replaced by
    /// `text`, in Edit mode with the cursor at `cursor`.
    fn edit_state(source: &str, text: &str, cursor: usize) -> AppState {
        let mut state = AppState::from_source(source.to_string(), std::path::PathBuf::new())
            .expect("test source should parse");
        state
            .programs
            .program_mut(0)
            .unwrap()
            .set_text(text.to_string());
        state.mode = Mode::Edit {
            cursor_position: cursor,
            errors: vec![],
            completion: None,
        };
        state
    }

    /// The active program's (text, cursor) pair; panics outside Edit mode.
    fn edit_text_and_cursor(state: &AppState) -> (String, usize) {
        let Mode::Edit {
            cursor_position, ..
        } = state.mode
        else {
            panic!("expected Edit mode, got {:?}", state.mode);
        };
        (state.active_program().text().to_string(), cursor_position)
    }

    #[test]
    fn complete_cycles_through_matching_names_most_recent_first() {
        let mut state = edit_state(
            "not_fo = 1;\nnot_fu = 2;\nnot_foo = 3;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "not_f",
            5,
        );
        for (text, cursor) in [
            ("not_foo", 7), // the most recently bound match comes first
            ("not_fu", 6),
            ("not_fo", 6),
            ("not_f", 5), // the ring wraps through the original fragment
            ("not_foo", 7),
        ] {
            dispatch(&mut state, Action::Complete);
            assert_eq!(edit_text_and_cursor(&state), (text.to_string(), cursor));
        }
    }

    #[test]
    fn complete_skips_shadowed_names() {
        let mut state = edit_state(
            "za = 1;\nza = 2;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "z",
            1,
        );
        dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("za".to_string(), 2));
        // The shadowed za was skipped, so the next stop is the original.
        dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("z".to_string(), 1));
    }

    #[test]
    fn complete_includes_builtin_names() {
        // cSpell:disable
        let mut state = edit_state("#{level_db=0}\n_ = 1 | fin(time - 1);", "appe", 4);
        // cSpell:enable
        dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("append".to_string(), 6));
    }

    /// The message a `ShowType` produced; panics if it produced none.
    #[track_caller]
    fn show_type_message(source: &str, text: &str, cursor: usize) -> String {
        let mut state = edit_state(source, text, cursor);
        let cycle = dispatch(&mut state, Action::ShowType);
        cycle
            .shown()
            .first()
            .expect("ShowType should report something")
            .to_string()
    }

    #[test]
    fn show_type_reports_the_identifier_under_the_cursor() {
        let source = "wave = 1 | fin(time - 1);\n#{level_db=0}\n_ = 1 | fin(time - 1);";
        // A name bound in the source, with the cursor inside it and just past
        // it.
        assert_eq!(show_type_message(source, "wave", 1), "wave : waveform");
        assert_eq!(show_type_message(source, "wave", 4), "wave : waveform");
        // A parameter reads as what the body settled it to, not as an
        // unknown — the point of reporting after inference finishes.
        assert_eq!(
            show_type_message(source, "fn(dur) => time | fin(dur)", 23),
            "dur : waveform"
        );
        // A let-bound name, and an overloaded one, both from inside the
        // expression rather than from the program's bindings.
        assert_eq!(
            show_type_message(source, "let n = 1 in n + 2", 13),
            "n : int"
        );
    }

    #[test]
    fn show_type_reports_operators_too() {
        let source = "#{level_db=0}\n_ = 1 | fin(time - 1);";
        // An operator is a variable to the checker, so it has a type worth
        // reporting. A run of operator characters is one token, so the cursor
        // inside `<=` names the whole operator rather than `<`. Unary and
        // binary uses share one name. Names and operators are separate
        // tokens, so a cursor between them names whichever it just left. `\\`
        // is a variable like the rest, which needs its span from the parser.
        for (text, cursor, reported) in [
            ("1 <= 2", 2, "<= : "),
            ("1 <= 2", 3, "<= : "),
            ("-time", 0, "- : "),
            ("time+1", 4, "time : "),
            ("time+1", 5, "+ : "),
            ("seq(0)(1) \\ 1", 10, "\\ : "),
        ] {
            let message = show_type_message(source, text, cursor);
            assert!(
                message.starts_with(reported),
                "{text:?} at {cursor}: {message:?}"
            );
        }
    }

    #[test]
    fn show_type_reports_when_there_is_nothing_to_report() {
        let source = "#{level_db=0}\n_ = 1 | fin(time - 1);";
        // Touching neither a name nor an operator.
        assert!(show_type_message(source, "1  + 2", 2).contains("No name or operator"));
        // A name the checker has no type for.
        assert!(show_type_message(source, "nope + 1", 2).contains("No type for \"nope\""));
        // `|` is reverse application, not a function: the parser applies the
        // right-hand side directly, so there is no variable to report on.
        assert!(show_type_message(source, "time | fin(1)", 5).contains("No type for \"|\""));
    }

    #[test]
    fn completion_cycle_resets_after_another_action() {
        let mut state = edit_state(
            "not_ba = 1;\nnot_baz = 2;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "not_b",
            5,
        );
        dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("not_baz".to_string(), 7));
        // Any cursor motion ends the cycle: the next completion starts fresh
        // from the (now fully typed) fragment "not_baz", which matches nothing.
        dispatch(&mut state, Action::MoveCursorBy(-1));
        dispatch(&mut state, Action::MoveCursorBy(1));
        let cycle = dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("not_baz".to_string(), 7));
        assert!(cycle.showed("No completions"), "{:?}", cycle.shown());
    }

    #[test]
    fn complete_after_open_paren_inserts_parameter_hint() {
        let mut state = edit_state(
            "foo = fn(x, y = 10 + 1) => x * y;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "foo(",
            4,
        );
        dispatch(&mut state, Action::Complete);
        // The named default was evaluated at definition (10 + 1 → 11), and
        // the cursor lands after the first parameter, ready to replace it.
        assert_eq!(
            edit_text_and_cursor(&state),
            ("foo(x, y = 11)".to_string(), 5)
        );
    }

    #[test]
    fn complete_after_open_paren_of_builtin_reports_no_hint() {
        let mut state = edit_state("#{level_db=0}\n_ = 1 | fin(time - 1);", "log(", 4);
        let cycle = dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("log(".to_string(), 4));
        assert!(cycle.showed("built-in"), "{:?}", cycle.shown());
    }

    /// Writes a library root holding modules for completion tests — `pm`
    /// with two `piano_*` bindings and `outer` re-exporting `pm` as
    /// `alias` — and returns that root.
    ///
    /// The files are written once per process: tests sharing the root run
    /// in parallel, and a rewrite is not atomic, so a concurrent reader
    /// could otherwise see a truncated module.
    fn completion_library_root() -> std::path::PathBuf {
        static ROOT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
        ROOT.get_or_init(|| {
            let dir = std::env::temp_dir().join("tuun_test_completion_modules");
            std::fs::create_dir_all(&dir).expect("temp module dir");
            std::fs::write(
                dir.join("pm.tuun"),
                "piano_keys = fn(freq, gain = 1 + 1) => freq;\npiano_bass = 2;\n",
            )
            .expect("write pm module");
            std::fs::write(dir.join("outer.tuun"), "use pm;\nalias = pm;\n")
                .expect("write outer module");
            dir
        })
        .clone()
    }

    /// Dispatches `action` into a runner resolving modules under `root`.
    fn dispatch_with_library_root(state: &mut AppState, root: PathBuf, action: Action) -> Cycle {
        dispatch_in(state, &empty_status(), root, action)
    }

    /// Completing after a module name and a dot cycles through the module's
    /// bindings that start with the fragment, most recent first, wrapping
    /// through the original fragment.
    #[test]
    fn complete_qualified_fragment_uses_module_bindings() {
        let root = completion_library_root();
        for (fragment, ring) in [
            ("pm.pia", ["pm.piano_bass", "pm.piano_keys", "pm.pia"]),
            ("pm.", ["pm.piano_bass", "pm.piano_keys", "pm."]),
        ] {
            let mut state = edit_state(
                "use pm;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
                fragment,
                fragment.len(),
            );
            for text in ring {
                dispatch_with_library_root(&mut state, root.clone(), Action::Complete);
                assert_eq!(
                    edit_text_and_cursor(&state),
                    (text.to_string(), text.len()),
                    "completing {fragment:?}"
                );
            }
        }
    }

    #[test]
    fn complete_through_nested_module_values() {
        let mut state = edit_state(
            "use outer;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "outer.alias.piano_k",
            19,
        );
        let root = completion_library_root();
        dispatch_with_library_root(&mut state, root, Action::Complete);
        assert_eq!(
            edit_text_and_cursor(&state),
            ("outer.alias.piano_keys".to_string(), 22)
        );
    }

    #[test]
    fn complete_qualified_fragment_without_matches_names_the_module() {
        let mut state = edit_state(
            "use pm;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "pm.zzz",
            6,
        );
        let root = completion_library_root();
        let cycle = dispatch_with_library_root(&mut state, root, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("pm.zzz".to_string(), 6));
        assert!(
            cycle.showed("\"zzz\" in module \"pm\""),
            "{:?}",
            cycle.shown()
        );
    }

    /// Completing or hinting after a dot refuses, leaving the text as it is,
    /// unless a module name comes before the dot.
    #[test]
    fn complete_without_a_module_before_the_dot_refuses() {
        let source = "w = 1 | fin(time - 1);\nfoo = 2;\n#{level_db=0}\n_ = 1 | fin(time - 1);";
        for (case, text, reported) in [
            // Bound, but not to a module: `w.f` must not become `w.foo`.
            ("non-module name", "w.f", "\"w\" is not a module"),
            ("unbound name", "x.sin", "\"x\" is not a module"),
            // Mid-float, the dot looks like a projection of `0`.
            ("number", "_ = 0.", "\"0\" is not a module"),
            // `w.foo(` must not hint the parameters of the bare `foo`.
            ("parameter hint", "w.foo(", "\"w\" is not a module"),
            // A call result can't be resolved statically.
            ("projection", ".s", "no module name"),
            ("bare dot", ".", "no module name"),
            ("call result", "fin(1).s", "no module name"),
        ] {
            let mut state = edit_state(source, text, text.len());
            let cycle = dispatch(&mut state, Action::Complete);
            assert_eq!(
                edit_text_and_cursor(&state),
                (text.to_string(), text.len()),
                "{case}"
            );
            assert!(cycle.showed(reported), "{case}: {:?}", cycle.shown());
        }
    }

    #[test]
    fn complete_after_open_paren_hints_module_binding_parameters() {
        let mut state = edit_state(
            "use pm;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "pm.piano_keys(",
            14,
        );
        let root = completion_library_root();
        dispatch_with_library_root(&mut state, root, Action::Complete);
        // The named default was evaluated when the module loaded (1 + 1 → 2).
        assert_eq!(
            edit_text_and_cursor(&state),
            ("pm.piano_keys(freq, gain = 2)".to_string(), 18)
        );
    }

    #[test]
    fn parameter_hint_for_missing_module_binding_names_the_projection() {
        let mut state = edit_state(
            "use pm;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "pm.nope(",
            8,
        );
        let root = completion_library_root();
        let cycle = dispatch_with_library_root(&mut state, root, Action::Complete);
        assert!(cycle.showed("\"pm.nope\""), "{:?}", cycle.shown());
    }

    #[test]
    fn undo_reverts_last_unit_and_redo_restores_it() {
        let mut state = edit_state("", "", 0);
        // Two units: "440" starts a new one ('4' typed right after '(').
        dispatch(&mut state, Action::InsertText("sine(".to_string()));
        dispatch(&mut state, Action::InsertText("440".to_string()));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("sine(".to_string(), 5));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("".to_string(), 0));
        dispatch(&mut state, Action::Redo);
        assert_eq!(edit_text_and_cursor(&state), ("sine(".to_string(), 5));
        dispatch(&mut state, Action::Redo);
        assert_eq!(edit_text_and_cursor(&state), ("sine(440".to_string(), 8));
    }

    #[test]
    fn typing_coalesces_units_at_word_starts() {
        let mut state = edit_state("", "", 0);
        for c in "sine(440) | env".chars() {
            dispatch(&mut state, Action::InsertText(c.to_string()));
        }
        dispatch(&mut state, Action::Undo);
        assert_eq!(
            edit_text_and_cursor(&state),
            ("sine(440) | ".to_string(), 12)
        );
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("sine(".to_string(), 5));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("".to_string(), 0));
        let cycle = dispatch(&mut state, Action::Undo);
        assert!(cycle.showed("Nothing to undo"), "{:?}", cycle.shown());
    }

    /// Undo and redo with nothing to restore say so and leave the text and
    /// the mode as they are, in Edit and in Select mode.
    #[test]
    fn undo_and_redo_show_message_when_history_is_empty() {
        for (case, mut state) in [
            ("edit", edit_state(EDIT_SOURCE, "", 0)),
            ("select", test_state()),
        ] {
            let text = state.active_program().text().to_string();
            let mode = format!("{:?}", state.mode);
            for (action, reported) in [
                (Action::Undo, "Nothing to undo"),
                (Action::Redo, "Nothing to redo"),
            ] {
                let cycle = dispatch(&mut state, action);
                assert!(cycle.showed(reported), "{case}: {:?}", cycle.shown());
                assert_eq!(state.active_program().text(), text, "{case}");
                assert_eq!(format!("{:?}", state.mode), mode, "{case}");
            }
        }
    }

    #[test]
    fn fresh_edit_clears_redo_stack() {
        let mut state = edit_state("", "", 0);
        dispatch(&mut state, Action::InsertText("ab".to_string()));
        dispatch(&mut state, Action::Undo);
        dispatch(&mut state, Action::InsertText("cd".to_string()));
        let cycle = dispatch(&mut state, Action::Redo);
        assert!(cycle.showed("Nothing to redo"), "{:?}", cycle.shown());
    }

    #[test]
    fn delete_ops_record_units_and_close_the_run() {
        let mut state = edit_state("", "", 0);
        dispatch(&mut state, Action::InsertText("ab".to_string()));
        dispatch(&mut state, Action::DeleteCharBeforeCursor);
        // 'c' after 'b' would coalesce if the delete hadn't closed the run.
        dispatch(&mut state, Action::InsertText("c".to_string()));
        assert_eq!(edit_text_and_cursor(&state), ("ac".to_string(), 2));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("a".to_string(), 1));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("ab".to_string(), 2));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("".to_string(), 0));
    }

    #[test]
    fn completion_cycle_undoes_as_one_unit() {
        let mut state = edit_state(
            "not_fo = 1;\nnot_fu = 2;\nnot_foo = 3;\n#{level_db=0}\n_ = 1 | fin(time - 1);",
            "not_f",
            5,
        );
        dispatch(&mut state, Action::Complete);
        dispatch(&mut state, Action::Complete);
        assert_eq!(edit_text_and_cursor(&state), ("not_fu".to_string(), 6));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("not_f".to_string(), 5));
        dispatch(&mut state, Action::Redo);
        assert_eq!(edit_text_and_cursor(&state), ("not_fu".to_string(), 6));
    }

    #[test]
    fn undo_refreshes_edit_errors_and_clears_completion() {
        let mut state = edit_state("", "", 0);
        dispatch(&mut state, Action::InsertText("(".to_string()));
        let Mode::Edit { errors, .. } = &state.mode else {
            panic!("expected Edit mode");
        };
        assert!(!errors.is_empty(), "expected parse errors for \"(\"");
        dispatch(&mut state, Action::Undo);
        let Mode::Edit {
            errors, completion, ..
        } = &state.mode
        else {
            panic!("expected Edit mode");
        };
        assert!(errors.is_empty(), "expected no errors after undo");
        assert!(completion.is_none());
        dispatch(&mut state, Action::Redo);
        let Mode::Edit { errors, .. } = &state.mode else {
            panic!("expected Edit mode");
        };
        assert!(!errors.is_empty(), "expected parse errors again after redo");
    }

    #[test]
    fn noop_edit_records_no_history() {
        let mut state = edit_state("", "", 0);
        dispatch(&mut state, Action::DeleteCharBeforeCursor);
        let cycle = dispatch(&mut state, Action::Undo);
        assert!(cycle.showed("Nothing to undo"), "{:?}", cycle.shown());
    }

    #[test]
    fn history_survives_mode_round_trip() {
        let mut state = edit_state("", "", 0);
        dispatch(&mut state, Action::InsertText("12".to_string()));
        dispatch(&mut state, Action::EnterSelectMode);
        assert!(matches!(state.mode, Mode::Select), "{:?}", state.mode);
        dispatch(&mut state, Action::EnterEditMode);
        // A new unit only because EnterEditMode closed the insert run —
        // '3' right after '2' would otherwise coalesce.
        dispatch(&mut state, Action::InsertText("34".to_string()));
        assert_eq!(edit_text_and_cursor(&state), ("1234".to_string(), 4));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("12".to_string(), 2));
        dispatch(&mut state, Action::Undo);
        assert_eq!(edit_text_and_cursor(&state), ("".to_string(), 0));
    }

    /// Two waveform programs: `kick` in slot 1 and `_` in slot 2.
    const TWO_PROGRAMS: &str = "#{level_db=0}\nkick = 1 | fin(time - 1);\n\
        #{level_db=0}\n_ = 1 | fin(time - 1);\n";

    /// Selecting a program replaces the message with the program's address
    /// and name, and selecting an empty slot clears it.
    #[test]
    fn navigation_shows_the_selected_program() {
        let mut state = loaded(TWO_PROGRAMS);
        let cycle = dispatch(&mut state, Action::AdvanceProgram(1));
        assert_eq!(state.active_program_index, 1);
        assert_eq!(cycle.shown(), ["A:2"], "advance");

        for (case, index, shown) in [
            ("named", 0, Some("kick")),
            ("anonymous", 1, Some("A:2")),
            ("empty slot", 2, None),
        ] {
            let cycle = dispatch(&mut state, Action::SelectProgram(index));
            assert_eq!(state.active_program_index, index, "{case}");
            match shown {
                Some(fragment) => assert!(
                    matches!(&cycle.shown()[..], [text] if text.contains(fragment)),
                    "{case}: {:?}",
                    cycle.shown()
                ),
                None => assert!(
                    cycle
                        .ran
                        .iter()
                        .any(|effect| matches!(effect, Effect::ClearMessage)),
                    "{case}: {:?}",
                    cycle.ran
                ),
            }
        }
    }

    /// A level change reaches the saved source once the program is
    /// launched, stopped, dequeued or left.
    #[test]
    fn a_level_change_is_saved_on_launch_stop_dequeue_or_navigation() {
        MockClock::set_time(Duration::from_secs(60));
        let now = Instant::now();
        for (case, status, action) in [
            (
                "launch",
                empty_status(),
                Action::PlayProgram {
                    program_index: 0,
                    launch: Launch::Now,
                },
            ),
            (
                "stop",
                status_with_start(now - Duration::from_secs(1)),
                Action::StopProgram(0),
            ),
            (
                "dequeue",
                status_with_start(now + Duration::from_secs(1)),
                Action::RemovePendingProgram(0),
            ),
            ("navigation", empty_status(), Action::AdvanceProgram(1)),
        ] {
            let mut state = loaded(TWO_PROGRAMS);
            dispatch(
                &mut state,
                Action::SetLevelDb {
                    program: 0,
                    level_db: -6.0,
                },
            );
            assert!(
                !state.programs.source().contains("level_db=-6"),
                "{case}: saved before the {case}: {}",
                state.programs.source()
            );
            dispatch_with_status(&mut state, &status, action);
            assert!(
                state.programs.source().contains("level_db=-6"),
                "{case}: {}",
                state.programs.source()
            );
        }
    }

    #[test]
    fn navigation_with_a_stale_file_moves_without_saving() {
        let (mut state, path) = loaded_from_file("navigation_with_a_stale_file", TWO_PROGRAMS);
        dispatch(
            &mut state,
            Action::SetLevelDb {
                program: 0,
                level_db: -6.0,
            },
        );
        testing::change_on_disk(&path);
        dispatch(&mut state, Action::AdvanceProgram(1));
        assert_eq!(state.active_program_index, 1);
        // The selection shows, not the stale error.
        assert_eq!(current_message(&state), "A:2");
        assert_eq!(state.programs.source(), TWO_PROGRAMS);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), TWO_PROGRAMS);
    }

    #[test]
    fn set_encoder_mode_sets_the_launchkey_encoder_mode() {
        let mut state = test_state();
        let cycle = dispatch(
            &mut state,
            Action::SetEncoderMode(launchkey::EncoderMode::Mixer),
        );
        assert!(
            cycle.ran.iter().any(|effect| matches!(
                effect,
                Effect::SetLaunchkeyEncoderMode(launchkey::EncoderMode::Mixer)
            )),
            "{:?}",
            cycle.ran
        );
    }

    /// A slider move sends exactly one update, addressed by a mark that
    /// names the owning program, even while that program is the installed
    /// keys instrument.
    #[test]
    fn slider_change_sends_one_update_keyed_by_the_owning_program() {
        let mut state = loaded("#{keys, sliders=[\"vol\"]}\nk = fn(note, vel) => (1, 1);");
        state.programs.reach(&[slider_analysis::Reached {
            provider: 0,
            label: "vol".to_string(),
            spec: slider::SliderSpec::new(0.5, 0.0, 1.0, slider::Curve::Linear).unwrap(),
        }]);
        install_keys(&mut state, 0);
        let cycle = dispatch(
            &mut state,
            Action::SetSliderNormalized {
                program: 0,
                slider_index: 0,
                normalized: 0.8,
            },
        );
        let updates: Vec<_> = cycle
            .sliders
            .iter()
            .filter(|event| matches!(event, SliderEvent::UpdateSlider { .. }))
            .collect();
        assert!(
            matches!(
                &updates[..],
                [SliderEvent::UpdateSlider {
                    mark: MarkId::Slider { program: 0, label },
                    ..
                }] if label == "vol"
            ),
            "{updates:?}"
        );
    }

    /// Returns a clock set well past zero and the start of the measures
    /// [`dispatch_at`] reports from it.
    fn measures_from_now() -> Instant {
        MockClock::set_time(Duration::from_secs(60));
        Instant::now()
    }

    /// Where `ToggleProgramPlayback` would stop, playing now layers another
    /// play, once, without stopping the one already sounding.
    #[test]
    fn play_program_now_layers_when_already_active() {
        MockClock::set_time(Duration::from_secs(60));
        let mut state = looping_state();
        let status = status_with_start(Instant::now() - Duration::from_secs(1));
        let cycle = dispatch_with_status(
            &mut state,
            &status,
            Action::PlayProgram {
                program_index: 0,
                launch: Launch::Now,
            },
        );
        assert_eq!(
            cycle.plays(),
            [(WaveformId::Program(0), tracker::Start::NOW, None)],
            "{:?}",
            cycle.described()
        );
        assert!(
            cycle
                .modifications(&WaveformSelector::ProgramVoices(0), &MarkId::Terminator)
                .is_empty(),
            "{:?}",
            cycle.described()
        );
    }

    /// Queuing a program plays it from the next measure, repeating as its
    /// `loop_after_beats` says.
    #[test]
    fn queuing_plays_at_the_next_measure_and_loops_per_the_annotation() {
        for (case, action) in [
            (
                "pending launch",
                Action::PlayProgram {
                    program_index: 0,
                    launch: Launch::Pending,
                },
            ),
            ("pending toggle", Action::ToggleProgramPendingPlayback(0)),
            ("transport play", Action::Transport(Transport::Play)),
        ] {
            let t0 = measures_from_now();
            let mut state = looping_state();
            let cycle = dispatch_at(&mut state, t0, 1.0, action);
            assert_eq!(
                cycle.plays(),
                [(
                    WaveformId::Program(0),
                    tracker::Start::At(t0 + Duration::from_secs(4)),
                    Some(Duration::from_secs(8)),
                )],
                "{case}: {:?}",
                cycle.described()
            );
        }
    }

    #[test]
    fn stop_and_remove_pending_are_no_ops_when_nothing_is_playing() {
        // Their doc comments promise "otherwise, do nothing" — in
        // particular no stale "Stopped program …" status message.
        for action in [Action::StopProgram(0), Action::RemovePendingProgram(0)] {
            let case = format!("{action:?}");
            let mut state = test_state();
            let cycle = dispatch(&mut state, action);
            assert!(cycle.is_quiet(), "{case}: {:?}", cycle.described());
        }
    }

    #[test]
    fn enter_edit_mode_removes_pending_playback() {
        let mut state = test_state();
        let start = Instant::now() + Duration::from_secs(1);
        let cycle =
            dispatch_with_status(&mut state, &status_with_start(start), Action::EnterEditMode);
        assert!(
            matches!(state.mode, Mode::Edit { .. }),
            "expected Edit mode, got {:?}",
            state.mode
        );
        assert_eq!(
            cycle.removals(),
            [(WaveformSelector::ProgramVoices(0), Some(start))]
        );
    }

    #[test]
    fn transport_play_noops_when_already_pending() {
        let t0 = measures_from_now();
        let mut state = test_state();
        let mut status = measures(t0);
        status
            .start_times
            .push((WaveformId::Program(0), t0 + Duration::from_secs(4)));
        set_clock(t0 + Duration::from_secs(1));
        let cycle = dispatch_with_status(&mut state, &status, Action::Transport(Transport::Play));
        assert!(cycle.is_quiet(), "{:?}", cycle.described());
    }

    #[test]
    fn transport_play_queues_a_playing_sequence_despite_its_pending_steps() {
        let t0 = measures_from_now();
        let mut state = sequencer_state();
        // A one-shot pass: its anchor started, and a later step waits.
        let mut status = measures(t0);
        status.start_times.extend([
            (
                WaveformId::Step {
                    program: 0,
                    sixteenth: ANCHOR_SIXTEENTH,
                },
                t0,
            ),
            (
                WaveformId::Step {
                    program: 0,
                    sixteenth: 8,
                },
                t0 + Duration::from_secs(2),
            ),
        ]);
        set_clock(t0 + Duration::from_secs(1));
        let cycle = dispatch_with_status(&mut state, &status, Action::Transport(Transport::Play));
        let anchor = WaveformId::Step {
            program: 0,
            sixteenth: ANCHOR_SIXTEENTH,
        };
        let next_measure = tracker::Start::At(t0 + Duration::from_secs(4));
        assert!(
            cycle
                .plays()
                .iter()
                .any(|(id, start, _)| *id == anchor && *start == next_measure),
            "{:?}",
            cycle.described()
        );
    }

    #[test]
    fn transport_stop_removes_active_program_pending_playback() {
        let mut state = test_state();
        let start = Instant::now() + Duration::from_secs(1);
        let cycle = dispatch_with_status(
            &mut state,
            &status_with_start(start),
            Action::Transport(Transport::Stop),
        );
        assert_eq!(
            cycle.removals(),
            [(WaveformSelector::ProgramVoices(0), Some(start))]
        );
    }

    #[test]
    fn toggle_launch_mode_flips_between_toggle_and_trigger() {
        let mut state = test_state();
        assert_eq!(state.launch_mode, LaunchMode::Toggle);
        dispatch(&mut state, Action::ToggleLaunchMode);
        assert_eq!(state.launch_mode, LaunchMode::Trigger);
        dispatch(&mut state, Action::ToggleLaunchMode);
        assert_eq!(state.launch_mode, LaunchMode::Toggle);
    }

    #[test]
    fn toggle_metronome_turns_the_click_on_and_off() {
        let mut state = test_state();
        assert!(!state.metronome);
        for (on, amplitude, reported) in [(true, 1.0, "on"), (false, 0.0, "off")] {
            let cycle = dispatch(&mut state, Action::ToggleMetronome);
            assert_eq!(state.metronome, on);
            let clicks =
                cycle.modifications(&WaveformSelector::AllBeats, &MarkId::MetronomeAmplitude);
            assert!(
                matches!(&clicks[..], [w] if is_marked_const(w, &MarkId::MetronomeAmplitude, amplitude)),
                "{reported}: {clicks:?}"
            );
            assert!(cycle.showed(reported), "{reported}: {:?}", cycle.shown());
        }
    }

    /// A sequenceable program with steps on beats [1, 2.5], with `on_beats`
    /// stubbed so evaluation succeeds with just the prelude.
    const SEQUENCER_SOURCE: &str = "on_beats = fn(w) => fn(bs) => w;\n\
        #{level_db=0}\n\
        _ = [1, 2.5] | on_beats(1 | fin(time - 1));\n";

    /// Returns a state whose program 0 is [`SEQUENCER_SOURCE`]'s sequence,
    /// evaluated.
    fn sequencer_state() -> AppState {
        loaded(SEQUENCER_SOURCE)
    }

    /// A status with program 0's anchor step starting at `start` (before
    /// `now` = active, after `now` = pending).
    fn status_with_anchor(start: Instant) -> tracker::Status<WaveformId> {
        let mut status = empty_status();
        status.start_times.push((
            WaveformId::Step {
                program: 0,
                sixteenth: ANCHOR_SIXTEENTH,
            },
            start,
        ));
        status
    }

    /// Returns the step id of program 0 at `sixteenth`.
    fn step(sixteenth: u8) -> WaveformId {
        WaveformId::Step {
            program: 0,
            sixteenth,
        }
    }

    #[test]
    fn toggling_a_step_edits_the_text_saves_and_says_so() {
        for (case, source, sixteenth, toggled, message) in [
            (
                "on",
                SEQUENCER_SOURCE,
                8,
                "[1, 2.5, 3] | on_beats(1 | fin(time - 1))",
                "beat 3 on",
            ),
            (
                "off, with the off-grid steps in its window",
                "on_beats = fn(w) => fn(bs) => w;\n\
                 #{level_db=0}\n\
                 _ = [1, 2.1, 2.2, 3] | on_beats(1 | fin(time - 1));\n",
                4,
                "[1, 3] | on_beats(1 | fin(time - 1))",
                "beat 2 off",
            ),
        ] {
            let mut state = loaded(source);
            let cycle = dispatch(&mut state, Action::ToggleSequencerStep { sixteenth });
            assert_eq!(state.active_program().text(), toggled, "{case}");
            assert!(
                state.programs.source().contains(toggled),
                "{case}: {}",
                state.programs.source()
            );
            assert!(cycle.showed(message), "{case}: {:?}", cycle.shown());
            // Nothing plays, so nothing changes in the tracker.
            assert!(cycle.commands.is_empty(), "{case}: {:?}", cycle.described());
        }
    }

    #[test]
    fn undo_and_redo_of_a_step_restore_the_text_save_and_say_so() {
        let mut state = sequencer_state();
        let original = state.active_program().text().to_string();
        dispatch(&mut state, Action::ToggleSequencerStep { sixteenth: 8 });
        let toggled = state.active_program().text().to_string();
        for (action, verb, expected) in [
            (Action::Undo, "Undid", &original),
            (Action::Redo, "Redid", &toggled),
        ] {
            let cycle = dispatch(&mut state, action);
            assert_eq!(state.active_program().text(), expected, "{verb}");
            assert!(
                state.programs.source().contains(expected.as_str()),
                "{verb}: {}",
                state.programs.source()
            );
            assert!(cycle.showed(verb), "{verb}: {:?}", cycle.shown());
        }
    }

    #[test]
    fn toggling_a_step_of_a_playing_sequence_updates_the_playing_steps() {
        let failing = "on_beats = fn(w) => fn(bs) => w;\n\
            #{level_db=0}\n\
            _ = [1, 2.5] | on_beats(time | fin(\"a\"));\n";
        for (case, source, queued, sixteenth, scheduled, removed) in [
            ("on", SEQUENCER_SOURCE, false, 4, true, false),
            ("on, queued", SEQUENCER_SOURCE, true, 4, true, false),
            ("off", SEQUENCER_SOURCE, false, 0, false, true),
            ("off, failing evaluation", failing, false, 0, false, true),
        ] {
            let now = measures_from_now();
            let mut state = loaded(source);
            // A playing anchor started half a second ago, so step 4 (beat 2)
            // is still ahead in this cycle.
            let anchor = if queued {
                now + Duration::from_secs(1)
            } else {
                now - Duration::from_millis(500)
            };
            let cycle = dispatch_with_status(
                &mut state,
                &status_with_anchor(anchor),
                Action::ToggleSequencerStep { sixteenth },
            );
            let id = step(sixteenth);
            assert_eq!(
                cycle.plays().iter().any(|(played, _, _)| *played == id),
                scheduled,
                "{case}: {:?}",
                cycle.described()
            );
            assert_eq!(
                cycle
                    .removals()
                    .contains(&(WaveformSelector::Only(id), None)),
                removed,
                "{case}: {:?}",
                cycle.described()
            );
        }
    }

    #[test]
    fn undo_and_redo_of_a_step_update_the_playing_steps_and_their_marks() {
        let now = measures_from_now();
        let mut state = sequencer_state();
        dispatch(
            &mut state,
            Action::PlayProgram {
                program_index: 0,
                launch: Launch::Now,
            },
        );
        // Step 4 (beat 2) is still ahead in the cycle this anchor started.
        let status = status_with_anchor(now - Duration::from_millis(500));
        dispatch_with_status(
            &mut state,
            &status,
            Action::ToggleSequencerStep { sixteenth: 4 },
        );
        for (action, playing) in [(Action::Undo, false), (Action::Redo, true)] {
            let case = if playing { "redo" } else { "undo" };
            let cycle = dispatch_with_status(&mut state, &status, action);
            assert_eq!(
                cycle.plays().iter().any(|(id, _, _)| *id == step(4)),
                playing,
                "{case}: {:?}",
                cycle.described()
            );
            assert_eq!(
                cycle
                    .removals()
                    .contains(&(WaveformSelector::Only(step(4)), None)),
                !playing,
                "{case}: {:?}",
                cycle.described()
            );
            let text = state.active_program().text();
            assert_eq!(
                state.waveform_marks.contains_key(&step(4)),
                playing,
                "{case}"
            );
            assert_eq!(
                state.waveform_marks.get(&step(0)).map(|lit| &*lit.text),
                Some(text),
                "{case}: step 0 lights the current text"
            );
        }
    }

    #[test]
    fn toggling_a_step_of_a_program_that_is_not_a_sequence_says_so() {
        let mut state = test_state();
        let text_before = state.active_program().text().to_string();
        let cycle = dispatch(&mut state, Action::ToggleSequencerStep { sixteenth: 0 });
        assert_eq!(state.active_program().text(), text_before);
        assert!(cycle.commands.is_empty(), "{:?}", cycle.described());
        assert!(
            matches!(&cycle.shown()[..], [m] if m.contains("not sequenceable")),
            "{:?}",
            cycle.shown()
        );
    }

    #[test]
    fn change_sequencer_page_clamps_and_reports() {
        let mut state = sequencer_state();
        // Already at the first page: down stays put.
        dispatch(&mut state, Action::ChangeSequencerPage(-1));
        assert_eq!(state.sequencer_page, 0);

        let cycle = dispatch(&mut state, Action::ChangeSequencerPage(1));
        assert_eq!(state.sequencer_page, 1);
        assert!(cycle.showed("beats 5–8"), "{:?}", cycle.shown());

        state.sequencer_page = sequencer::MAX_PAGE;
        dispatch(&mut state, Action::ChangeSequencerPage(1));
        assert_eq!(state.sequencer_page, sequencer::MAX_PAGE);
    }

    #[test]
    fn toggle_on_a_later_page_edits_later_steps() {
        let mut state = sequencer_state();
        // Sixteenth 16 is beat 5, the first pad of page 1.
        dispatch(&mut state, Action::ToggleSequencerStep { sixteenth: 16 });
        assert_eq!(
            state.active_program().text(),
            "[1, 2.5, 5] | on_beats(1 | fin(time - 1))"
        );
    }

    #[test]
    fn pad_mode_cycles_through_three_sub_modes() {
        let mut state = sequencer_state();
        assert_eq!(state.daw_pad_mode, DawPadMode::ClipLauncher);
        let cycle = || Action::PadModeChanged {
            previous: launchkey::PadMode::DAW,
            current: launchkey::PadMode::DAW,
        };
        dispatch(&mut state, cycle());
        assert_eq!(state.daw_pad_mode, DawPadMode::KeysInstaller);
        dispatch(&mut state, cycle());
        assert_eq!(state.daw_pad_mode, DawPadMode::Sequencer);
        dispatch(&mut state, cycle());
        assert_eq!(state.daw_pad_mode, DawPadMode::ClipLauncher);
    }

    #[test]
    fn editing_actions_refuse_while_the_file_is_stale() {
        for (case, setup, action) in [
            ("enter edit mode", None, Action::EnterEditMode),
            (
                "toggle a step",
                None,
                Action::ToggleSequencerStep { sixteenth: 0 },
            ),
            (
                "undo",
                Some(Action::ToggleSequencerStep { sixteenth: 8 }),
                Action::Undo,
            ),
        ] {
            let (mut state, path) = loaded_from_file(
                &format!("stale_{}", case.replace(' ', "_")),
                SEQUENCER_SOURCE,
            );
            if let Some(setup) = setup {
                dispatch(&mut state, setup);
            }
            testing::change_on_disk(&path);
            let text_before = state.active_program().text().to_string();
            let cycle = dispatch(&mut state, action);
            assert_eq!(state.active_program().text(), text_before, "{case}");
            assert!(matches!(state.mode, Mode::Select), "{case}");
            assert!(
                cycle.showed("changed on disk"),
                "{case}: {:?}",
                cycle.shown()
            );
        }
    }

    #[test]
    fn reload_stops_everything_and_swaps_in_the_file_once_it_loads() {
        let (mut state, path) = loaded_from_file(
            "reload",
            "#{level_db=0}\ntone = 1 | fin(time - 1);\n\
             #{keys, level_db=0}\nk = fn(note, vel) => (0, 0);\n",
        );
        install_keys(&mut state, 1);
        // The reload picks up an external rename, and a slider the old file
        // did not have.
        fs::write(
            &path,
            "#{level_db=0, sliders=[\"gain:0.25\"]}\n\
             renamed = slider(\"gain\", 0.5) | fin(time - 1);\n",
        )
        .unwrap();
        let status = empty_status();
        let (mut runner, channels) =
            dispatch_unanswered(&mut state, &status, PathBuf::new(), Action::ReloadSource);

        // Nothing changes until the set is built.
        assert!(channels.commands.try_recv().is_err());
        assert!(state.keys.is_some());
        assert_eq!(state.programs.display_name(0), "A:1 (tone)");
        assert_eq!(current_message(&state), PROCESSING_MESSAGE);

        let cycle = answer(&mut runner, &channels, &mut state, &status);
        fs::remove_file(&path).ok();
        assert!(
            matches!(
                &cycle.commands[..2],
                [
                    tracker::Command::Modify {
                        selector: WaveformSelector::AllVoices,
                        mark_id: MarkId::Terminator,
                        ..
                    },
                    tracker::Command::RemovePending {
                        selector: WaveformSelector::AllVoices,
                        after: None,
                    },
                ]
            ),
            "expected a stop of all voices first: {:?}",
            cycle.described()
        );
        // The slot a baseline names may now hold a different binding, so the
        // worker is re-seeded from the set that just loaded.
        let gain = MarkId::Slider {
            program: 0,
            label: "gain".to_string(),
        };
        assert!(
            cycle.sliders.iter().any(|event| matches!(
                event,
                SliderEvent::SetBaselines(baselines)
                    if *baselines == HashMap::from([(gain.clone(), 0.25)])
            )),
            "{:?}",
            cycle.sliders
        );
        assert!(state.keys.is_none());
        assert_eq!(state.programs.display_name(0), "A:1 (renamed)");
        assert!(state.programs.programs()[0].waveform().is_some());
        assert!(
            current_message(&state).starts_with("Reloaded"),
            "{}",
            current_message(&state)
        );
    }

    /// A reload whose file is gone names the file and leaves the programs and
    /// playback as they were.
    #[test]
    fn reload_of_a_missing_file_leaves_everything_untouched() {
        let (mut state, path) = loaded_from_file("reload_missing", TWO_PROGRAMS);
        fs::remove_file(&path).unwrap();
        let cycle = dispatch(&mut state, Action::ReloadSource);
        assert!(cycle.commands.is_empty(), "{:?}", cycle.described());
        assert_eq!(state.programs.display_name(0), "A:1 (kick)");
        assert!(
            current_message(&state).contains(&*path.to_string_lossy()),
            "{}",
            current_message(&state)
        );
    }

    /// A load reports the warnings of programs that evaluate: in the terminal
    /// at startup, and on the status line too after a reload.
    #[test]
    fn a_load_reports_the_warnings_of_programs_that_evaluate() {
        // The saved value is outside the slider's range, so it starts clamped.
        let source = "#{level_db=0, sliders=[\"gain:5\"]}\n\
                      tone = slider(\"gain\", 0.5) | fin(time - 1);\n";
        let (mut state, path) = loaded_from_file("load_warnings", source);
        assert_eq!(current_message(&state), "");
        let echoed: Vec<String> = state
            .messages
            .take_unechoed()
            .into_iter()
            .map(|message| message.text)
            .collect();
        assert!(
            echoed
                .iter()
                .any(|text| text.starts_with("A:1 (tone)") && text.contains("\"gain\"")),
            "{:?}",
            echoed
        );

        dispatch(&mut state, Action::ReloadSource);
        fs::remove_file(&path).ok();
        let current = state.messages.current().expect("a reload posts a message");
        assert_eq!(current.severity, Severity::Warning);
        assert!(
            current.text.starts_with("Reloaded") && current.text.contains("A:1 (tone)"),
            "{}",
            current.text
        );
    }

    #[test]
    fn reload_is_ignored_while_editing() {
        let (mut state, path) = loaded_from_file("reload_editing", SEQUENCER_SOURCE);
        dispatch(&mut state, Action::EnterEditMode);
        fs::write(&path, "#{level_db=0}\nrenamed = 1 | fin(time - 1);\n").unwrap();
        let cycle = dispatch(&mut state, Action::ReloadSource);
        fs::remove_file(&path).ok();
        assert!(cycle.is_quiet(), "{:?}", cycle.described());
        assert!(matches!(state.mode, Mode::Edit { .. }));
        assert_eq!(state.programs.source(), SEQUENCER_SOURCE);
    }

    /// Dispatches `action` into `runner`, while the tracker reports `status`,
    /// without answering the evaluations it starts, and returns what `runner`
    /// did since it was last asked.
    fn dispatch_into(
        runner: &mut EffectRunner,
        channels: &Channels,
        state: &mut AppState,
        status: &tracker::Status<WaveformId>,
        action: Action,
    ) -> Cycle {
        let mut world = World {
            launchkey: None,
            status,
        };
        runner.dispatch(state, &mut world, vec![action]);
        Cycle::take(runner, channels)
    }

    /// Two evaluated waveform programs, `a` in slot 1 and `b` in slot 2.
    const TWO_WAVEFORMS: &str = "#{level_db=0}\na = 1 | fin(time - 1);\n\
        #{level_db=0}\nb = 0.5 | fin(time - 1);\n";

    /// Returns [`TWO_WAVEFORMS`] loaded, editing slot 1.
    fn editing_state() -> AppState {
        editing_state_of(TWO_WAVEFORMS, 0)
    }

    /// Returns `source` loaded, editing the program at `index`.
    #[track_caller]
    fn editing_state_of(source: &str, index: usize) -> AppState {
        let mut state = loaded(source);
        dispatch(&mut state, Action::SelectProgram(index));
        dispatch(&mut state, Action::EnterEditMode);
        assert!(matches!(state.mode, Mode::Edit { .. }), "should edit");
        state
    }

    /// Returns the Edit-mode cursor of `state`, or `None` outside Edit mode.
    fn edit_cursor(state: &AppState) -> Option<usize> {
        match state.mode {
            Mode::Edit {
                cursor_position, ..
            } => Some(cursor_position),
            _ => None,
        }
    }

    #[test]
    fn owned_program_cannot_start_or_queue_while_editing() {
        for (case, action) in [
            (
                "play pending",
                Action::PlayProgram {
                    program_index: 0,
                    launch: Launch::Pending,
                },
            ),
            (
                "play now",
                Action::PlayProgram {
                    program_index: 0,
                    launch: Launch::Now,
                },
            ),
            ("transport play", Action::Transport(Transport::Play)),
            ("toggle", Action::ToggleProgramPlayback(0)),
            ("pending toggle", Action::ToggleProgramPendingPlayback(0)),
        ] {
            let t0 = measures_from_now();
            let mut state = editing_state();
            let cycle = dispatch_at(&mut state, t0, 1.0, action);
            assert!(cycle.is_quiet(), "{case}: {:?}", cycle.described());
        }
    }

    #[test]
    fn owned_program_can_stop_and_dequeue_while_editing() {
        let now = measures_from_now();
        let active = status_with_start(now - Duration::from_millis(100));
        for (case, action) in [
            ("stop", Action::StopProgram(0)),
            ("toggle", Action::ToggleProgramPlayback(0)),
        ] {
            let mut state = editing_state();
            let cycle = dispatch_with_status(&mut state, &active, action);
            assert_eq!(
                cycle
                    .modifications(&WaveformSelector::ProgramVoices(0), &MarkId::Terminator)
                    .len(),
                1,
                "{case}: {:?}",
                cycle.described()
            );
            assert!(
                cycle
                    .removals()
                    .contains(&(WaveformSelector::ProgramVoices(0), None)),
                "{case}: {:?}",
                cycle.described()
            );
        }
        let start = now + Duration::from_millis(100);
        let pending = status_with_start(start);
        for (case, action) in [
            ("remove pending", Action::RemovePendingProgram(0)),
            ("transport stop", Action::Transport(Transport::Stop)),
            ("pending toggle", Action::ToggleProgramPendingPlayback(0)),
        ] {
            let mut state = editing_state();
            let cycle = dispatch_with_status(&mut state, &pending, action);
            assert_eq!(
                cycle.removals(),
                [(WaveformSelector::ProgramVoices(0), Some(start))],
                "{case}: {:?}",
                cycle.described()
            );
        }
    }

    #[test]
    fn other_programs_play_while_editing() {
        for (case, action) in [
            (
                "play pending",
                Action::PlayProgram {
                    program_index: 1,
                    launch: Launch::Pending,
                },
            ),
            (
                "play now",
                Action::PlayProgram {
                    program_index: 1,
                    launch: Launch::Now,
                },
            ),
            ("toggle", Action::ToggleProgramPlayback(1)),
        ] {
            let t0 = measures_from_now();
            let mut state = editing_state();
            let cycle = dispatch_at(&mut state, t0, 1.0, action);
            assert!(
                cycle
                    .plays()
                    .iter()
                    .any(|(id, _, _)| *id == WaveformId::Program(1)),
                "{case}: {:?}",
                cycle.described()
            );
        }
    }

    #[test]
    fn owned_program_text_and_keys_are_refused_while_editing() {
        let source = format!("{KEYS_SOURCE}#{{keys, level_db=0}}\nj = fn(note, vel) => (0, 0);\n");
        let mut state = editing_state_of(&source, 1);
        dispatch(&mut state, Action::MoveCursorToStart);
        let text_before = state.active_program().text().to_string();
        for (case, action) in [
            ("enter edit mode", Action::EnterEditMode),
            (
                "toggle a step",
                Action::ToggleSequencerStep { sixteenth: 0 },
            ),
            ("install keys", Action::ToggleInstalledKeys(1)),
        ] {
            let cycle = dispatch(&mut state, action);
            assert!(cycle.is_quiet(), "{case}: {:?}", cycle.shown());
            assert_eq!(state.active_program().text(), text_before, "{case}");
            assert_eq!(edit_cursor(&state), Some(0), "{case}");
            assert!(state.keys.is_none(), "{case}");
        }

        // Another program's keys install.
        dispatch(&mut state, Action::ToggleInstalledKeys(2));
        assert_eq!(state.keys.as_ref().map(|keys| keys.id), Some(2));
    }

    #[test]
    fn owned_program_keys_can_be_uninstalled_while_editing() {
        let mut state = loaded(KEYS_SOURCE);
        install_keys(&mut state, 1);
        dispatch(&mut state, Action::SelectProgram(1));
        dispatch(&mut state, Action::EnterEditMode);
        let cycle = dispatch(&mut state, Action::ToggleInstalledKeys(1));
        assert!(state.keys.is_none());
        assert!(cycle.showed("Uninstalled keys"), "{:?}", cycle.shown());
    }

    #[test]
    fn leaving_edit_mode_waits_for_the_result_then_applies_it() {
        let t0 = measures_from_now();
        let mut state = editing_state_of(&format!("#{{loop_after_beats=8}}\na = {PLAYS};\n"), 0);
        set_clock(t0 + Duration::from_secs(1));
        let status = measures(t0);
        let (mut runner, channels) = dispatch_unanswered(
            &mut state,
            &status,
            PathBuf::new(),
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: Some(Launch::Pending),
            },
        );
        assert!(matches!(state.mode, Mode::Edit { .. }));
        assert_eq!(current_message(&state), PROCESSING_MESSAGE);
        assert!(channels.commands.try_recv().is_err());

        let cycle = answer(&mut runner, &channels, &mut state, &status);
        assert!(matches!(state.mode, Mode::Select));
        assert!(
            current_message(&state).contains("every 8 beats"),
            "{}",
            current_message(&state)
        );
        assert_eq!(
            cycle.plays(),
            [(
                WaveformId::Program(0),
                tracker::Start::At(t0 + Duration::from_secs(4)),
                Some(Duration::from_secs(8))
            )],
            "{:?}",
            cycle.described()
        );
    }

    /// Clearing a program's text and leaving Edit mode deletes the program
    /// from the file and returns to Select mode.
    #[test]
    fn leaving_edit_mode_with_cleared_text_deletes_the_program() {
        let mut state = editing_state_of(TWO_PROGRAMS, 0);
        dispatch(&mut state, Action::MoveCursorToStart);
        dispatch(&mut state, Action::DeleteToEndOfLine);
        dispatch(
            &mut state,
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: None,
            },
        );
        assert!(matches!(state.mode, Mode::Select));
        assert!(state.active_program().is_empty());
        assert!(
            !state.programs.source().contains("kick"),
            "{}",
            state.programs.source()
        );
    }

    #[test]
    fn edit_keys_are_dropped_while_the_result_is_pending() {
        let mut state = editing_state_of(KEYS_SOURCE, 0);
        dispatch(&mut state, Action::MoveCursorToStart);
        dispatch(&mut state, Action::InsertText("0 + ".to_string()));
        let status = empty_status();
        let (mut runner, channels) = dispatch_unanswered(
            &mut state,
            &status,
            PathBuf::new(),
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: None,
            },
        );
        Cycle::take(&mut runner, &channels);
        let text_before = state.active_program().text().to_string();
        let cursor_before = edit_cursor(&state);
        assert!(cursor_before.is_some());
        for action in [
            Action::InsertText("x".to_string()),
            Action::DeleteCharBeforeCursor,
            Action::DeleteCharAfterCursor,
            Action::DeleteWordBeforeCursor,
            Action::DeleteWordAfterCursor,
            Action::DeleteToEndOfLine,
            Action::MoveCursorBy(-1),
            Action::MoveCursorToStart,
            Action::MoveCursorToEnd,
            Action::MoveCursorToPreviousWord,
            Action::MoveCursorToNextWord,
            Action::Complete,
            Action::Undo,
            Action::Redo,
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: Some(Launch::Now),
            },
        ] {
            let case = format!("{action:?}");
            let cycle = dispatch_into(&mut runner, &channels, &mut state, &status, action);
            assert!(cycle.is_quiet(), "{case}: {:?}", cycle.shown());
            assert_eq!(state.active_program().text(), text_before, "{case}");
            assert_eq!(edit_cursor(&state), cursor_before, "{case}");
        }

        // Reading a type, and pads for other programs, still work.
        let cycle = dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::ShowType,
        );
        assert_eq!(cycle.shown().len(), 1, "{:?}", cycle.shown());
        dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::ToggleInstalledKeys(1),
        );
        assert_eq!(state.keys.as_ref().map(|keys| keys.id), Some(1));

        // Once the result is in, nothing plays, and editing resumes.
        let cycle = answer(&mut runner, &channels, &mut state, &status);
        assert!(cycle.plays().is_empty(), "{:?}", cycle.described());
        dispatch(&mut state, Action::EnterEditMode);
        dispatch(&mut state, Action::InsertText("x".to_string()));
        assert!(
            state.active_program().text().contains('x'),
            "{}",
            state.active_program().text()
        );
    }

    /// Saving trims the text's trailing whitespace, so the cursor that ended it
    /// would point past the end of the saved text.
    #[test]
    fn show_type_reads_the_saved_text_while_the_result_is_pending() {
        let mut state = editing_state();
        dispatch(&mut state, Action::MoveCursorToEnd);
        dispatch(&mut state, Action::InsertText("  ".to_string()));
        let status = empty_status();
        let (mut runner, channels) = dispatch_unanswered(
            &mut state,
            &status,
            PathBuf::new(),
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: None,
            },
        );
        Cycle::take(&mut runner, &channels);
        let cycle = dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::ShowType,
        );
        assert_eq!(cycle.shown().len(), 1, "{:?}", cycle.shown());
    }

    /// Saving drops the text's trailing whitespace and semicolons, so the
    /// cursor that followed them would point past the end of the saved text.
    #[test]
    fn editing_resumes_on_the_saved_text_after_a_failed_evaluation() {
        for (case, typed) in [("whitespace", " + nope  "), ("semicolons", " + nope;;")] {
            let mut state = editing_state();
            dispatch(&mut state, Action::MoveCursorToEnd);
            dispatch(&mut state, Action::InsertText(typed.to_string()));
            let mode_on_failure = state.mode.clone();
            dispatch(
                &mut state,
                Action::EvaluateAndLeaveEditMode {
                    mode_on_failure,
                    play: None,
                },
            );
            assert!(matches!(state.mode, Mode::Edit { .. }), "{case}");
            dispatch(&mut state, Action::ShowType);
            dispatch(&mut state, Action::InsertText("1".to_string()));
            assert_eq!(
                state.active_program().text(),
                "1 | fin(time - 1) + nope1",
                "{case}"
            );
        }
    }

    #[test]
    fn entering_edit_mode_is_refused_while_the_result_is_pending() {
        let mut state = loaded(&format!(
            "#{{level_db=0}}\na = {PLAYS};\n{}",
            SEQUENCER_SOURCE
        ));
        dispatch(&mut state, Action::SelectProgram(1));
        let status = empty_status();
        let (mut runner, channels) = dispatch_unanswered(
            &mut state,
            &status,
            PathBuf::new(),
            Action::ToggleSequencerStep { sixteenth: 8 },
        );
        Cycle::take(&mut runner, &channels);
        let cycle = dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::EnterEditMode,
        );
        assert!(
            cycle
                .ran
                .iter()
                .any(|e| matches!(e, Effect::ShowProcessing)),
            "{:?}",
            cycle.shown()
        );
        assert!(matches!(state.mode, Mode::Select));

        // A result pending for another program doesn't hold this one.
        dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::SelectProgram(0),
        );
        dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::EnterEditMode,
        );
        assert!(matches!(state.mode, Mode::Edit { .. }));
    }

    /// The actions that change the source are refused while a program set
    /// loads, and playback is not.
    #[test]
    fn source_changes_are_refused_while_a_set_loads() {
        let source = format!("#{{level_db=0}}\n_ = {PLAYS};\n");
        let (mut state, path) = loaded_from_file("set_loads", &source);
        let status = empty_status();
        let (mut runner, channels) = testing::runner_with_jobs(60, PathBuf::new());
        runner.load(&mut state, source.clone(), false, None);
        for action in [
            Action::EnterEditMode,
            Action::ToggleSequencerStep { sixteenth: 0 },
            Action::Transport(Transport::Record),
            Action::Undo,
            Action::Redo,
            Action::ToggleKeysAnnotation(0),
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: 1,
            },
            Action::ReloadSource,
        ] {
            let case = format!("{action:?}");
            let cycle = dispatch_into(&mut runner, &channels, &mut state, &status, action);
            assert!(
                cycle
                    .ran
                    .iter()
                    .any(|e| matches!(e, Effect::ShowProcessing)),
                "{case}: {:?}",
                cycle.shown()
            );
            assert!(cycle.commands.is_empty(), "{case}: {:?}", cycle.described());
            assert_eq!(state.programs.source(), source, "{case}");
        }
        assert!(matches!(state.mode, Mode::Select));

        let cycle = dispatch_into(
            &mut runner,
            &channels,
            &mut state,
            &status,
            Action::PlayProgram {
                program_index: 0,
                launch: Launch::Now,
            },
        );
        assert!(
            cycle
                .plays()
                .iter()
                .any(|(id, _, _)| *id == WaveformId::Program(0)),
            "{:?}",
            cycle.described()
        );

        // Once the set is in, the same actions go through.
        answer(&mut runner, &channels, &mut state, &status);
        fs::write(&path, "#{level_db=0}\nrenamed = 1 | fin(time - 1);\n").unwrap();
        dispatch(&mut state, Action::ReloadSource);
        fs::remove_file(&path).ok();
        assert_eq!(state.programs.display_name(0), "A:1 (renamed)");
    }

    /// A file whose slot 1 (`kb`) is a named keys program at -6 dB, followed by
    /// a stand-in for the phrase helper that plays one second whatever the
    /// notes, and a waveform program in slot 2; slot 3 is empty.
    const RECORD_SOURCE: &str = "#{keys, level_db=-6}\nkb = fn(k, v) => (0, 0);\n\
        as_midi_phrase = fn(inst) => fn(notes) => 1 | fin(time - 1);\n\
        #{level_db=0}\n_ = 1 | fin(time - 1);\n";

    /// Returns a Select-mode state over `source`, evaluated, with the keys
    /// program at `keys` installed and `active` as the active program.
    fn keys_state(source: &str, keys: usize, active: usize) -> AppState {
        let mut state = loaded(source);
        install_keys(&mut state, keys);
        dispatch(&mut state, Action::SelectProgram(active));
        state
    }

    /// Returns a Select-mode state over `source`, evaluated, with slot 1
    /// installed as the keys instrument and `active` as the active program.
    fn record_state(source: &str, active: usize) -> AppState {
        keys_state(source, 0, active)
    }

    /// Returns the take's phase; panics outside Record mode.
    fn take_phase(state: &AppState) -> Phase {
        let Mode::Record { take, .. } = &state.mode else {
            panic!("expected Record mode, got {:?}", state.mode);
        };
        take.phase()
    }

    fn record() -> Action {
        Action::Transport(Transport::Record)
    }

    fn note_on(t0: Instant, seconds: f64) -> Action {
        Action::NoteOn {
            key: 60,
            velocity: 127,
            stamp: t0 + Duration::from_secs_f64(seconds),
        }
    }

    fn note_off(t0: Instant, seconds: f64) -> Action {
        Action::NoteOff {
            key: 60,
            stamp: t0 + Duration::from_secs_f64(seconds),
        }
    }

    #[test]
    fn toggle_scope_view_flips_the_view_and_says_so() {
        let t0 = measures_from_now();
        let mut recording = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut recording, t0, 1.0, record());
        assert!(matches!(recording.mode, Mode::Record { .. }));
        for (case, mut state) in [
            ("select", test_state()),
            ("edit", editing_state()),
            ("record", recording),
        ] {
            assert_eq!(state.scope_view, scope::ScopeView::Snapshot, "{case}");
            let cycle = dispatch(&mut state, Action::ToggleScopeView);
            assert_eq!(state.scope_view, scope::ScopeView::Scan, "{case}");
            assert!(cycle.showed("Scan"), "{case}: {:?}", cycle.shown());
            let cycle = dispatch(&mut state, Action::ToggleScopeView);
            assert_eq!(state.scope_view, scope::ScopeView::Snapshot, "{case}");
            assert!(cycle.showed("Snapshot"), "{case}: {:?}", cycle.shown());
        }
    }

    #[test]
    fn owned_program_stays_active() {
        let t0 = measures_from_now();
        let mut recording = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut recording, t0, 1.0, record());
        for (case, mut state, owned) in [("edit", editing_state(), 0), ("record", recording, 1)] {
            for action in [
                Action::SelectProgram(2),
                Action::AdvanceProgram(1),
                Action::EnterEditMode,
                Action::PlayProgram {
                    program_index: owned,
                    launch: Launch::Now,
                },
            ] {
                let cycle = dispatch_at(&mut state, t0, 2.0, action);
                assert!(cycle.is_quiet(), "{case}: {:?}", cycle.described());
                assert_eq!(state.active_program_index, owned, "{case}");
            }
        }
    }

    #[test]
    fn undo_during_a_take_is_a_no_op() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch(&mut state, Action::EnterEditMode);
        dispatch(&mut state, Action::MoveCursorToStart);
        dispatch(&mut state, Action::InsertText("0 + ".to_string()));
        dispatch(
            &mut state,
            Action::EvaluateAndLeaveEditMode {
                mode_on_failure: Mode::Select,
                play: None,
            },
        );
        let text = state.active_program().text().to_string();
        dispatch_at(&mut state, t0, 1.0, record());
        assert!(matches!(state.mode, Mode::Record { .. }));
        let cycle = dispatch_at(&mut state, t0, 1.5, Action::Undo);
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert_eq!(state.active_program().text(), text);
    }

    #[test]
    fn record_refuses_with_the_failing_precondition() {
        let t0 = measures_from_now();
        let cases = [
            // The keys program itself is active.
            (RECORD_SOURCE, 0, 0, "Can't record into the keys program"),
            // The keys program is bound to `_`.
            (
                "#{keys}\n_ = fn(k, v) => (0, 0);\n#{level_db=0}\n_ = 1;\n",
                0,
                1,
                "Keys program has no name",
            ),
            // A later binding shadows `kb` before slot 2.
            (
                "#{keys}\nkb = fn(k, v) => (0, 0);\nkb = 2;\nas_midi_phrase = 0;\n\
                 #{level_db=0}\n_ = 1;\n",
                0,
                1,
                "kb isn't in scope at A:2",
            ),
            // The keys program comes after the slot.
            (
                "as_midi_phrase = 0;\n#{level_db=0}\n_ = 1;\n#{keys}\n\
                 kb = fn(k, v) => (0, 0);\n",
                1,
                0,
                "kb isn't in scope at A:1",
            ),
            // The helper isn't bound.
            (
                "#{keys}\nkb = fn(k, v) => (0, 0);\n#{level_db=0}\n_ = 1;\n",
                0,
                1,
                "as_midi_phrase not in scope",
            ),
        ];
        for (source, keys, active, expected) in cases {
            let mut state = keys_state(source, keys, active);
            let cycle = dispatch_at(&mut state, t0, 1.0, record());
            assert!(cycle.showed(expected), "{expected}: {:?}", cycle.shown());
            assert!(matches!(state.mode, Mode::Select), "{expected}");
        }

        let mut state = loaded(RECORD_SOURCE);
        dispatch(&mut state, Action::SelectProgram(1));
        let cycle = dispatch_at(&mut state, t0, 1.0, record());
        assert!(
            cycle.showed("No keys instrument installed"),
            "{:?}",
            cycle.shown()
        );
        assert!(matches!(state.mode, Mode::Select));

        let (mut state, path) = loaded_from_file("record_stale", RECORD_SOURCE);
        install_keys(&mut state, 0);
        dispatch(&mut state, Action::SelectProgram(1));
        testing::change_on_disk(&path);
        let cycle = dispatch_at(&mut state, t0, 1.0, record());
        fs::remove_file(&path).ok();
        assert!(cycle.showed("changed on disk"), "{:?}", cycle.shown());
        assert!(matches!(state.mode, Mode::Select));
    }

    #[test]
    fn record_outside_select_mode_is_silent() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch(&mut state, Action::EnterKeysMode);
        assert!(matches!(state.mode, Mode::Keys));
        let cycle = dispatch_at(&mut state, t0, 1.0, record());
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert!(matches!(state.mode, Mode::Keys));
    }

    #[test]
    fn record_arms_until_the_next_boundary_and_removes_pending_playback() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        let mut status = measures(t0);
        status
            .start_times
            .push((WaveformId::Program(1), t0 + Duration::from_secs(4)));
        set_clock(t0 + Duration::from_secs(1));
        let cycle = dispatch_with_status(&mut state, &status, record());
        assert_eq!(take_phase(&state), Phase::Armed);
        assert!(
            cycle
                .removals()
                .iter()
                .any(|(selector, _)| *selector == WaveformSelector::ProgramVoices(1)),
            "{:?}",
            cycle.described()
        );
        assert!(
            cycle.showed("Armed: recording kb into A:2"),
            "{:?}",
            cycle.shown()
        );
        assert!(!state.take_tick_due(t0 + Duration::from_secs_f64(3.9)));
        assert!(state.take_tick_due(t0 + Duration::from_secs(4)));

        let cycle = dispatch_at(&mut state, t0, 4.0, Action::TakeTick);
        assert_eq!(take_phase(&state), Phase::Recording);
        assert!(cycle.showed("Recording kb into A:2"), "{:?}", cycle.shown());
        assert!(!state.take_tick_due(t0 + Duration::from_secs(100)));
    }

    #[test]
    fn record_just_after_a_boundary_records_from_it() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        let cycle = dispatch_at(&mut state, t0, 4.05, record());
        assert_eq!(take_phase(&state), Phase::Recording);
        assert!(cycle.showed("Recording kb into A:2"), "{:?}", cycle.shown());
    }

    #[test]
    fn take_is_written_at_the_close() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        let before = state.active_program().text().to_string();
        dispatch_at(&mut state, t0, 1.0, record());
        dispatch_at(&mut state, t0, 4.0, Action::TakeTick);
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        dispatch_at(&mut state, t0, 5.0, note_off(t0, 5.0));
        dispatch_at(&mut state, t0, 5.5, note_on(t0, 5.5));
        dispatch_at(&mut state, t0, 5.75, note_off(t0, 5.75));
        let cycle = dispatch_at(&mut state, t0, 6.0, record());
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert_eq!(take_phase(&state), Phase::Finishing(Finish::Silent));
        // The take closes one margin before the end boundary at 8 s.
        assert!(!state.take_tick_due(t0 + Duration::from_secs_f64(7.85)));
        assert!(state.take_tick_due(t0 + Duration::from_secs_f64(7.875)));

        let cycle = dispatch_at(&mut state, t0, 7.875, Action::TakeTick);
        assert!(matches!(state.mode, Mode::Select));
        let phrase = "[(1.500, 60, 1.000, 0.500), (2.500, 60, 1.000, 0.250)] | as_midi_phrase(kb)";
        assert_eq!(state.active_program().text(), phrase);
        assert!(state.programs.source().contains(phrase));
        assert!(
            cycle.showed("Recorded 2 notes into A:2"),
            "{:?}",
            cycle.shown()
        );

        // The write is one undo unit.
        dispatch(&mut state, Action::Undo);
        assert_eq!(state.active_program().text(), before);
    }

    #[test]
    fn stop_press_at_the_close_writes_at_once() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        // Within one margin before the end boundary at 8 s.
        let cycle = dispatch_at(&mut state, t0, 7.95, record());
        assert!(matches!(state.mode, Mode::Select));
        assert!(
            cycle.showed("Recorded 1 note into A:2"),
            "{:?}",
            cycle.shown()
        );
        // Still held at the close, so released at the end boundary.
        assert_eq!(
            state.active_program().text(),
            "[(1.500, 60, 1.000, 3.500)] | as_midi_phrase(kb)"
        );
    }

    /// Playing during a take plays the written phrase from the take's end
    /// boundary, per its loop, once the phrase is evaluated, and leaves the
    /// take's message showing.
    #[test]
    fn play_while_recording_plays_the_phrase_from_the_end_boundary() {
        let t0 = measures_from_now();
        let source = RECORD_SOURCE.replace("level_db=0", "loop_after_beats=6");
        let mut state = record_state(&source, 1);
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        let cycle = dispatch_at(&mut state, t0, 6.0, Action::Transport(Transport::Play));
        assert_eq!(take_phase(&state), Phase::Finishing(Finish::Play));
        assert!(
            cycle.showed("Looping waveform A:2 every 6 beats"),
            "{:?}",
            cycle.shown()
        );
        assert!(cycle.plays().is_empty(), "{:?}", cycle.described());

        let cycle = dispatch_at(&mut state, t0, 7.9, Action::TakeTick);
        assert!(matches!(state.mode, Mode::Select));
        assert_eq!(
            cycle.plays(),
            [(
                WaveformId::Program(1),
                tracker::Start::At(t0 + Duration::from_secs(8)),
                Some(Duration::from_secs(6))
            )],
            "{:?}",
            cycle.described()
        );
        assert_eq!(current_message(&state), "Recorded 1 note into A:2");
    }

    #[test]
    fn late_play_press_plays_from_the_boundary_just_passed() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        // Within one margin after the boundary at 8 s.
        let cycle = dispatch_at(&mut state, t0, 8.05, Action::Transport(Transport::Play));
        assert!(matches!(state.mode, Mode::Select));
        assert!(
            cycle.showed("Recorded 1 note into A:2"),
            "{:?}",
            cycle.shown()
        );
        assert_eq!(
            cycle.plays(),
            [(
                WaveformId::Program(1),
                tracker::Start::At(t0 + Duration::from_secs(8)),
                None
            )],
            "{:?}",
            cycle.described()
        );
    }

    #[test]
    fn record_after_play_while_finishing_writes_silently() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        let cycle = dispatch_at(&mut state, t0, 6.0, Action::Transport(Transport::Play));
        assert!(cycle.showed("Playing waveform A:2"), "{:?}", cycle.shown());
        let cycle = dispatch_at(&mut state, t0, 6.5, record());
        assert_eq!(take_phase(&state), Phase::Finishing(Finish::Silent));
        assert!(
            cycle.showed("Removed pending waveform for program A:2"),
            "{:?}",
            cycle.shown()
        );
        // Play again while Finishing re-posts the play text.
        let cycle = dispatch_at(&mut state, t0, 6.7, Action::Transport(Transport::Play));
        assert!(cycle.showed("Playing waveform A:2"), "{:?}", cycle.shown());
        let cycle = dispatch_at(&mut state, t0, 6.9, record());
        assert!(
            cycle.showed("Removed pending waveform for program A:2"),
            "{:?}",
            cycle.shown()
        );
        // Record again while Finishing silent says nothing.
        let cycle = dispatch_at(&mut state, t0, 7.0, record());
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());

        let cycle = dispatch_at(&mut state, t0, 7.9, Action::TakeTick);
        assert!(
            cycle.showed("Recorded 1 note into A:2"),
            "{:?}",
            cycle.shown()
        );
        assert!(cycle.plays().is_empty(), "{:?}", cycle.described());
    }

    #[test]
    fn empty_take_with_play_queues_the_program() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        let before = state.active_program().text().to_string();
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 6.0, Action::Transport(Transport::Play));
        let cycle = dispatch_at(&mut state, t0, 7.9, Action::TakeTick);
        assert!(matches!(state.mode, Mode::Select));
        assert!(cycle.showed("Nothing recorded"), "{:?}", cycle.shown());
        assert_eq!(
            cycle.plays(),
            [(
                WaveformId::Program(1),
                tracker::Start::At(t0 + Duration::from_secs(8)),
                None
            )],
            "{:?}",
            cycle.described()
        );
        assert_eq!(state.active_program().text(), before);
    }

    #[test]
    fn empty_take_leaves_the_program_untouched() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        let before = state.active_program().text().to_string();
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 6.0, record());
        let cycle = dispatch_at(&mut state, t0, 7.9, Action::TakeTick);
        assert!(matches!(state.mode, Mode::Select));
        assert_eq!(cycle.shown(), ["Nothing recorded"]);
        assert!(cycle.commands.is_empty(), "{:?}", cycle.described());
        assert_eq!(state.active_program().text(), before);
        assert_eq!(state.programs.source(), RECORD_SOURCE);
    }

    #[test]
    fn take_into_an_empty_slot_takes_the_keys_level() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 2);
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        let cycle = dispatch_at(&mut state, t0, 7.95, record());
        assert!(
            cycle.showed("Recorded 1 note into A:3"),
            "{:?}",
            cycle.shown()
        );
        assert_eq!(state.active_program().level_db(), -6.0);
    }

    #[test]
    fn stop_disarms_or_discards_the_take() {
        let t0 = measures_from_now();
        let stop = || Action::Transport(Transport::Stop);

        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut state, t0, 1.0, record());
        let cycle = dispatch_at(&mut state, t0, 2.0, stop());
        assert!(matches!(state.mode, Mode::Select));
        assert!(cycle.showed("Disarmed"), "{:?}", cycle.shown());

        let mut state = record_state(RECORD_SOURCE, 1);
        let before = state.active_program().text().to_string();
        dispatch_at(&mut state, t0, 4.0, record());
        dispatch_at(&mut state, t0, 4.5, note_on(t0, 4.5));
        let cycle = dispatch_at(&mut state, t0, 5.0, stop());
        assert!(matches!(state.mode, Mode::Select));
        assert!(
            cycle.showed("Discarded take (1 note)"),
            "{:?}",
            cycle.shown()
        );
        assert_eq!(state.active_program().text(), before);
    }

    #[test]
    fn record_or_play_while_armed_disarms() {
        let t0 = measures_from_now();
        let mut state = record_state(RECORD_SOURCE, 1);
        dispatch_at(&mut state, t0, 1.0, record());
        let cycle = dispatch_at(&mut state, t0, 2.0, record());
        assert!(matches!(state.mode, Mode::Select));
        assert!(cycle.showed("Disarmed"), "{:?}", cycle.shown());

        dispatch_at(&mut state, t0, 2.5, record());
        let cycle = dispatch_at(&mut state, t0, 3.0, Action::Transport(Transport::Play));
        assert!(matches!(state.mode, Mode::Select));
        assert_eq!(
            cycle.plays(),
            [(
                WaveformId::Program(1),
                tracker::Start::At(t0 + Duration::from_secs(4)),
                None
            )],
            "{:?}",
            cycle.described()
        );
    }

    /// Returns a Select-mode state over `source`, evaluated, with `active` as
    /// the active program.
    fn annotation_state(source: &str, active: usize) -> AppState {
        let mut state = loaded(source);
        dispatch(&mut state, Action::SelectProgram(active));
        state
    }

    /// A waveform program named `kick`.
    const KICK: &str = "#{level_db=0}\nkick = 1 | fin(time - 1);\n";

    /// A waveform program named `kick` that loops every 4 beats.
    const LOOPING_KICK: &str = "#{loop_after_beats=4}\nkick = 1 | fin(time - 1);\n";

    /// A keys program named `lead`.
    const LEAD: &str = "#{keys}\nlead = fn(n, v) => (0, 0);\n";

    /// Returns the name and text of the last DAW-mode display `cycle` ran.
    fn last_display(cycle: &Cycle) -> Option<(&str, &str)> {
        cycle.ran.iter().rev().find_map(|effect| match effect {
            Effect::SetDawModeDisplay { name, text } => Some((name.as_str(), text.as_str())),
            _ => None,
        })
    }

    /// Returns the text of the last `ShowMessage` `cycle` ran.
    fn last_shown(cycle: &Cycle) -> Option<&str> {
        cycle.shown().last().copied()
    }

    #[test]
    fn prefix_shows_its_prompt_until_it_ends() {
        let mut state = test_state();
        let cycle = dispatch(&mut state, Action::StartPrefix(PrefixKey::Annotation));
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert_eq!(state.pending_prefix, Some(PrefixKey::Annotation));
        assert_eq!(
            current_message(&state),
            "Annotation? (k)eys (u)p (d)own (l)oop"
        );
        dispatch(&mut state, Action::EndPrefix);
        assert_eq!(state.pending_prefix, None);
        assert!(state.messages.current().is_none());
    }

    #[test]
    fn toggling_keys_changes_the_kind_saves_and_evaluates() {
        let mut state = annotation_state("#{level_db=0}\nk = fn(n, v) => (0, 0);\n", 0);
        let cycle = dispatch(&mut state, Action::ToggleKeysAnnotation(0));
        assert_eq!(state.active_program().kind(), programs::ProgramKind::Keys);
        assert!(state.programs.source().contains("keys"));
        assert!(cycle.showed("Added keys to A:1 (k)"), "{:?}", cycle.shown());
        // Evaluated as keys, so it installs.
        install_keys(&mut state, 0);
        dispatch(&mut state, Action::ToggleInstalledKeys(0));

        let cycle = dispatch(&mut state, Action::ToggleKeysAnnotation(0));
        assert_eq!(
            state.active_program().kind(),
            programs::ProgramKind::Waveform
        );
        assert!(!state.programs.source().contains("keys"));
        assert!(
            cycle.showed("Removed keys from A:1 (k)"),
            "{:?}",
            cycle.shown()
        );
    }

    #[test]
    fn the_loop_prefix_names_the_program() {
        let mut state = annotation_state(KICK, 0);
        let cycle = dispatch(&mut state, Action::StartPrefix(PrefixKey::Loop));
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert_eq!(state.pending_prefix, Some(PrefixKey::Loop));
        assert_eq!(
            current_message(&state),
            "Loop A:1 (kick)? (1-9) beats (0) once"
        );
    }

    #[test]
    fn setting_a_loop_saves_it_and_says_so() {
        let mut state = annotation_state(KICK, 0);
        let cycle = dispatch(
            &mut state,
            Action::SetLoopAfterBeats {
                program_index: 0,
                beats: Some(3),
            },
        );
        assert_eq!(state.active_program().loop_after_beats(), Some(3));
        assert!(state.programs.source().contains("loop_after_beats=3"));
        assert!(
            cycle.showed("A:1 (kick) loops every 3 beats"),
            "{:?}",
            cycle.shown()
        );
        let cycle = dispatch(
            &mut state,
            Action::SetLoopAfterBeats {
                program_index: 0,
                beats: None,
            },
        );
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert!(!state.programs.source().contains("loop_after_beats"));
        assert!(cycle.showed("A:1 (kick) plays once"), "{:?}", cycle.shown());
    }

    #[test]
    fn setting_the_loop_of_a_playing_program_waits_for_its_next_launch() {
        let now = measures_from_now();
        for start in [now - Duration::from_secs(1), now + Duration::from_secs(1)] {
            let mut state = annotation_state(KICK, 0);
            let cycle = dispatch_with_status(
                &mut state,
                &status_with_start(start),
                Action::SetLoopAfterBeats {
                    program_index: 0,
                    beats: Some(3),
                },
            );
            assert!(
                cycle.showed("A:1 (kick) loops every 3 beats from its next launch"),
                "{:?}",
                cycle.shown()
            );
            assert!(cycle.commands.is_empty(), "{:?}", cycle.described());
        }
    }

    /// A keys program can't loop, and a looping program can't play keys.
    #[test]
    fn loop_and_keys_exclude_each_other() {
        let refusal = "A:1 (lead) plays keys, so it can't loop";
        let mut state = annotation_state(LEAD, 0);
        let cycle = dispatch(
            &mut state,
            Action::SetLoopAfterBeats {
                program_index: 0,
                beats: Some(3),
            },
        );
        assert!(cycle.showed(refusal), "set: {:?}", cycle.shown());
        let cycle = dispatch(&mut state, Action::StartPrefix(PrefixKey::Loop));
        assert!(cycle.showed(refusal), "prefix: {:?}", cycle.shown());
        assert_eq!(state.pending_prefix, None);
        let cycle = dispatch(&mut state, Action::HoldLoop);
        assert_eq!(last_display(&cycle), Some(("A:1 (lead)", refusal)));
        assert!(cycle.showed(refusal), "hold: {:?}", cycle.shown());
        let cycle = dispatch(&mut state, Action::PickLoop(LoopPad::Beats(2)));
        assert!(cycle.is_quiet(), "pick: {:?}", cycle.shown());
        let cycle = dispatch(&mut state, Action::ReleaseLoop);
        assert!(cycle.showed(refusal), "release: {:?}", cycle.shown());
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert_eq!(state.programs.source(), LEAD);

        let mut state = annotation_state(LOOPING_KICK, 0);
        let cycle = dispatch(&mut state, Action::ToggleKeysAnnotation(0));
        assert!(
            cycle.showed("Remove A:1 (kick)'s loop first"),
            "{:?}",
            cycle.shown()
        );
        assert_eq!(
            state.active_program().kind(),
            programs::ProgramKind::Waveform
        );
        assert_eq!(state.programs.source(), LOOPING_KICK);
    }

    #[test]
    fn holding_loop_shows_and_saves_the_picked_loop() {
        let mut state = annotation_state(KICK, 0);
        let cycle = dispatch(&mut state, Action::HoldLoop);
        assert_eq!(last_display(&cycle), Some(("A:1 (kick)", "Loop: once")));
        assert_eq!(last_shown(&cycle), Some("Loop A:1 (kick): once"));

        // Two measures of 4/4, then 3 beats: the last press wins.
        let cycle = dispatch(&mut state, Action::PickLoop(LoopPad::Measures(2)));
        assert_eq!(last_display(&cycle), Some(("A:1 (kick)", "Loop: 8 beats")));
        let cycle = dispatch(&mut state, Action::PickLoop(LoopPad::Beats(3)));
        assert_eq!(last_shown(&cycle), Some("Loop A:1 (kick): 3 beats"));
        assert_eq!(state.held_loop(), Some(Some(3)));
        // Nothing is saved until Loop is released.
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert_eq!(state.programs.source(), KICK);

        let cycle = dispatch(&mut state, Action::ReleaseLoop);
        assert_eq!(state.loop_hold, None);
        assert_eq!(state.active_program().loop_after_beats(), Some(3));
        assert!(state.programs.source().contains("loop_after_beats=3"));
        assert_eq!(last_display(&cycle), Some(("Clip Launcher", "")));
        assert_eq!(last_shown(&cycle), Some("A:1 (kick) loops every 3 beats"));
    }

    #[test]
    fn picking_the_shown_loop_picks_plays_once() {
        let mut state = annotation_state(LOOPING_KICK, 0);
        dispatch(&mut state, Action::HoldLoop);
        assert_eq!(state.held_loop(), Some(Some(4)));
        // One measure of 4/4 is the 4 beats already shown.
        let cycle = dispatch(&mut state, Action::PickLoop(LoopPad::Measures(1)));
        assert_eq!(state.held_loop(), Some(None));
        assert_eq!(last_shown(&cycle), Some("Loop A:1 (kick): once"));
        let cycle = dispatch(&mut state, Action::ReleaseLoop);
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert_eq!(last_shown(&cycle), Some("A:1 (kick) plays once"));
    }

    #[test]
    fn releasing_loop_without_a_pick_changes_nothing() {
        let mut state = annotation_state(LOOPING_KICK, 0);
        dispatch(&mut state, Action::HoldLoop);
        let cycle = dispatch(&mut state, Action::ReleaseLoop);
        assert_eq!(state.active_program().loop_after_beats(), Some(4));
        assert_eq!(state.programs.source(), LOOPING_KICK);
        assert_eq!(last_shown(&cycle), Some("A:1 kick, loops every 4 beats"));
    }

    #[test]
    fn changing_the_selection_while_holding_loop_drops_the_pick() {
        let mut state = annotation_state(
            &format!("{KICK}#{{loop_after_beats=6}}\nsnare = 1 | fin(time - 1);\n"),
            0,
        );
        dispatch(&mut state, Action::HoldLoop);
        dispatch(&mut state, Action::PickLoop(LoopPad::Beats(2)));
        let cycle = dispatch(&mut state, Action::AdvanceProgram(1));
        assert_eq!(state.held_loop(), Some(Some(6)));
        assert_eq!(last_shown(&cycle), Some("Loop A:2 (snare): 6 beats"));
        // Coming back doesn't restore the pick either.
        dispatch(&mut state, Action::AdvanceProgram(-1));
        assert_eq!(state.held_loop(), Some(None));
        dispatch(&mut state, Action::ReleaseLoop);
        assert_eq!(state.active_program().loop_after_beats(), None);
    }

    #[test]
    fn leaving_the_daw_pads_while_holding_loop_saves_nothing() {
        let mut state = annotation_state(KICK, 0);
        dispatch(&mut state, Action::HoldLoop);
        dispatch(&mut state, Action::PickLoop(LoopPad::Beats(2)));
        dispatch(
            &mut state,
            Action::PadModeChanged {
                previous: launchkey::PadMode::DAW,
                current: launchkey::PadMode::Other,
            },
        );
        assert_eq!(state.loop_hold, None);
        let cycle = dispatch(&mut state, Action::ReleaseLoop);
        assert!(cycle.is_quiet(), "{:?}", cycle.shown());
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert_eq!(state.programs.source(), KICK);
    }

    #[test]
    fn holding_loop_is_refused_outside_select_and_keys() {
        let mut state = editing_state();
        let cycle = dispatch(&mut state, Action::HoldLoop);
        assert!(
            cycle.showed("Loop changes only in Select and Keys modes"),
            "{:?}",
            cycle.shown()
        );
        dispatch(&mut state, Action::PickLoop(LoopPad::Beats(2)));
        dispatch(&mut state, Action::ReleaseLoop);
        assert_eq!(state.active_program().loop_after_beats(), None);
    }

    #[test]
    fn losing_keys_uninstalls_the_installed_instrument() {
        let mut state = annotation_state(LEAD, 0);
        install_keys(&mut state, 0);
        dispatch(&mut state, Action::EnterKeysMode);
        assert!(matches!(state.mode, Mode::Keys));
        let cycle = dispatch(&mut state, Action::ToggleKeysAnnotation(0));
        assert!(state.keys.is_none());
        assert!(matches!(state.mode, Mode::Select));
        assert_eq!(
            cycle
                .modifications(&WaveformSelector::AllKeys, &MarkId::Terminator)
                .len(),
            1,
            "{:?}",
            cycle.described()
        );
        assert!(!state.programs.source().contains("keys"));
    }

    #[test]
    fn annotation_changes_refuse_an_empty_slot_and_a_stale_file() {
        let source = "#{level_db=0}\nk = 1 | fin(time - 1);\n";
        let (mut state, path) = loaded_from_file("annotation_refusals", source);
        dispatch(&mut state, Action::SelectProgram(1));
        for action in [
            Action::ToggleKeysAnnotation(1),
            Action::ChangeSkipSlots {
                program_index: 1,
                delta: 1,
            },
            Action::StartPrefix(PrefixKey::Loop),
        ] {
            let case = format!("{action:?}");
            let cycle = dispatch(&mut state, action);
            assert!(cycle.showed("A:2 is empty"), "{case}: {:?}", cycle.shown());
        }

        dispatch(&mut state, Action::SelectProgram(0));
        dispatch(&mut state, Action::HoldLoop);
        dispatch(&mut state, Action::PickLoop(LoopPad::Beats(2)));
        testing::change_on_disk(&path);
        for action in [
            Action::ReleaseLoop,
            Action::ToggleKeysAnnotation(0),
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: 1,
            },
            Action::StartPrefix(PrefixKey::Loop),
        ] {
            let case = format!("{action:?}");
            let cycle = dispatch(&mut state, action);
            assert!(
                cycle.showed("changed on disk"),
                "{case}: {:?}",
                cycle.shown()
            );
        }
        fs::remove_file(&path).ok();
        assert_eq!(state.pending_prefix, None);
        assert_eq!(state.active_program().loop_after_beats(), None);
        assert_eq!(
            state.active_program().kind(),
            programs::ProgramKind::Waveform
        );
        assert_eq!(state.programs.source(), source);
    }

    #[test]
    fn annotation_changes_are_refused_while_the_mode_owns_the_program() {
        let mut state = editing_state();
        let source = state.programs.source().to_string();
        for action in [
            Action::ToggleKeysAnnotation(0),
            Action::SetLoopAfterBeats {
                program_index: 0,
                beats: Some(4),
            },
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: 1,
            },
        ] {
            let case = format!("{action:?}");
            let cycle = dispatch(&mut state, action);
            assert!(cycle.is_quiet(), "{case}: {:?}", cycle.shown());
        }
        assert_eq!(
            state.active_program().kind(),
            programs::ProgramKind::Waveform
        );
        assert_eq!(state.programs.source(), source);
    }

    /// Changing a program's skip_slots rewrites the file and reloads it, and
    /// the selection follows the moved program.
    #[test]
    fn changing_skip_slots_moves_the_program_and_the_selection() {
        let (mut state, path) = loaded_from_file(
            "skip_slots",
            "#{level_db=0}\na = 1;\n#{skip_slots=1, level_db=0}\nb = 2;\n#{level_db=0}\nc = 3;\n",
        );
        dispatch(&mut state, Action::SelectProgram(2));
        dispatch(
            &mut state,
            Action::ChangeSkipSlots {
                program_index: 2,
                delta: -1,
            },
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "#{level_db=0}\na = 1;\n#{level_db=0}\nb = 2;\n#{level_db=0}\nc = 3;\n"
        );
        // `b` and the program after it both moved up, and the selection
        // followed `b`.
        assert_eq!(state.active_program_index, 1);
        assert_eq!(state.programs.display_name(1), "A:2 (b)");
        assert_eq!(state.programs.display_name(2), "A:3 (c)");

        dispatch(&mut state, Action::SelectProgram(0));
        dispatch(
            &mut state,
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: 1,
            },
        );
        fs::remove_file(&path).ok();
        assert_eq!(state.active_program_index, 1);
        assert_eq!(state.programs.display_name(1), "A:2 (a)");
    }

    #[test]
    fn changing_skip_slots_refuses_at_zero_and_past_the_last_slot() {
        let mut state = annotation_state(
            "#{level_db=0}\na = 1;\n#{skip_slots=62, level_db=0}\nb = 2;",
            0,
        );
        let cycle = dispatch(
            &mut state,
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: -1,
            },
        );
        assert!(cycle.showed("Can't move A:1 (a) up"), "{:?}", cycle.shown());
        // `b` is in the last slot, so moving `a` down would push it out.
        let cycle = dispatch(
            &mut state,
            Action::ChangeSkipSlots {
                program_index: 0,
                delta: 1,
            },
        );
        assert!(
            cycle.showed("Can't move A:1 (a) down"),
            "{:?}",
            cycle.shown()
        );
    }
}
