//! Support for tests of the dispatch cycle: a runner whose channels the test
//! holds, a stand-in for the processing thread, and states backed by files.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, SystemTime};

use crate::actions::{AppState, Effect};
use crate::clock::Instant;
use crate::environment;
use crate::ids::{MarkId, WaveformId};
use crate::player;
use crate::processing;
use crate::tracker;

use super::{EffectRunner, SliderEvent, World};

/// The receiving ends of the channels a test runner sends on.
pub struct Channels {
    /// The commands sent to the tracker.
    pub commands: mpsc::Receiver<tracker::Command<WaveformId, MarkId>>,
    /// The jobs sent to the processing thread.
    pub jobs: mpsc::Receiver<processing::Job>,
    /// The events sent to the slider worker.
    pub sliders: mpsc::Receiver<SliderEvent>,
}

/// Returns a runner playing at `tempo` beats per minute in 4/4, resolving
/// modules under `library_root`, and the channels it sends on.
pub fn runner_with_jobs(tempo: u32, library_root: PathBuf) -> (EffectRunner, Channels) {
    let (command_sender, commands) = mpsc::channel();
    let (slider_sender, sliders) = mpsc::channel();
    let (job_sender, jobs) = mpsc::channel();
    let player = player::Player::new(tempo, 4, command_sender);
    let environment = environment::Environment::new(44100, tempo, library_root);
    let runner = EffectRunner::new(player, environment, slider_sender, job_sender);
    (
        runner,
        Channels {
            commands,
            jobs,
            sliders,
        },
    )
}

/// Stands in for the processing thread: evaluates each job sent to `jobs`,
/// including those the replies' effects send, in `runner`'s environment, and
/// hands its reply to `runner`.
pub fn process_jobs(
    runner: &mut EffectRunner,
    state: &mut AppState,
    world: &mut World,
    jobs: &mpsc::Receiver<processing::Job>,
) {
    while let Ok(job) = jobs.try_recv() {
        let reply = reply_to(&runner.environment, job);
        runner.finish(state, world, reply);
    }
}

/// Returns the processing thread's reply to `job`, worked out in
/// `environment`.
pub fn reply_to(environment: &environment::Environment, job: processing::Job) -> processing::Reply {
    match job {
        processing::Job::Program(input) => {
            processing::Reply::Program(processing::process(environment, &input))
        }
        processing::Job::Load { source, input_path } => {
            processing::Reply::Loaded(processing::load(environment, source, input_path))
        }
    }
}

/// Returns a tracker status with nothing playing or pending.
pub fn empty_status() -> tracker::Status<WaveformId> {
    tracker::Status {
        buffer_start: Instant::now(),
        start_times: Vec::new(),
        tracker_load: None,
        allocations: None,
    }
}

/// Returns every effect `runner` has run since the last call, oldest first,
/// and forgets them.
pub fn take_ran(runner: &mut EffectRunner) -> Vec<Effect> {
    std::mem::take(&mut runner.ran)
}

/// Returns the text of each `ShowMessage` effect `runner` has run since the
/// last call, oldest first, and forgets the effects it has run.
pub fn take_shown(runner: &mut EffectRunner) -> Vec<String> {
    take_ran(runner)
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::ShowMessage(_, text) => Some(text),
            _ => None,
        })
        .collect()
}

/// Returns a state over `source`, backed by a fresh temporary file named for
/// `test` that holds it, and that file's path.
pub fn file_backed_state(test: &str, source: &str) -> (AppState, PathBuf) {
    let path = std::env::temp_dir().join(format!("tuun_{}_{}.tuun", test, std::process::id()));
    fs::write(&path, source).unwrap();
    let state =
        AppState::from_source(source.to_string(), path.clone()).expect("test source should parse");
    (state, path)
}

/// Marks the file at `path` as changed on disk since it was last read or
/// written, leaving its content as it is.
pub fn change_on_disk(path: &Path) {
    fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1))
        .unwrap();
}
