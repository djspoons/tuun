# Test criteria

How to judge whether a test is worth keeping, independent of the change that introduced it. Use it to manage the existing tests and to write new ones: a new test should pass the same checklist.

## Terms

**Test interface**:
The representation a test supplies inputs in and observes outcomes through. A good one is:
- **Stable**: something besides the code depends on it not changing — performers who write and save Tuun source, or domain concepts that rarely change. A `pub` function that only other code calls has no such anchor, so it changes whenever a refactor wants it to.
- **Readable**: a person can see what the inputs and expected outcomes mean, in a few lines.
- **Observable**: close to what the performer sees or hears.

Tuun's interfaces, most stable first:
1. Tuun source text, as input and as spliced output. `Waveform` values (they encode stable concepts and have no other concrete syntax). Samples from waveforms with exactly defined output (`time`, constants, `fin`, `Append`).
2. What the performer can see in `ProgramSet` and `AppState`: the active program, editor mode, program text, slider positions, display names, messages. The source a dispatch cycle saves. The commands the tracker receives, checked by what plays, when it starts, whether it repeats, and what is removed (a waveform inside a command is checked as a `Waveform` value). The kind of a diagnostic.
3. `Type` values and the checker's internals (`subtype`, `unify`), trace `via` steps and `Segment` vectors, and the wording of messages.

Prefer the most stable interface that can observe the behavior.

**Implementation-coupled test**:
A test that fails when the code is rewritten without changing its behavior, or that would still pass if the behavior it names broke. A test that **mirrors the code** is the common case: its expected outcome was written by reading the implementation rather than from a statement of behavior (a doc comment, the language spec, an ADR, what the performer would expect). The test for it: could you write the expected outcome without reading the code under test?

**Dispatch cycle**:
One input event's full path through the UI: `actions::apply` turns actions into effects, `EffectRunner` carries them out, and `EffectRunner::finish` applies evaluation replies. `Effect` is the handoff inside the cycle, not a test interface: only the reducer produces it and only the runner consumes it. Test the cycle as one unit. Dispatch actions into an `EffectRunner` (`runner_with_jobs` in the `effects.rs` tests), answer evaluations with the stand-in processing thread (`process_jobs`), and check the visible state, the saved source and the tracker commands. Control time with `mock_instant`'s `MockClock`, as the `metric.rs` tests do. Two exceptions check `Effect` values the cycle produces:
- **Messages**: check the `ShowMessage` effects, by a distinguishing fragment, not `state.messages`. Which message `state.messages` shows depends on its own rules (batches, severity, expiry), and `messages.rs` tests those.
- **Launchkey effects**: check that the effect is present. The controller is hardware an agent can't observe, so these presence checks are kept even when they mirror the code. A change to how Launchkey effects are produced or carried out needs manual testing against the controller: say so when presenting the change.

**Test utility**:
Code from another module that only translates between a stable notation and the subject's inputs or outputs: the parser turning source into an AST, `Display` turning a value back into text. Any test may use one; reimplementing it to make a test self-contained buys nothing.

**Behavioral dependency**:
Code from another module that contributes behavior the test's outcome depends on: the prelude, `lib/` modules, particular built-ins. A unit test replaces it with a stand-in shaped for its role. A checker test, for example, needs only functions with realistic signatures (stand-ins such as `w2`), not the real built-ins. Integration tests may use the real ones.

Tests of the Rust layers (parser, checker, evaluator, generator, tracker, UI) build their sounds from `Waveform` values or stand-in definitions, never from `lib/` oscillators: a change to `lib/v0/std.tuun`, such as its band-limiting corrections, changes those samples without changing any Rust behavior.

**Content check**:
A test that confirms content is valid: a demo, a doc example, a library file. It fails only when the content is wrong. When a content check also asserts behavior, split it: the content part stays a content check, and the behavior gets a self-contained test.

**Canary**:
A test built to fail on any change in some output, such as a hash of the programs the checker accepts. Its doc comment says what the failure means and what to do when it fires.

**Ignored tool**:
An `#[ignore]`d fuzzer, report or timing run. Its doc comment says how and when to run it.

**Library test**:
A test of what a `lib/` definition does, using the real library by definition. A separate category: leave library tests on the real library.

The checklist below applies to every test except content checks, canaries, ignored tools and library tests, which follow their own rules above.

## Checklist

**Dealbreakers.** A test that fails either is rewritten or proposed for deletion.
- **Detects**: it fails when the behavior its name describes breaks.
- **Survives**: it passes through any rewrite that preserves that behavior.

**Tie-breakers**, for choosing among tests that pass both:
- **Unique**: no other test checks the same behavior, at any level. Between overlapping tests at different levels, keep the one on the more stable interface. A reducer test and a runner test that check two halves of one behavior check the same behavior: merge them into one test of the dispatch cycle.
- **Legible**: its name states one behavior, and its body checks exactly that.
- **Cheap**: fast, with little setup.

**Reason to keep:**
- **Pins a decision**: it encodes a rule from the language spec or an ADR. Delete it only together with a change to that spec or ADR.

**Errors.** Check that the right error was raised by a distinguishing fragment of its message (the offending name, the clashing types) plus its location, never the full message.

## Actions

- **Keep.**
- **Rewrite** onto a more stable interface, or to check observable state instead of mirroring the code.
- **Move** between unit and integration tests, to match its dependencies.
- **Merge.** Tests that check one rule against different inputs become one test that iterates over named cases, so a failure names its case. Tests that check one rule at separate entry points keep every case but share one form of assertion; merging them into one table-driven test is the usual way to get that. Separate tests sharing a helper are fine when cases need different setup.
- **Delete**, naming the test that still covers the behavior, or showing where the behavior was removed.
- **Propose deletion** of a test that fails the checklist, even when no other test covers its behavior. The user approves each one.

Every rewrite, merge and deletion is backed by a **break-it check**: temporarily break the behavior, confirm the new or named test fails, then revert. Record the break and the failing test in the commit message.

A test that asserts on the `Effect` values `actions::apply` returns, or that hands a hand-built `Effect` to the runner, is rewritten onto the dispatch cycle, apart from the two exceptions under that term. Hand-build an effect only when no action produces it. A test whose behavior leaves nothing observable after the cycle is proposed for deletion.

## A pass

1. Pick one test module. For each test, find the tests at other levels that check the same behavior — parser, checker, evaluator, generator, and `tests/integration/` — since Unique is judged across them.
2. Write a **verdict table**: every test in the module, its action, and the checklist reason. A merge names the tests it absorbs; a deletion names its replacement.
3. Make every change except proposed deletions, each with its break-it check, then run the full build and test checks in `CLAUDE.md`.
4. Present the proposed deletions, with their reasons, for approval.

## Worked examples

**One rule, several inputs → merge.** Three tests check that removing a program's only annotation swaps in `level_db`, so the binding stays a program; they differ only in which annotation goes (`keys`, `loop_after_beats`, `skip_slots`). Each passes Detects and Survives (source text in, source text out). Judged from behavior alone, they are one rule against three inputs, so they fail Unique against each other. Merge into one test iterating over the three cases, keeping each case's extra assertions.

**One rule, separate entry points → one form of assertion.** Three tests check that an editing action refuses while the source file is stale: Undo, entering Edit mode, toggling a sequencer step. Each entry point can lose its guard independently, so every case Detects something distinct and all stay. But one matches the full message, one checks the mode but not the text, and one checks the text. Merge into one test iterating over the actions with a single assertion: the text and mode are unchanged and the message contains "changed on disk". The table is also where to ask which editing actions are missing.

**One behavior split at the `Effect` boundary → one cycle test.** Three reducer tests check what toggling a program's playback emits: `StopProgram` when it plays, an immediate `PlayProgram` when idle, `RemovePendingProgram` when queued. A runner test hands `RemovePendingProgram` to the runner and checks the tracker receives a `RemovePending` bounded at the next cycle. Each reducer test passes when the runner ignores its effect, and the runner test passes when the reducer stops emitting it, so each fails Detects for the behavior its name describes; and any reshaping of the effects breaks them all, failing Survives. Merge them into one test that dispatches the toggle from each starting state and checks the tracker command.

**Content check posing as a behavior test → split.** Two tests load a demo file and check that each program reaches the sliders it lists. Editing the demo can break them, which fails Survives for a behavior test. Merge them into one content check that the demo is valid, and make sure the slider behavior they touch has self-contained tests.
