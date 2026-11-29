//! Single-owner background runtime hosting the Core ML key model and controller.
//!
//! Opening and warming Core ML functions takes ~1–2 s warm (up to ~53 s on a
//! cold ANE cache miss), so model loading runs on a dedicated worker thread
//! owned by [`Runtime`]. While loading, requests return immediately without
//! blocking the host application's main thread.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use tracing::info;

use crate::controller::{Action, Event};

/// Readiness state of a [`Runtime`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RuntimeStatus {
    /// Core ML model is compiling/warming on the background worker thread.
    Loading = 0,
    /// Model is warmed and serving keystrokes.
    Ready = 1,
    /// Model failed to open; see [`Runtime::last_error`].
    Failed = 2,
}

impl RuntimeStatus {
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Ready,
            2 => Self::Failed,
            _ => Self::Loading,
        }
    }
}

enum Command {
    DestroySession(u64),
    SetContext {
        session_id: u64,
        surrounding: Option<String>,
    },
    Handle {
        session_id: u64,
        event: Event,
        reply: Sender<Action>,
    },
    Shutdown,
}

/// Owning handle to the background key-engine worker thread.
pub struct Runtime {
    status: Arc<AtomicU8>,
    error: Arc<OnceLock<String>>,
    tx: Option<Sender<Command>>,
    worker: Option<JoinHandle<()>>,
    /// Monotonically allocated client session ids; `Controller` creates client
    /// entries lazily on first use, so ids issued before model load stay valid.
    next_session_id: AtomicU64,
}

impl Runtime {
    /// Spawn the background worker thread to open the Core ML model at
    /// *`model_dir`* (and optional `#282` word-arc lexicon at *`arcs_path`*).
    #[must_use]
    pub fn start(model_dir: &std::path::Path, arcs_path: Option<&std::path::Path>) -> Self {
        // Ignore error if tracing subscriber is already installed.
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .try_init();

        let status = Arc::new(AtomicU8::new(RuntimeStatus::Loading as u8));
        let error = Arc::new(OnceLock::new());
        let (tx, rx) = mpsc::channel();

        let status_bg = Arc::clone(&status);
        let error_bg = Arc::clone(&error);
        let model_dir_owned = model_dir.to_owned();
        let arcs_path_owned = arcs_path.map(std::path::Path::to_owned);
        let worker = thread::Builder::new()
            .name("ml-ime-engine".to_owned())
            .spawn(move || {
                worker_main(
                    &model_dir_owned,
                    arcs_path_owned.as_deref(),
                    &status_bg,
                    &error_bg,
                    &rx,
                );
            })
            .ok();

        if worker.is_none() {
            let _ = error.set("failed to spawn ml-ime-engine worker thread".to_owned());
            status.store(RuntimeStatus::Failed as u8, Ordering::Release);
        }

        Self {
            status,
            error,
            tx: Some(tx),
            worker,
            next_session_id: AtomicU64::new(1),
        }
    }

    /// Current readiness state without blocking.
    #[must_use]
    pub fn status(&self) -> RuntimeStatus {
        RuntimeStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    /// Error message recorded if [`Self::status`] is [`RuntimeStatus::Failed`].
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        self.error.get().cloned()
    }

    /// Allocate a new client session id without blocking on model load.
    #[must_use]
    pub fn create_session(&self) -> u64 {
        self.next_session_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Destroy a client session.
    pub fn destroy_session(&self, session_id: u64) {
        if self.status() == RuntimeStatus::Ready
            && let Some(tx) = &self.tx
        {
            let _ = tx.send(Command::DestroySession(session_id));
        }
    }

    /// Update the client's surrounding text before the caret.
    pub fn set_context(&self, session_id: u64, surrounding: Option<String>) {
        if self.status() == RuntimeStatus::Ready
            && let Some(tx) = &self.tx
        {
            let _ = tx.send(Command::SetContext {
                session_id,
                surrounding,
            });
        }
    }

    /// Route one input event to the worker thread, or pass through immediately
    /// if the model is still loading or failed to open.
    #[must_use]
    pub fn handle(&self, session_id: u64, event: Event) -> (Action, RuntimeStatus) {
        let status = self.status();
        if status != RuntimeStatus::Ready {
            return (Action::pass_through(false), status);
        }
        let Some(tx) = &self.tx else {
            return (Action::pass_through(false), RuntimeStatus::Failed);
        };
        let (reply_tx, reply_rx) = mpsc::channel();
        if tx
            .send(Command::Handle {
                session_id,
                event,
                reply: reply_tx,
            })
            .is_err()
        {
            return (Action::pass_through(false), self.status());
        }
        match reply_rx.recv() {
            Ok(action) => (action, RuntimeStatus::Ready),
            Err(_) => (Action::pass_through(false), self.status()),
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Command::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(target_vendor = "apple")]
fn worker_main(
    model_dir: &std::path::Path,
    arcs_path: Option<&std::path::Path>,
    status: &AtomicU8,
    error_slot: &OnceLock<String>,
    rx: &Receiver<Command>,
) {
    use std::num::NonZeroUsize;

    use ime_decode::{Combine, DEFAULT_ARC_WIDTH, KeyArcLexicon, KeySearchOptions, Weight};
    use ime_neural::keys::{ComputeUnits, CoreMlKeyModel, KeyModel};
    use ime_pinyin::{Legality, LegalityOptions};
    use ime_session::{KeyEngine, KeyEngineOptions};
    use tracing::error;

    use crate::controller::Controller;

    // Shipping weights for s6-soup-3way: beta = 1.0 matches full-pinyin dev
    // selection (`notes/large-teacher-distillation.md`), and gamma = 1.5 keeps
    // genuine typos corrected without letting typo-bent extra syllables beat
    // exact full pinyin (e.g. `nihao` -> 你好 rather than 你很好, #367).
    const DEFAULT_BETA: f64 = 1.0;
    const DEFAULT_GAMMA: f64 = 1.5;
    const DEFAULT_ARC_PRIOR: f64 = 4.0;
    const BEAM_WIDTH: usize = 8;

    let mut model = match CoreMlKeyModel::open(model_dir, ComputeUnits::CpuAndNeuralEngine) {
        Ok(model) => model,
        Err(err) => {
            let msg = format!(
                "failed to open Core ML model at {}: {err}",
                model_dir.display()
            );
            error!("{msg}");
            let _ = error_slot.set(msg);
            status.store(RuntimeStatus::Failed as u8, Ordering::Release);
            return;
        }
    };
    if let Err(err) = model.warm_up() {
        let msg = format!("failed to warm Core ML model: {err}");
        error!("{msg}");
        let _ = error_slot.set(msg);
        status.store(RuntimeStatus::Failed as u8, Ordering::Release);
        return;
    }

    let legality = match Legality::over(model.characters()) {
        Ok(legality) => legality,
        Err(err) => {
            let msg = format!("failed to build legality automaton: {err}");
            error!("{msg}");
            let _ = error_slot.set(msg);
            status.store(RuntimeStatus::Failed as u8, Ordering::Release);
            return;
        }
    };

    let arcs_lexicon = arcs_path.and_then(|path| {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) => {
                tracing::warn!(path = %path.display(), %err, "word-arc lexicon not readable; continuing without arcs");
                return None;
            }
        };
        match KeyArcLexicon::parse(&raw, &["idiom"], &legality) {
            Ok((lex, report)) => {
                info!(entries = report.entries, path = %path.display(), "loaded word-arc lexicon");
                Some(lex)
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), %err, "invalid word-arc lexicon; continuing without arcs");
                None
            }
        }
    });

    let correct_syllables = model.correct_syllables();
    let score_eos = model.score_eos();
    let beta = Weight::try_from(DEFAULT_BETA).unwrap_or(Weight::ZERO);
    let gamma = Weight::try_from(DEFAULT_GAMMA).unwrap_or(Weight::ZERO);
    let prior = if arcs_lexicon.is_some() {
        Weight::try_from(DEFAULT_ARC_PRIOR).unwrap_or(Weight::ZERO)
    } else {
        Weight::ZERO
    };
    let options = KeyEngineOptions {
        legality: LegalityOptions {
            unfinished_tail: true,
            correct_syllables,
        },
        search: KeySearchOptions {
            beta,
            gamma,
            beam: NonZeroUsize::new(BEAM_WIDTH),
            top_k: NonZeroUsize::new(BEAM_WIDTH),
            combine: Combine::Sum,
            prior,
            arc_width: DEFAULT_ARC_WIDTH,
            score_eos,
        },
    };

    let mut engine = KeyEngine::new(model, &legality, options);
    if let Some(lex) = arcs_lexicon.as_ref() {
        engine = engine.with_arcs(lex);
    }

    let mut controller = Controller::new(engine);
    status.store(RuntimeStatus::Ready as u8, Ordering::Release);
    info!(model_dir = %model_dir.display(), "ml-ime Core ML engine ready");

    run_command_loop(rx, &mut controller);
}

#[cfg(target_vendor = "apple")]
fn run_command_loop(
    rx: &Receiver<Command>,
    controller: &mut crate::controller::Controller<
        ime_session::KeyEngine<ime_neural::keys::CoreMlKeyModel>,
    >,
) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::DestroySession(id) => controller.destroy_session(id),
            Command::SetContext {
                session_id,
                surrounding,
            } => controller.set_surrounding_context(session_id, surrounding.as_deref()),
            Command::Handle {
                session_id,
                event,
                reply,
            } => {
                let action = controller.handle(session_id, event);
                let _ = reply.send(action);
            }
            Command::Shutdown => break,
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
fn worker_main(
    _model_dir: &std::path::Path,
    _arcs_path: Option<&std::path::Path>,
    status: &AtomicU8,
    error_slot: &OnceLock<String>,
    rx: &Receiver<Command>,
) {
    info!("Core ML key engine is only available on Apple platforms");
    let _ = error_slot.set("Core ML key engine requires macOS".to_owned());
    status.store(RuntimeStatus::Failed as u8, Ordering::Release);
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::DestroySession(session_id) => {
                tracing::debug!(session_id, "ignoring destroy_session on non-Apple host");
            }
            Command::SetContext {
                session_id,
                surrounding,
            } => {
                tracing::debug!(
                    session_id,
                    has_context = surrounding.is_some(),
                    "ignoring set_context on non-Apple host"
                );
            }
            Command::Handle {
                session_id,
                event,
                reply,
            } => {
                tracing::debug!(
                    session_id,
                    ?event,
                    "passing through event on non-Apple host"
                );
                let _ = reply.send(Action::pass_through(false));
            }
            Command::Shutdown => break,
        }
    }
}
