//! Pure input-method state machine over an [`ime_session::Engine`].
//!
//! Keeps per-client composition state, commit history fallback, candidate
//! highlight index, Chinese punctuation pairing, and English-mode toggling
//! behind a single [`ime_session::Session`] that owns the model.

use std::collections::HashMap;

use ime_session::{Bounded, Engine, Session, SessionOptions};
use tracing::warn;

/// Maximum Unicode characters retained in a client's fallback commit history.
/// Matches the context encoder's 64-token window minus `[CLS]` and `[SEP]`.
const MAX_HISTORY_CHARS: usize = 62;

/// Number of whole-sentence candidates leading the top-8 list before prefix
/// candidates fill the remaining slots (`ime-cli replay-keys` uses the same 3).
const LEADING_SENTENCES: usize = 3;

/// One user input event forwarded from the platform shell.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A lowercase ASCII letter `a..=z`.
    Letter(char),
    /// An explicit syllable boundary `'`.
    Apostrophe,
    /// Delete the last pending keystroke.
    Backspace,
    /// Cancel the active composition without committing.
    Escape,
    /// Commit the highlighted candidate.
    Space,
    /// Commit the raw pending ASCII pinyin text.
    Enter,
    /// Commit the 1-based candidate (`1..=8`).
    Digit(u8),
    /// Move the highlighted candidate by a signed step (`-1` or `+1`).
    MoveSelection(i8),
    /// An ASCII punctuation character typed in Chinese mode.
    Punctuation(u8),
    /// Bare Shift press/release toggling Chinese and English mode.
    ToggleEnglish,
    /// Commit a 0-based candidate index directly (e.g. mouse click).
    CommitCandidate(usize),
    /// Client lost focus or switched input source.
    Deactivate,
}

/// The UI update produced by handling one [`Event`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Action {
    /// Whether the input method consumed the event.
    pub handled: bool,
    /// Whether this client is currently in English pass-through mode.
    pub english_mode: bool,
    /// Text to insert into the host application, if any.
    pub commit_text: Option<String>,
    /// Current pending pinyin string for marked text (`None` clears marked text).
    pub marked_text: Option<String>,
    /// Current candidate strings (top 8) for the candidate panel.
    pub candidates: Vec<String>,
    /// 0-based index of the highlighted candidate in [`Self::candidates`].
    pub highlighted: usize,
}

impl Action {
    /// Pass the event through to the host application untouched.
    #[must_use]
    pub const fn pass_through(english_mode: bool) -> Self {
        Self {
            handled: false,
            english_mode,
            commit_text: None,
            marked_text: None,
            candidates: Vec::new(),
            highlighted: 0,
        }
    }
}

/// Saved per-client state for an input-method session.
#[derive(Default)]
struct ClientState {
    english_mode: bool,
    typed: String,
    highlighted: usize,
    /// Host surrounding text before the caret when the host answers non-empty.
    surrounding: Option<String>,
    /// Input method's own commit history for this client (fallback context).
    commit_history: String,
    quote_double_open: bool,
    quote_single_open: bool,
}

impl ClientState {
    /// Effective context string: host surrounding text when present, else commit history.
    fn effective_context(&self) -> &str {
        if let Some(text) = self.surrounding.as_deref()
            && !text.is_empty()
        {
            return text;
        }
        &self.commit_history
    }

    /// Append committed text to this client's fallback history, keeping the tail window.
    fn push_history(&mut self, committed: &str) {
        if committed.is_empty() {
            return;
        }
        self.commit_history.push_str(committed);
        let total = self.commit_history.chars().count();
        if total > MAX_HISTORY_CHARS {
            let drop_chars = total - MAX_HISTORY_CHARS;
            if let Some((byte_idx, _)) = self.commit_history.char_indices().nth(drop_chars) {
                self.commit_history.drain(..byte_idx);
            }
        }
        // Clear cached host surrounding text so immediate follow-up keystrokes
        // see the newly committed text if the host does not refresh before them.
        self.surrounding = None;
    }

    /// Map an ASCII punctuation byte to its Chinese full-width counterpart.
    fn map_punctuation(&mut self, byte: u8) -> Option<&'static str> {
        match byte {
            b',' => Some("，"),
            b'.' => Some("。"),
            b'?' => Some("？"),
            b'!' => Some("！"),
            b';' => Some("；"),
            b':' => Some("："),
            b'(' => Some("（"),
            b')' => Some("）"),
            b'<' => Some("《"),
            b'>' => Some("》"),
            b'\\' => Some("、"),
            b'^' => Some("……"),
            b'"' => {
                self.quote_double_open = !self.quote_double_open;
                Some(if self.quote_double_open { "“" } else { "”" })
            }
            b'\'' => {
                self.quote_single_open = !self.quote_single_open;
                Some(if self.quote_single_open { "‘" } else { "’" })
            }
            _ => None,
        }
    }
}

/// Multi-client input-method controller over a single [`Session`].
pub struct Controller<E: Engine + Bounded> {
    session: Session<E>,
    clients: HashMap<u64, ClientState>,
    active_client: Option<u64>,
    next_id: u64,
}

impl<E: Engine + Bounded> Controller<E> {
    /// Construct a controller sharing *engine* across client sessions.
    #[must_use]
    pub fn new(engine: E) -> Self {
        Self {
            session: Session::new(
                engine,
                SessionOptions {
                    sentences: LEADING_SENTENCES,
                },
            ),
            clients: HashMap::new(),
            active_client: None,
            next_id: 1,
        }
    }

    /// Allocate a new per-client session id.
    pub fn create_session(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.clients.insert(id, ClientState::default());
        id
    }

    /// Remove a client session and drop its state.
    pub fn destroy_session(&mut self, id: u64) {
        self.clients.remove(&id);
        if self.active_client == Some(id) {
            self.session.reset();
            self.active_client = None;
        }
    }

    /// Record the host application's surrounding text before the caret.
    ///
    /// Passing `None` or an empty string leaves the session using its own
    /// commit history as context.
    pub fn set_surrounding_context(&mut self, id: u64, surrounding: Option<&str>) {
        let client = self.clients.entry(id).or_default();
        let next = surrounding
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        if client.surrounding == next {
            return;
        }
        client.surrounding = next;
        if self.active_client == Some(id) {
            let effective = client.effective_context().to_owned();
            if let Err(error) = self.session.set_context(&effective) {
                warn!(session = id, %error, "failed to refresh session on context update");
            }
        }
    }

    /// Handle one user input event for client *id*.
    pub fn handle(&mut self, id: u64, event: Event) -> Action {
        self.activate(id);
        let english_mode = self
            .clients
            .get(&id)
            .is_some_and(|client| client.english_mode);

        if english_mode {
            return match event {
                Event::ToggleEnglish => {
                    if let Some(client) = self.clients.get_mut(&id) {
                        client.english_mode = false;
                    }
                    Action {
                        handled: true,
                        english_mode: false,
                        commit_text: None,
                        marked_text: None,
                        candidates: Vec::new(),
                        highlighted: 0,
                    }
                }
                Event::Deactivate => Action {
                    handled: false,
                    english_mode: true,
                    commit_text: None,
                    marked_text: None,
                    candidates: Vec::new(),
                    highlighted: 0,
                },
                _ => Action::pass_through(true),
            };
        }

        match event {
            Event::Letter(ch) => self.handle_key(id, ch),
            Event::Apostrophe => self.handle_apostrophe(id),
            Event::Backspace => self.handle_backspace(id),
            Event::Escape => self.handle_escape(id),
            Event::Space => self.handle_space(id),
            Event::Enter => self.handle_enter(id),
            Event::Digit(digit) => self.handle_digit(id, digit),
            Event::MoveSelection(delta) => self.handle_move(id, delta),
            Event::Punctuation(byte) => self.handle_punctuation(id, byte),
            Event::ToggleEnglish => self.handle_toggle_to_english(id),
            Event::CommitCandidate(index) => self.handle_commit_index(id, index),
            Event::Deactivate => self.handle_deactivate(id),
        }
    }

    /// Ensure *id* is the client currently loaded into [`Self::session`].
    fn activate(&mut self, id: u64) {
        self.clients.entry(id).or_default();
        if self.active_client == Some(id) {
            return;
        }
        self.session.reset();
        self.active_client = Some(id);
        let (context, typed) = match self.clients.get(&id) {
            Some(client) => (client.effective_context().to_owned(), client.typed.clone()),
            None => (String::new(), String::new()),
        };
        if !context.is_empty()
            && let Err(error) = self.session.set_context(&context)
        {
            warn!(session = id, %error, "failed to restore client context");
        }
        for ch in typed.chars() {
            if let Err(error) = self.session.key(ch) {
                warn!(session = id, %error, "failed to restore pending keystroke");
                break;
            }
        }
        self.sync_client_from_session(id);
    }

    fn sync_client_from_session(&mut self, id: u64) {
        let pending = self.session.typed().to_owned();
        let candidate_count = self.session.candidates().len();
        if let Some(client) = self.clients.get_mut(&id) {
            client.typed = pending;
            if candidate_count == 0 {
                client.highlighted = 0;
            } else if client.highlighted >= candidate_count {
                client.highlighted = candidate_count - 1;
            }
        }
    }

    fn composing_action(&self, id: u64, commit_text: Option<String>) -> Action {
        let english_mode = self
            .clients
            .get(&id)
            .is_some_and(|client| client.english_mode);
        let highlighted = self.clients.get(&id).map_or(0, |client| client.highlighted);
        let typed = self.session.typed();
        let marked_text = (!typed.is_empty()).then(|| typed.to_owned());
        let candidates = if typed.is_empty() {
            Vec::new()
        } else {
            self.session
                .candidates()
                .iter()
                .map(|candidate| candidate.text.clone())
                .collect()
        };
        Action {
            handled: true,
            english_mode,
            commit_text,
            marked_text,
            candidates,
            highlighted: if typed.is_empty() { 0 } else { highlighted },
        }
    }

    fn pending_letter_count(&self) -> usize {
        self.session
            .typed()
            .bytes()
            .filter(u8::is_ascii_lowercase)
            .count()
    }

    fn handle_key(&mut self, id: u64, ch: char) -> Action {
        if !ch.is_ascii_lowercase() {
            return Action::pass_through(false);
        }
        // Sync effective context before starting a fresh composition.
        if self.session.pending() == 0 {
            let context = self
                .clients
                .get(&id)
                .map(|client| client.effective_context().to_owned())
                .unwrap_or_default();
            if let Err(error) = self.session.set_context(&context) {
                warn!(session = id, %error, "failed to set context before keystroke");
            }
        }

        let mut auto_commit: Option<String> = None;
        if self.pending_letter_count() >= self.session.engine().max_keys() {
            auto_commit = self.commit_whole_for_overflow(id);
        }

        if let Err(error) = self.session.key(ch) {
            warn!(session = id, ch = %ch, %error, "engine keystroke failed");
            return Action::pass_through(false);
        }
        if let Some(client) = self.clients.get_mut(&id) {
            client.highlighted = 0;
        }
        self.sync_client_from_session(id);
        self.composing_action(id, auto_commit)
    }

    fn handle_apostrophe(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            // Outside composition, `'` acts as Chinese quotation punctuation.
            return self.handle_punctuation(id, b'\'');
        }
        if self.session.typed().ends_with('\'') {
            return self.composing_action(id, None);
        }
        if let Err(error) = self.session.key('\'') {
            warn!(session = id, %error, "apostrophe keystroke failed");
            return self.composing_action(id, None);
        }
        if let Some(client) = self.clients.get_mut(&id) {
            client.highlighted = 0;
        }
        self.sync_client_from_session(id);
        self.composing_action(id, None)
    }

    fn handle_backspace(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        if let Err(error) = self.session.backspace() {
            warn!(session = id, %error, "backspace failed");
        }
        if let Some(client) = self.clients.get_mut(&id) {
            client.highlighted = 0;
        }
        self.sync_client_from_session(id);
        self.composing_action(id, None)
    }

    fn handle_escape(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        self.clear_pending(id);
        self.composing_action(id, None)
    }

    fn handle_space(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        let index = self.clients.get(&id).map_or(0, |client| client.highlighted);
        if index < self.session.candidates().len() {
            return self.handle_commit_index(id, index);
        }
        if !self.session.candidates().is_empty() {
            return self.handle_commit_index(id, 0);
        }
        self.handle_enter(id)
    }

    fn handle_enter(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        let raw = self.session.typed().to_owned();
        self.clear_pending(id);
        if let Some(client) = self.clients.get_mut(&id) {
            client.push_history(&raw);
        }
        self.composing_action(id, Some(raw))
    }

    fn handle_digit(&mut self, id: u64, digit: u8) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        let Some(index) = digit.checked_sub(1).map(usize::from) else {
            return self.composing_action(id, None);
        };
        if index >= self.session.candidates().len() {
            return self.composing_action(id, None);
        }
        self.handle_commit_index(id, index)
    }

    fn handle_commit_index(&mut self, id: u64, index: usize) -> Action {
        if self.session.pending() == 0 || index >= self.session.candidates().len() {
            return Action::pass_through(false);
        }
        let committed = match self.session.select(index) {
            Ok(commit) => commit.text,
            Err(error) => {
                warn!(session = id, index, %error, "candidate select failed");
                let raw = self.session.typed().to_owned();
                self.clear_pending(id);
                raw
            }
        };
        if let Some(client) = self.clients.get_mut(&id) {
            client.push_history(&committed);
            client.highlighted = 0;
        }
        self.sync_client_from_session(id);
        self.composing_action(id, Some(committed))
    }

    fn handle_move(&mut self, id: u64, delta: i8) -> Action {
        let count = self.session.candidates().len();
        if self.session.pending() == 0 || count == 0 {
            return Action::pass_through(false);
        }
        if let Some(client) = self.clients.get_mut(&id) {
            let step = i64::from(delta);
            let cur = i64::try_from(client.highlighted).unwrap_or(0);
            let len = i64::try_from(count).unwrap_or(1);
            let next = (cur + step).rem_euclid(len);
            client.highlighted = usize::try_from(next).unwrap_or(0);
        }
        self.composing_action(id, None)
    }

    fn handle_punctuation(&mut self, id: u64, byte: u8) -> Action {
        let mapped = self
            .clients
            .get_mut(&id)
            .and_then(|client| client.map_punctuation(byte));
        let Some(punct) = mapped else {
            return Action::pass_through(false);
        };

        let mut committed = String::new();
        if self.session.pending() > 0 {
            let index = self.clients.get(&id).map_or(0, |client| client.highlighted);
            let head = self
                .session
                .candidates()
                .get(index)
                .or_else(|| self.session.candidates().first())
                .map_or_else(
                    || self.session.typed().to_owned(),
                    |candidate| candidate.text.clone(),
                );
            committed.push_str(&head);
            self.clear_pending(id);
        }
        committed.push_str(punct);
        if let Some(client) = self.clients.get_mut(&id) {
            client.push_history(&committed);
        }
        self.composing_action(id, Some(committed))
    }

    fn handle_toggle_to_english(&mut self, id: u64) -> Action {
        let commit = if self.session.pending() > 0 {
            let raw = self.session.typed().to_owned();
            self.clear_pending(id);
            if let Some(client) = self.clients.get_mut(&id) {
                client.push_history(&raw);
            }
            Some(raw)
        } else {
            None
        };
        if let Some(client) = self.clients.get_mut(&id) {
            client.english_mode = true;
            client.highlighted = 0;
        }
        Action {
            handled: true,
            english_mode: true,
            commit_text: commit,
            marked_text: None,
            candidates: Vec::new(),
            highlighted: 0,
        }
    }

    fn handle_deactivate(&mut self, id: u64) -> Action {
        if self.session.pending() == 0 {
            return Action::pass_through(false);
        }
        let index = self.clients.get(&id).map_or(0, |client| client.highlighted);
        let committed = self
            .session
            .candidates()
            .get(index)
            .or_else(|| self.session.candidates().first())
            .map_or_else(
                || self.session.typed().to_owned(),
                |candidate| candidate.text.clone(),
            );
        self.clear_pending(id);
        if let Some(client) = self.clients.get_mut(&id) {
            client.push_history(&committed);
        }
        self.composing_action(id, Some(committed))
    }

    fn commit_whole_for_overflow(&mut self, id: u64) -> Option<String> {
        let text = self.session.candidates().first().map_or_else(
            || self.session.typed().to_owned(),
            |candidate| candidate.text.clone(),
        );
        self.clear_pending(id);
        if let Some(client) = self.clients.get_mut(&id) {
            client.push_history(&text);
        }
        let context = self
            .clients
            .get(&id)
            .map(|client| client.effective_context().to_owned())
            .unwrap_or_default();
        if let Err(error) = self.session.set_context(&context) {
            warn!(session = id, %error, "failed to refresh context after overflow commit");
        }
        (!text.is_empty()).then_some(text)
    }

    fn clear_pending(&mut self, id: u64) {
        self.session.reset();
        if let Some(client) = self.clients.get_mut(&id) {
            client.typed.clear();
            client.highlighted = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ime_session::{Pending, Placed, Sentence};
    use std::convert::Infallible;

    /// Deterministic fake engine mapping exact key prefixes to multi-character
    /// sentences, recording the last context string seen.
    struct FakeEngine {
        max_keys: usize,
        last_context: Option<String>,
    }

    impl FakeEngine {
        const fn new(max_keys: usize) -> Self {
            Self {
                max_keys,
                last_context: None,
            }
        }
    }

    impl Bounded for FakeEngine {
        fn max_keys(&self) -> usize {
            self.max_keys
        }
    }

    impl Engine for FakeEngine {
        type Error = Infallible;

        fn sentences(
            &mut self,
            pending: &Pending,
            context: Option<&str>,
        ) -> Result<Vec<Sentence>, Self::Error> {
            self.last_context = context.map(str::to_owned);
            let s = pending.letters().as_str();
            let list = match s {
                "nihao" => vec![
                    Sentence {
                        chars: vec![
                            Placed {
                                ch: '你',
                                end: 2,
                                score: -0.5,
                            },
                            Placed {
                                ch: '好',
                                end: 5,
                                score: -1.0,
                            },
                        ],
                        score: -1.0,
                    },
                    Sentence {
                        chars: vec![
                            Placed {
                                ch: '拟',
                                end: 2,
                                score: -1.5,
                            },
                            Placed {
                                ch: '好',
                                end: 5,
                                score: -2.0,
                            },
                        ],
                        score: -2.0,
                    },
                ],
                "hao" => vec![Sentence {
                    chars: vec![Placed {
                        ch: '好',
                        end: 3,
                        score: -0.2,
                    }],
                    score: -0.2,
                }],
                "ni" => vec![Sentence {
                    chars: vec![Placed {
                        ch: '你',
                        end: 2,
                        score: -0.3,
                    }],
                    score: -0.3,
                }],
                _ => vec![Sentence {
                    chars: vec![Placed {
                        ch: '中',
                        end: s.len(),
                        score: -1.0,
                    }],
                    score: -1.0,
                }],
            };
            Ok(list)
        }

        fn clear(&mut self) {}
    }

    #[test]
    fn partial_commit_consumes_prefix_and_redecodes_remainder() {
        let mut ctrl = Controller::new(FakeEngine::new(126));
        let sid = ctrl.create_session();
        for ch in "nihao".chars() {
            let act = ctrl.handle(sid, Event::Letter(ch));
            assert!(act.handled);
        }
        // Candidates: ["你好", "拟好", "你"] (2 whole sentences + prefix "你" consuming 2 keys).
        let act = ctrl.handle(sid, Event::MoveSelection(1));
        assert_eq!(act.highlighted, 1);
        assert_eq!(act.candidates, vec!["你好", "拟好", "你"]);

        // Select prefix candidate #3 ("你"): consumes "ni", leaves "hao" pending.
        let partial = ctrl.handle(sid, Event::Digit(3));
        assert!(partial.handled);
        assert_eq!(partial.commit_text.as_deref(), Some("你"));
        assert_eq!(partial.marked_text.as_deref(), Some("hao"));
        assert_eq!(partial.candidates, vec!["好"]);
        assert_eq!(partial.highlighted, 0);

        // Space commits the remaining "好" and clears marked text.
        let rest = ctrl.handle(sid, Event::Space);
        assert_eq!(rest.commit_text.as_deref(), Some("好"));
        assert_eq!(rest.marked_text, None);
        assert_eq!(rest.candidates, [] as [std::string::String; 0]);
    }

    #[test]
    fn shift_toggles_english_and_commits_raw_pending_ascii() {
        let mut ctrl = Controller::new(FakeEngine::new(126));
        let sid = ctrl.create_session();
        for ch in "rust".chars() {
            ctrl.handle(sid, Event::Letter(ch));
        }
        let toggled = ctrl.handle(sid, Event::ToggleEnglish);
        assert!(toggled.handled);
        assert!(toggled.english_mode);
        assert_eq!(toggled.commit_text.as_deref(), Some("rust"));
        assert_eq!(toggled.marked_text, None);

        // Letters pass straight through while in English mode.
        let pass = ctrl.handle(sid, Event::Letter('a'));
        assert!(!pass.handled);
        assert!(pass.english_mode);

        // Bare Shift returns to Chinese mode.
        let back = ctrl.handle(sid, Event::ToggleEnglish);
        assert!(back.handled);
        assert!(!back.english_mode);
    }

    #[test]
    fn surrounding_context_overrides_history_across_cjk_texts() {
        let mut ctrl = Controller::new(FakeEngine::new(126));
        let sid = ctrl.create_session();

        // First commit populates fallback commit history.
        for ch in "nihao".chars() {
            ctrl.handle(sid, Event::Letter(ch));
        }
        ctrl.handle(sid, Event::Space);
        ctrl.handle(sid, Event::Letter('n'));
        assert_eq!(ctrl.session.engine().last_context.as_deref(), Some("你好"));
        ctrl.handle(sid, Event::Escape);

        // Host supplies surrounding CJK text (Chinese, Japanese, Korean).
        for sample in ["中文上下文", "今日は東京に行きます", "서울에서 만납시다"]
        {
            ctrl.set_surrounding_context(sid, Some(sample));
            ctrl.handle(sid, Event::Letter('n'));
            assert_eq!(ctrl.session.engine().last_context.as_deref(), Some(sample));
            ctrl.handle(sid, Event::Escape);
        }

        // Host declines (None) -> falls back to commit history.
        ctrl.set_surrounding_context(sid, None);
        ctrl.handle(sid, Event::Letter('n'));
        assert_eq!(ctrl.session.engine().last_context.as_deref(), Some("你好"));
    }

    #[test]
    fn punctuation_commits_candidate_plus_fullwidth_and_alternates_quotes() {
        let mut ctrl = Controller::new(FakeEngine::new(126));
        let sid = ctrl.create_session();
        for ch in "nihao".chars() {
            ctrl.handle(sid, Event::Letter(ch));
        }
        let act = ctrl.handle(sid, Event::Punctuation(b','));
        assert_eq!(act.commit_text.as_deref(), Some("你好，"));
        assert_eq!(act.marked_text, None);

        let q1 = ctrl.handle(sid, Event::Punctuation(b'"'));
        let q2 = ctrl.handle(sid, Event::Punctuation(b'"'));
        assert_eq!(q1.commit_text.as_deref(), Some("“"));
        assert_eq!(q2.commit_text.as_deref(), Some("”"));
    }

    #[test]
    fn backspace_and_escape_pass_through_when_empty() {
        let mut ctrl = Controller::new(FakeEngine::new(126));
        let sid = ctrl.create_session();
        assert!(!ctrl.handle(sid, Event::Backspace).handled);
        assert!(!ctrl.handle(sid, Event::Escape).handled);
        assert!(!ctrl.handle(sid, Event::Space).handled);
        assert!(!ctrl.handle(sid, Event::Enter).handled);
        assert!(!ctrl.handle(sid, Event::MoveSelection(1)).handled);
    }

    #[test]
    fn overflow_beyond_max_keys_auto_commits_without_failing() {
        let mut ctrl = Controller::new(FakeEngine::new(3));
        let sid = ctrl.create_session();
        ctrl.handle(sid, Event::Letter('h'));
        ctrl.handle(sid, Event::Letter('a'));
        ctrl.handle(sid, Event::Letter('o'));
        let act = ctrl.handle(sid, Event::Letter('n'));
        assert!(act.handled);
        assert_eq!(act.commit_text.as_deref(), Some("好"));
        assert_eq!(act.marked_text.as_deref(), Some("n"));
    }
}
