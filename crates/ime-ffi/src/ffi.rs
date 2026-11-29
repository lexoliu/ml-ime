//! `extern "C"` boundary matching `include/mlime.h`.
//!
//! Every exported entry point wraps its body in [`std::panic::catch_unwind`] so
//! a Rust panic never unwinds across FFI into Swift/Objective-C.

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;

use crate::controller::{Action, Event};
use crate::runtime::{Runtime, RuntimeStatus};

/// Opaque runtime handle exposed to C/Swift (`MlImeRuntime`).
pub struct MlImeRuntime {
    inner: Runtime,
}

/// C-ABI event payload matching `struct MlImeEvent` in `include/mlime.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MlImeEvent {
    /// Event tag (`MlImeEventKind`).
    pub kind: u8,
    /// ASCII byte for letter/punctuation, 1..=8 for digit, 0-based index for direct commit.
    pub value: u8,
    /// Signed step for `MoveSelection`.
    pub delta: i8,
}

/// C-ABI response matching `struct MlImeResponse` in `include/mlime.h`.
#[repr(C)]
pub struct MlImeResponse {
    /// Whether the event was consumed.
    pub handled: bool,
    /// Whether this client is in English pass-through mode.
    pub english_mode: bool,
    /// Current runtime status (`MlImeRuntimeStatus`).
    pub runtime_status: u8,
    /// 0-based index of the highlighted candidate.
    pub highlighted: usize,
    /// Nullable UTF-8 commit string.
    pub commit_text: *mut c_char,
    /// Nullable UTF-8 marked pinyin string.
    pub marked_text: *mut c_char,
    /// Owned array of `candidate_count` owned UTF-8 strings.
    pub candidates: *mut *mut c_char,
    /// Number of entries in `candidates`.
    pub candidate_count: usize,
}

fn decode_event(raw: MlImeEvent) -> Option<Event> {
    match raw.kind {
        0 => Some(Event::Letter(char::from(raw.value))),
        1 => Some(Event::Apostrophe),
        2 => Some(Event::Backspace),
        3 => Some(Event::Escape),
        4 => Some(Event::Space),
        5 => Some(Event::Enter),
        6 => Some(Event::Digit(raw.value)),
        7 => Some(Event::MoveSelection(raw.delta)),
        8 => Some(Event::Punctuation(raw.value)),
        9 => Some(Event::ToggleEnglish),
        10 => Some(Event::CommitCandidate(usize::from(raw.value))),
        11 => Some(Event::Deactivate),
        _ => None,
    }
}

fn into_c_string(text: Option<String>) -> *mut c_char {
    text.and_then(|s| CString::new(s).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

fn build_response(action: Action, status: RuntimeStatus) -> *mut MlImeResponse {
    let cands: Box<[*mut c_char]> = action
        .candidates
        .into_iter()
        .filter_map(|text| CString::new(text).ok())
        .map(CString::into_raw)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let candidate_count = cands.len();
    let candidates = if candidate_count == 0 {
        ptr::null_mut()
    } else {
        Box::into_raw(cands).cast::<*mut c_char>()
    };

    Box::into_raw(Box::new(MlImeResponse {
        handled: action.handled,
        english_mode: action.english_mode,
        runtime_status: status as u8,
        highlighted: action.highlighted,
        commit_text: into_c_string(action.commit_text),
        marked_text: into_c_string(action.marked_text),
        candidates,
        candidate_count,
    }))
}

unsafe fn c_str_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().ok().map(str::to_owned)
}

/// Start loading the Core ML model on a background thread.
///
/// # Safety
///
/// `model_dir` must be a valid NUL-terminated UTF-8 path, and `arcs_path` must
/// be either null or a valid NUL-terminated UTF-8 path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_runtime_start(
    model_dir: *const c_char,
    arcs_path: *const c_char,
) -> *mut MlImeRuntime {
    let res = catch_unwind(|| {
        // SAFETY: Preconditions documented on this function.
        let model = unsafe { c_str_to_string(model_dir) }?;
        // SAFETY: Preconditions documented on this function.
        let arcs = unsafe { c_str_to_string(arcs_path) }.map(PathBuf::from);
        let runtime = Runtime::start(std::path::Path::new(&model), arcs.as_deref());
        Some(Box::into_raw(Box::new(MlImeRuntime { inner: runtime })))
    });
    res.ok().flatten().unwrap_or(ptr::null_mut())
}

/// Shut down the background engine thread and free *`runtime`*.
///
/// # Safety
///
/// `runtime` must be null or a pointer returned by [`mlime_runtime_start`] that
/// has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_runtime_destroy(runtime: *mut MlImeRuntime) {
    if runtime.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is a non-null pointer allocated by `Box::into_raw`.
        drop(unsafe { Box::from_raw(runtime) });
    }));
}

/// Query readiness status (`0` loading, `1` ready, `2` failed).
///
/// # Safety
///
/// `runtime` must be null or a valid pointer returned by [`mlime_runtime_start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_runtime_status(runtime: *const MlImeRuntime) -> u8 {
    if runtime.is_null() {
        return RuntimeStatus::Failed as u8;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is valid for the duration of this call.
        unsafe { &*runtime }.inner.status() as u8
    }))
    .unwrap_or(RuntimeStatus::Failed as u8)
}

/// Copy the failure message if status is `Failed`, else return null.
///
/// # Safety
///
/// `runtime` must be null or a valid pointer returned by [`mlime_runtime_start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_runtime_error(runtime: *const MlImeRuntime) -> *mut c_char {
    if runtime.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is valid for the duration of this call.
        let err = unsafe { &*runtime }.inner.last_error();
        into_c_string(err)
    }))
    .unwrap_or(ptr::null_mut())
}

/// Allocate a new client session identifier.
///
/// # Safety
///
/// `runtime` must be a valid pointer returned by [`mlime_runtime_start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_session_create(runtime: *mut MlImeRuntime) -> u64 {
    if runtime.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is valid for the duration of this call.
        unsafe { &*runtime }.inner.create_session()
    }))
    .unwrap_or(0)
}

/// Destroy a client session.
///
/// # Safety
///
/// `runtime` must be null or a valid pointer returned by [`mlime_runtime_start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_session_destroy(runtime: *mut MlImeRuntime, session_id: u64) {
    if runtime.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is valid for the duration of this call.
        unsafe { &*runtime }.inner.destroy_session(session_id);
    }));
}

/// Update surrounding text before the caret for *`session_id`*.
///
/// # Safety
///
/// `runtime` must be null or valid; `surrounding_utf8` must be null or a valid
/// NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_session_set_context(
    runtime: *mut MlImeRuntime,
    session_id: u64,
    surrounding_utf8: *const c_char,
) {
    if runtime.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Preconditions documented on this function.
        let surrounding = unsafe { c_str_to_string(surrounding_utf8) };
        // SAFETY: `runtime` is valid for the duration of this call.
        unsafe { &*runtime }
            .inner
            .set_context(session_id, surrounding);
    }));
}

/// Route one input event to *`session_id`*.
///
/// # Safety
///
/// `runtime` must be null or a valid pointer returned by [`mlime_runtime_start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_session_handle(
    runtime: *mut MlImeRuntime,
    session_id: u64,
    event: MlImeEvent,
) -> *mut MlImeResponse {
    if runtime.is_null() {
        return build_response(Action::pass_through(false), RuntimeStatus::Failed);
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `runtime` is valid for the duration of this call.
        let rt = &unsafe { &*runtime }.inner;
        let Some(decoded) = decode_event(event) else {
            return build_response(Action::pass_through(false), rt.status());
        };
        let (action, status) = rt.handle(session_id, decoded);
        build_response(action, status)
    }))
    .unwrap_or_else(|_| build_response(Action::pass_through(false), RuntimeStatus::Failed))
}

/// Free a response returned by [`mlime_session_handle`].
///
/// # Safety
///
/// `response` must be null or a pointer returned by [`mlime_session_handle`]
/// that has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_response_free(response: *mut MlImeResponse) {
    if response.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `response` was allocated by `Box::into_raw` in `build_response`.
        let boxed = unsafe { Box::from_raw(response) };
        if !boxed.commit_text.is_null() {
            // SAFETY: Allocated via `CString::into_raw`.
            drop(unsafe { CString::from_raw(boxed.commit_text) });
        }
        if !boxed.marked_text.is_null() {
            // SAFETY: Allocated via `CString::into_raw`.
            drop(unsafe { CString::from_raw(boxed.marked_text) });
        }
        if !boxed.candidates.is_null() {
            let slice_ptr = ptr::slice_from_raw_parts_mut(boxed.candidates, boxed.candidate_count);
            // SAFETY: `candidates` came from `Box::<[*mut c_char]>::into_raw` with length `candidate_count`.
            let slice = unsafe { Box::from_raw(slice_ptr) };
            for &ptr in &slice {
                if !ptr.is_null() {
                    // SAFETY: Each element was allocated via `CString::into_raw`.
                    drop(unsafe { CString::from_raw(ptr) });
                }
            }
        }
    }));
}

/// Free a string returned by [`mlime_runtime_error`].
///
/// # Safety
///
/// `text` must be null or a pointer returned by [`mlime_runtime_error`] that
/// has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlime_string_free(text: *mut c_char) {
    if text.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Allocated via `CString::into_raw`.
        drop(unsafe { CString::from_raw(text) });
    }));
}
