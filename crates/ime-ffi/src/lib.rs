//! C ABI and input-method state machine for the macOS `InputMethodKit` shell (#84).
//!
//! All decoding, candidate ranking, partial-commit accounting, context fallback,
//! punctuation mapping, and English-mode toggling live here so the Swift layer
//! holds no decoding logic and every state transition is unit-testable without
//! a running input method.

pub mod controller;
pub mod ffi;
pub mod runtime;

pub use controller::{Action, Controller, Event};
pub use runtime::{Runtime, RuntimeStatus};
