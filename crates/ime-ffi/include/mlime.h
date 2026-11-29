#ifndef MLIME_H
#define MLIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MlImeRuntime MlImeRuntime;

typedef enum MlImeRuntimeStatus {
    MLIME_STATUS_LOADING = 0,
    MLIME_STATUS_READY = 1,
    MLIME_STATUS_FAILED = 2,
} MlImeRuntimeStatus;

typedef enum MlImeEventKind {
    MLIME_EVENT_LETTER = 0,
    MLIME_EVENT_APOSTROPHE = 1,
    MLIME_EVENT_BACKSPACE = 2,
    MLIME_EVENT_ESCAPE = 3,
    MLIME_EVENT_SPACE = 4,
    MLIME_EVENT_ENTER = 5,
    MLIME_EVENT_DIGIT = 6,
    MLIME_EVENT_MOVE_SELECTION = 7,
    MLIME_EVENT_PUNCTUATION = 8,
    MLIME_EVENT_TOGGLE_ENGLISH = 9,
    MLIME_EVENT_COMMIT_CANDIDATE = 10,
    MLIME_EVENT_DEACTIVATE = 11,
} MlImeEventKind;

typedef struct MlImeEvent {
    uint8_t kind;
    /* ASCII byte for LETTER / PUNCTUATION, 1..=8 for DIGIT, 0-based index for COMMIT_CANDIDATE. */
    uint8_t value;
    /* Signed step for MOVE_SELECTION (-1 previous, +1 next). */
    int8_t delta;
} MlImeEvent;

typedef struct MlImeResponse {
    bool handled;
    bool english_mode;
    uint8_t runtime_status;
    size_t highlighted;
    /* Nullable UTF-8 text to insert into the host application. */
    char *commit_text;
    /* Nullable UTF-8 composing text (pinyin) to show as marked text. */
    char *marked_text;
    /* Array of candidate_count UTF-8 strings (top 8). */
    char **candidates;
    size_t candidate_count;
} MlImeResponse;

/* Start loading the Core ML model on a dedicated background thread.
 * `model_dir` must be a non-null UTF-8 path to the converted Core ML model directory
 * (`key-model.json` beside `context/`, `prelude/`, `keys/`, `decoder/`).
 * `arcs_path` is an optional UTF-8 path to a `word<TAB>category` idiom lexicon (may be NULL).
 */
MlImeRuntime *mlime_runtime_start(const char *model_dir, const char *arcs_path);

void mlime_runtime_destroy(MlImeRuntime *runtime);

uint8_t mlime_runtime_status(const MlImeRuntime *runtime);

/* Returns a newly allocated UTF-8 error message if status == MLIME_STATUS_FAILED, else NULL.
 * Free with mlime_string_free. */
char *mlime_runtime_error(const MlImeRuntime *runtime);

uint64_t mlime_session_create(MlImeRuntime *runtime);

void mlime_session_destroy(MlImeRuntime *runtime, uint64_t session_id);

/* Update the client's surrounding text before the caret.
 * Pass NULL or an empty string when the host declines; the session then uses its own commit history. */
void mlime_session_set_context(
    MlImeRuntime *runtime,
    uint64_t session_id,
    const char *surrounding_utf8
);

/* Route one input event to `session_id` and return the UI action.
 * Free the returned response with mlime_response_free. */
MlImeResponse *mlime_session_handle(
    MlImeRuntime *runtime,
    uint64_t session_id,
    MlImeEvent event
);

void mlime_response_free(MlImeResponse *response);

void mlime_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif /* MLIME_H */
