# ime-drive

Types an eval set's keystrokes into a text view this process owns, reads the
selected input method's candidate window through the accessibility tree, and
accepts the default candidate until the composition is consumed — what a user
gets by pressing space. One JSON line per record; the output file is the
journal, so a run is resumable by repeating the command.

    ime-drive --engine <apple|sogou|baidu> --eval-set <jsonl> --out <jsonl> \
      [--slice dev|test|all] [--cloud-wait-ms N]

## Eval sets

`data/run3_pool/{eval3,eval3-abbreviated,eval3-mixed}.jsonl` are NOT in git
(`data/` is gitignored). They arrive as session attachments; place them at
`data/run3_pool/` and check SHA256SUMS when present.

## Build

    macos/ImeDrive/build.sh
    macos/ImeDrive/build/ImeDrive.app/Contents/MacOS/ime-drive --list   # dump input-source ids

The driver prints `accessibility trusted=true|false` at start. In Devin
sessions trust is inherited from the responsible process — no manual TCC
grant was needed on macOS 26.5.2. If it prints `false`, grant Accessibility
to the harness in System Settings → Privacy & Security.

## Install Sogou

1. Download from the official page <https://shurufa.sogou.com/mac> — the
   `下载` button serves `sogou_mac.zip` (~186 MB, from `ime.gtimg.com`,
   Sogou's CDN). Seen version 6.25.1.
2. Verify the vendor before running anything:

       unzip -o sogou_mac.zip -d sogou_pkg
       codesign -dvv sogou_pkg/sogou_mac_*/SogouInstaller.app 2>&1 | grep Authority
       # expect: Authority=Developer ID Application: Beijing Sogou
       # Technology Development Co.,Ltd. (DFD88F82SU)

3. Run the installer app and click through. Afterwards a first-run helper
   dialog may appear; AX clicks on system dialogs often don't register —
   pressing Return on the default (highlighted) button does.
4. The input source appears as `com.sogou.inputmethod.sogou.pinyin`. The
   harness enables and selects it itself; no manual enable is needed.

## Install Baidu

1. Download from the official page <https://srf.baidu.com/input/mac.html> —
   `baiduinput_mac.dmg` (~83 MB, from `imeres.baidu.com`). Seen version
   6.0.3.66.
2. Verify the vendor:

       hdiutil attach baiduinput_mac.dmg
       codesign -dvv "/Volumes/<vol>/BaiduInstaller.app" 2>&1 | grep Authority
       # expect: Authority=Developer ID Application: Baidu (China) Co., Ltd
       # (738UU3Y57V)

3. Run the installer.
4. Enabling the source is the one GUI step: the first `ime-drive` run calls
   `TISEnableInputSource("com.baidu.inputmethod.BaiduIM")`, which pops
   "Allow ImeDrive to enable Baidu输入法?" — approve it (Return on the
   default button). Until approved, enabling is a silent no-op and
   `TISSelectInputSource` on the `.pinyin` mode fails with -50; the harness
   falls back to the parent source automatically once the parent is
   enabled. Expected source id afterwards:
   `com.baidu.inputmethod.BaiduIM.pinyin`.

Both installers are universal arm64. Only those two Developer IDs are
trusted vendors.

## Run

One twin per run (see "One twin per fresh engine state" below — do NOT run
all three twins against the same engine state):

    macos/ImeDrive/build/ImeDrive.app/Contents/MacOS/ime-drive \
      --engine <ENGINE> --eval-set data/run3_pool/<TWIN>.jsonl \
      --out data/gui/<ENGINE>/<TWIN>.jsonl --slice test

`--slice test` types only the test share (dev share 0.0905, keyed on the
record hash — identical to `mlime eval rime`). The `--out` file is the
journal: kill and restart at will, records already in it are skipped. A
record over the 20 s budget is written as a failure line, never retried.
~1–2.3 s/record → each twin is well over an hour; the sweep runs
unattended.

- `--cloud-wait-ms N` — minimum settle wait (ms) before accepting so
  network-backed cloud candidates can arrive and update the panel. Defaults
  are engine-specific (`apple` 0, `sogou` 600, `baidu` 500) and recorded in
  the journal's meta line as `cloud_wait_ms`.
- `--key-delay-ms N` — minimum per-keystroke spacing in ms (default `20`),
  preventing trailing-key races against Space commits.
- `--warmup-ms N` — post-select warm-up wait (default `15000` for Sogou,
  `2000` for Apple, `5000` for Baidu) followed by a non-committing `nihao`
  readiness check (`markedLength > 0` and candidate panel visible) before
  record 0.
- `--max-chunk-keys N` — splits long pinyin strings at validated Mandarin
  syllable boundaries into balanced chunks of at most `N` ASCII keys before
  typing (`54` for Sogou/Baidu whose buffer caps at 64 bytes, `90` for Apple
  whose buffer caps near 101 bytes; `0` disables pre-chunking for raw-burst
  stress testing). Each record logs `chunks`, `chunk_boundaries`,
  `chunk_commits`, and `settle_mutations_ms`. Do not lower `N` to `24` as a
  workaround for Sogou's 9-character cloud cap: blind mid-sentence chunking
  splits across word boundaries and drops `>= 10`-character accuracy sharply.
  Report results by length bucket (`<= 9` vs `>= 10` Han characters) instead.
- **Sogou full-stack readiness gates** — after installation Sogou
  asynchronously downloads its on-device generative typing models (~460 MB,
  e.g. `models/gen_*` and `models/lang_*`) and hot/cell dictionaries
  (`sgim_gd_cell.bin`, `sgim_gd_ext.bin`, `sgim_hot_ext.bin`), writes its
  compiled bigram/system-dictionary cache (`*.serdata.bin.*` inside
  `SogouImeKernelResources.bundle/SogouInput`), and queries cloud candidates
  over TLS. `ime-drive` verifies all three at startup without committing any
  text (downloaded models `>= 50 MB`, non-committing bigram probe, and >=2/3
  non-committing cloud-only probes that the offline 452 MB model misses on
  the entire first page), records `readiness_probes` and
  `sogou_kernel_cache` in `meta`, and fails fast if any component is missing
  unless `--allow-unready-models` is explicitly passed. Never delete
  `*.serdata.bin.*` or make `SogouInput.app` read-only.

## One twin per fresh engine state

The three twins are the SAME sentences typed three ways. A committed
sentence lands in the engine's learned dictionary, so on the abbreviated
twin the first letters recall sentences the engine already saw — only the
first twin typed on a fresh engine state is a measurement. Observed: after
eval3 ran, abbreviated record 0 offered that record's own sentence as its first
candidate.

So: one twin per fresh state. Fresh means a fresh VM, or the engine's
learned-word stores deleted and learning off before the twin. Where each
engine learns:

- **apple** — `~/Library/Dictionaries/DynamicPhraseLexicon_zh_Hans.db`
  (SQLite). Fresh = file absent or zero user rows; delete it and log
  out/in (or restart SCIM) to reset.
- **sogou** — `~/Library/Application Support/Sogou/InputMethod/SogouPY/`
  (`sgim_gd_usr.bin`, `sgim_gd_usr_a_bigram.bin`, `sgim_gd_usr_dca_bigram.bin`,
  `sgim_gd_usrbg.bin`, `sgim_gd_s3_usrbg.bin`, `sgim_gd_s4_usrbg.bin`,
  `sgim_gd_cm.bin`) plus `SogouPY.users/CellRecord.dat`. On a fresh VM with no
  committed user text, wait for Sogou's background neural models and cell dicts
  to finish downloading and run `ime-drive` directly without killing Sogou or
  deleting `sgim_gd_usr*` (killing Sogou right after model download was
  observed to silence cloud candidates while leaving local models loaded). Only
  remove those user-learning files when reusing an already-dirty machine.
- **baidu** — `~/Library/Application Support/BaiduInput/userdict/`
  (`usr3user.bin` learned words, `usr3cell.bin*` cells). Fresh = files at
  install-time sizes, `utrc.log` untouched.

The journal's meta line records `engine_state`: the readable preference
domains and each learned file's size/mtime at run start — that snapshot is
what a report uses to say which state produced it.

## Score

    uv run --project python mlime eval gui --engine <ENGINE> \
      --results data/gui/<ENGINE>/$twin.jsonl \
      --eval-set data/run3_pool/$twin.jsonl \
      --out data/gui/reports/<ENGINE>-$twin.json

`eval gui` refuses a results file whose meta `slice` doesn't cover what it
scores (`all` covers any slice; files written before `--slice` existed count
as `all`).

## Per-engine notes

- apple — `com.apple.inputmethod.SCIM.ITABC`, built in. Candidate window is
  a TextInputUI panel owned by the client process; AX exposes every
  candidate plus a leading chrome label (`列表`/`精选`/`list`), so
  `CandidateWindow.normalize` strips leading chrome headers and caps
  `first_page` to the first 10 candidates.
- sogou — engine-process candidate window; clean 5-candidate first page in
  AX.
- baidu — candidate panel exposes NO AX text (custom-drawn): `first_page`
  is always `[]`; `candidate_window` is detected by window-server geometry
  instead. Recorded honestly, not skipped.
