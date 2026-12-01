# Phase 3: widened 9,714-character vocabulary, 4M 27B teacher, and on-policy distillation (2026-12-01)

Issues #361, #366, #191. Phase 2 (`notes/large-teacher-distillation.md`, `s6-soup-3way`) left three
gaps in the shipping key-level student:

1. **Full-pinyin gap to `fused`:** `77.08 / 70.00%` (context on / off) vs `78.73 / 71.85%` (`-1.65 /
   -1.85` points), bounded by the `2M`-example S4 teacher (`76.91%` full dev, `-1.20` behind
   `S4/S5-prelude` on context-absent records).
2. **Vocabulary ceiling (`7,322` emittable characters):** rare CJK characters occurring at least 10
   times in the corpus (`9,714` total, `+2,392` characters) could not be emitted.
3. **Single-letter retroflex initials (#366):** `eval3-abbreviated` and Phase 2 training used
   two-letter `zh`/`ch`/`sh` initials exclusively (`75.5%` of `eval3-abbreviated`), leaving
   real-world single-letter `z`/`c`/`s` abbreviations (`bzd`, `wsm`, `smys`) weak (`15.32%` dev
   top-1 on `s6-soup-3way`).

Phase 3 closes all three in a single staged pipeline while cutting offline teacher-labelling cost by
nearly `4x`: continuing the `Qwen/Qwen3.8-27B` teacher to `4M` examples on the widened `9,714`
inventory with `#366` single-letter initial sampling (`Leg 1`), replacing 27B beam decoding with
two-stage on-policy student beam generation + teacher scoring (`Leg 2`, `400,000` rows in `6.5 h`
vs `21.2 h` in Phase 2), and distilling the widened student with parent-anchored weight souping
(`Leg 3`, `p3-s6-anchor33`).

## Leg 1: widened 9,714-character 4M teacher (`s4p3-4m`)

Continued `Qwen/Qwen3.8-27B` LoRA (`rank = 64, alpha = 128`, `506.9M` trainable parameters) from
`s4-2m/teacher-checkpoint.pt` (`7,322 → 9,714` emittable characters via `emittable-9714.txt`,
`--skip-shards 65`, `--context-dropout 0.20`, `--lr 6e-5`, `--unit-initials 0.50` with
`unit-entries.tsv`, `--typos`, `#366` `single_letter_initials = 0.7`, `batch_size = 32`,
`accumulate = 2`, `31,250` steps = `2,000,000` additional examples, `4M` cumulative).

**4-twin dev gate** (`beam = 8, γ = 1.0`, context on, `1,955` total records):

| dev twin (`n`) | `s4-2m` (`7,322`) top-1 | `s4p3-4m` (`9,714`) top-1 | Δ vs `s4-2m` | `s4p3-4m` top-8 (Δ) | `s4p3-4m` char | `s4p3-4m` MRR@8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full (`498`) | 76.91% (`383`) | **79.32% (`395`)** | **+2.41 (+12)** | **93.17%** (+2.01) | **95.86%** | **0.8511** |
| abbreviated (`475`) | 38.32% (`182`) | **41.68% (`198`)** | **+3.36 (+16)** | **56.42%** (+1.68) | **73.39%** | **0.4775** |
| mixed (`484`) | **53.51% (`259`)** | 51.86% (`251`) | −1.65 (−8) | **72.52%** (+2.69) | 84.12% | **0.5970** |
| `eval3-typo` (`498`) | 54.02% (`269`) | **56.63% (`282`)** | **+2.61 (+13)** | **73.90%** (+2.61) | **87.97%** | **0.6324** |
| **4-twin sum (`1,955`)** | 55.91% (`1,093`) | **57.59% (`1,126`)** | **+1.69 (+33)** | all 4 up `+1.68..+2.69` | all 4 ≥ parent | all 4 up |

- On full dev, `s4p3-4m` passes `S4/S5-prelude` (`78.11%`) by `+1.21` points overall: context-present
  (`n = 393`) reaches **`83.21%`** (`327/393`, `top-8 94.91%`, `+2.29` over both `s4-2m` and
  `S4/S5-prelude`), and context-absent (`n = 105`) lifts from `61.90%` to **`64.76%`** (`68/105`,
  `top-8 86.67%`).
- On abbreviated dev records containing `z`/`c`/`s` (`n = 408`), `s4p3-4m` reaches **`42.89%`**
  top-1 (`175/408`, `top-8 57.60%`).
- Every twin's `top-8` oracle and `MRR@8` rose (`+1.68` to `+2.69` top-8 points), including `mixed`
  (`69.83% → 72.52%`).

## Leg 2: two-stage on-policy labelling (`s4p3-400k`, `400,000` rows)

Instead of running autoregressive 27B beam decoding over 200 shards (`21.2 h` in Phase 2), Leg 2
split labelling into two stages on a single Colab G4 (`RTX PRO 6000 Blackwell 96 GB`):

1. **Stage A (`mlime train generate-beams`, PR #376 `27e65aa`):** four concurrent shard-partitioned
   workers decoded the first `200` interleaved corpus shards (`× 2,000 = 400,000` rows,
   `context_dropout = 0.20`, `unit_initials = 0.50`, `single_letter_initials = 0.7`, `typos = True`)
   through widened `s6-soup-3way` (`7,322 → 9,714` via `allow_widen=True`, so every sentence
   containing any of the `2,392` newly added rare characters is retained with gold in
   `candidates[0]` alongside the old student's real homophone confusions). Completed all `200/200`
   candidate Parquet shards in **`~58 min`** at `~112 rec/s` and `83%–84%` GPU utilisation.
2. **Stage B (`mlime train label-teacher --candidates-dir`):** scored gold + student beams directly
   with `s4p3-4m/teacher-final.pt` (`top_k_t1 = 32`, `batch_records = 16`, `score_batch_size = 64`,
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; an initial `32/128` attempt OOM'd by `25 MB`
   on the longest tail of `bilibili-00000.parquet` and resumed mid-shard cleanly at `16/64` with
   `20.3 GiB` VRAM headroom). Completed all `200/200` shards (`400,000` rows) in **`19,920.3 s`
   (`5.53 h`)** at `~0.050 s/rec` and `90%–99%` GPU utilisation — **`3.8x` faster** than Phase 2's
   `S5-v2` (`21.2 h`).

## Leg 3: widened 9,714 S6 distillation and parent-anchored weight soup

Two `3,125`-step (`400k`-row, `batch_size = 64`, `accumulate = 2`) finalists were trained from
widened `s6-soup-3way` on `s4p3-400k/labels/` (`~42 min` each on G4, mean `81.7%` / median `89%`
GPU utilisation):

- `p3-s6-h1-400k`: `lr = 1.5e-5, t1 = 0.70@1.6 clean, t2 = 2.0@1.5 gf, lm = 0.40`
- `p3-s6-soft-400k`: `lr = 1.0e-5, t1 = 0.60@1.9 clean, t2 = 2.0@1.5 gf, lm = 0.45`

Because `75.5%` (`4,173 / 5,525`) of `eval3-abbreviated` uses two-letter `zh`/`ch`/`sh` initials
while `#366` moved `70%` of Phase 3 abbreviated training mass to single-letter `z`/`c`/`s`, the raw
400k runs gained immediately on full pinyin (`394/360` for `soft`), `abbr-on` (`140`), and
single-letter `z`/`c`/`s` (`+13.9 pp` on `p3-s6-soup-2way`), while losing `5–11` records on
context-off two-letter `abbr-off` and `mixed-off`.

**Parent-anchored weight souping** resolves that trade-off cleanly without retraining: blending
`widened(s6-soup-3way)` (trained on `100%` two-letter `zh`/`ch`/`sh`) with `p3-s6-h1-400k` and
`p3-s6-soft-400k` across the backbone and `7,322` existing character rows while keeping **`100%` of
the trained Phase 3 weights for the `2,392` newly widened rare characters** (never diluting rare
characters with untrained init rows):

**8-section dev gate** (`3,910` records total, beam 8, dev-selected `β`/`γ` per section) and
**`#366` single-letter `z`/`c`/`s` abbreviated dev probe** (`496` records, converting retroflex
initials `zh`/`ch`/`sh` → `z`/`c`/`s`, `β = 2, γ = 1`):

| model (`emittable`) | full (498) on/off | abbr (475) on/off | mixed (484) on/off | typo (498) on/off | dev total (`/3,910`) | Δ vs parent | `#366` `z/c/s` dev on/off (`496`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s6-soup-3way` (`7,322`, parent) | 393 / 358 | 138 / **102** | 207 / 153 | **296** / 258 | `1,905` | `0` | 15.32 / 9.27% (`76 / 46`) |
| `p3-s6-h1-400k` (`9,714`) | 390 / 354 | 138 / 95 | 204 / 143 | **296** / **261** | `1,881` | `−24` | — |
| `p3-s6-soft-400k` (`9,714`) | 394 / **360** | 140 / 91 | 207 / 148 | 293 / 254 | `1,887` | `−18` | — |
| `p3-s6-soup-2way` (`9,714`) | 394 / 358 | 140 / 95 | 205 / 146 | **296** / **261** | `1,895` | `−10` | **29.23 / 17.34%** (`145 / 86`) |
| `p3-s6-anchor50` (`9,714`, `0.50` parent) | 392 / 354 | 138 / **102** | **208** / 155 | 293 / 260 | `1,902` | `−3` | 22.98 / 13.10% (`114 / 65`) |
| **`p3-s6-anchor33` (`9,714`, `⅓` parent + `⅓ h1` + `⅓ soft`)** | **396** / 355 | **144** / 100 | **208** / **157** | 292 / 259 | **`1,911`** | **`+6`** | **27.62 / 14.92%** (`137 / 74`) |

`p3-s6-anchor33` wins the official dev gate at **`1,911 / 3,910`** (`+6` over `s6-soup-3way`, `+25`
over `S4/S5-prelude`) while lifting `#366` single-letter `z`/`c`/`s` abbreviated accuracy by
**`+12.30` points** context-on (`15.32% → 27.62%`, `top-8 24.80% → 40.93%`) and **`+5.65` points**
context-off (`9.27% → 14.92%`, `top-8 15.73% → 24.60%`).

## Official test evaluation (`p3-s6-anchor33`, `9,714` chars, `step 3,125`)

**Sentence top-1 on test** (no word arcs, beam 8, `β ∈ {1, 2, 4, 8}` and `γ ∈ {0.5, 1, 2}` for
typo chosen on dev per section, sum combination, context on / off; `eval_seconds = 2,191.3 s`):

| set (`n`) | `p3-s6-anchor33` (`9,714`) | `s6-soup-3way` (`7,322`) | Δ vs `s6-soup-3way` | `fused` | Δ vs `fused` | `#132` (on) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full (`5,027`) | **77.94 / 71.04** | 77.08 / 70.00 | **+0.86 / +1.04** (+43 / +52) | 78.73 / 71.85 | −0.79 / −0.81 | 77.44 |
| abbreviated (`5,050`) | **32.61** / 19.03 | 31.92 / 19.37 | **+0.69** / −0.34 | 28.42 / 17.27 | **+4.19 / +1.76** | 28.89 |
| mixed (`5,041`) | 41.94 / 30.25 | 42.09 / 30.55 | −0.15 / −0.30 | 38.23 / 29.14 | **+3.71 / +1.11** | 38.42 |
| `eval3-typo` (`5,027`) | **57.05** / 46.95 | 56.61 / 47.26 | **+0.44** / −0.31 (+22 / −16) | — | — | — |

Dev-selected weights for `p3-s6-anchor33`: `β = 2` on full (on/off), `β = 2 / 4` on abbreviated
(on/off), `β = 4` on mixed (on/off), `β = 4, γ = 0.5` on `eval3-typo` (on), and `β = 8, γ = 2` on
`eval3-typo` (off). Top-8 on test (context on / off): **`91.72 / 87.73`** full (`+0.33 / +0.46` vs
`s6-soup-3way`), `46.69 / 28.93` abbreviated, `56.71 / 44.77` mixed, `71.69 / 63.26` `eval3-typo`.
Character accuracy (on / off): **`95.78% / 93.99%`** full (`+0.15 / +0.25`), **`70.99%`** / `56.67%`
abbreviated, `77.53% / 70.16%` mixed, `88.47% / 84.67%` `eval3-typo`. MRR@8 (on / off): **`0.8345 /
0.7752`** full (`+0.0068 / +0.0082`), **`0.3797`** / `0.2275` abbreviated, `0.4768 / 0.3582` mixed,
**`0.6285`** / `0.5344` `eval3-typo`. `0` unanswered records across all 16 sections.

**With `#282` word arcs (`prior = 4`, `5,119` entries active across `9,714` emittable chars, test,
context on / off):**

| section | `p3-s6-anchor33` (no arcs) | `p3-s6-anchor33` + arcs (`π = 4`) | Δ vs no-arcs | Δ vs `s6-soup-3way` + arcs | Δ vs `fused` |
| --- | ---: | ---: | ---: | ---: | ---: |
| full, on / off | 77.94 / 71.04 | **77.94 / 71.04** | 0.00 / 0.00 | **+0.90 / +1.06** | −0.79 / −0.81 |
| abbreviated, on / off | 32.61 / 19.03 | **32.71 / 19.13** | **+0.10 / +0.10** | **+0.71** / −0.24 | **+4.29 / +1.86** |
| mixed, on / off | 41.94 / 30.25 | **41.98 / 30.27** | +0.04 / +0.02 | −0.08 / −0.20 | **+3.75 / +1.13** |

**Knowledge slice** (`ime-knowledge`, test, context on; slice top-1, then idiom entity exact):

| slice (`n`) | `p3-s6-anchor33` (no arcs) | `p3-s6-anchor33` + arcs (`π = 4`) | `s6-soup-3way` (no arcs) | `s6-soup-3way` + arcs | `fused` |
| --- | ---: | ---: | ---: | ---: | ---: |
| full, all entities (`518`) | **79.92%** (`95.80%` exact) | **79.92%** (`95.97%` exact) | 77.80% | 77.41% | 80.12% |
| abbreviated, all (`512`) | 31.84% (`68.89%` exact) | **33.40%** (`73.46%` exact, `z = 2.53`) | 33.20% | 34.38% | 25.59% |
| mixed, all (`522`) | **41.19%** (`75.91%` exact) | **42.34%** (`78.51%` exact, `z = 1.73`) | 41.00% | 41.76% | 37.36% |
| abbreviated, idiom entity exact (`104`) | 52.88% | **77.88%** (`z = 5.10` vs no-arcs) | 53.85% | 74.04% | 52.88% |
| mixed, idiom entity exact (`110`) | 56.36% | **71.82%** (`z = 4.12` vs no-arcs) | 58.18% | 71.82% | 58.18% |

On full knowledge, `p3-s6-anchor33` jumps **`+2.12` points** over `s6-soup-3way` (`77.80% → 79.92%`,
within `0.20` points of `fused`), reaching `100.00%` entity exactness on `internet` and
`organisation` and `99.45%` on `place`. On abbreviated knowledge with `#282` arcs, `organisation`
reaches `100.00%` (`+12.50` over `s6-soup-3way`'s `87.50%`) and `idiom` entity exact reaches
**`77.88%`** (`+3.84` over `s6-soup-3way + arcs`).

**Ambiguity slice** (`ime-ambiguity`, test, context on, no arcs; `p3-s6-anchor33` then
`s6-soup-3way`): sentence top-1 **`77.55%` / `76.54%`** full (`1,880`, `+1.01`), **`32.23%` /
`31.91%`** abbreviated (`1,902`, `+0.32`), `40.80% / 41.17%` mixed (`1,897`). Confusable characters:
**`95.85%` / `95.72%`** full (`他/她/它` `84.19%`, `的/地/得` **`97.30%`** vs `97.15%`), `82.64% /
82.64%` abbreviated, `84.42% / 86.61%` mixed.

## Core ML export and M1 ANE latency (`9,714` widened head)

Exported `p3-s6-anchor33` (`step 3,125`, `9,714` emissions, `741` tensors) on Apple silicon via
`mlime export keys` and `mlime-coreml convert`: all 10 Core ML functions (`ctx_64`, `prelude_64`,
`keys_{16,32,64,128}`, `tree_{32,64,128,256}`) passed verification with **`0` failing checks** and
`0` main ops off Neural Engine (`mlime-keys-coreml-p3.tar.zst`, **`686 MB`**, only `+6 MB` over the
`7,322`-char bundle; `sha256 = 0683aab122076b9d919c8246b8e4dbc2ac74e9de6f7a3d2d1880c4f4a3fd6a17`).

Replaying `eval3` dev on a Mac mini M1 8 GB (`498` records, `14,625` keystrokes, context on,
`β = 2, γ = 1, sum`, `0` records too long):

| engine | median | p95 | max | phys footprint | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`p3-s6-anchor33` (`9,714`, Core ML ANE)** | **33.46 ms** | **72.41 ms** | 206.63 ms | **159 MB** | 363 MB |
| `s6-soup-3way` (`7,322`, Core ML ANE) | 29.29 ms | 63.92 ms | 153.27 ms | 148 MB | 364 MB |
| `#216 §8` target | ≤ 109 ms | ≤ 236 ms | — | — | — |
| `fused` (M1 product) | 130.6 ms | 270.8 ms | 3,450 ms | 1.32 GB | 2.89 GB |

- Widening the emission head by `+32.7%` (`7,322 → 9,714`) adds only `+4.17 ms` median (`+8.49 ms`
  p95) and `+11 MB` physical footprint, remaining **`3.3x` faster than the `#216 §8` budget** and
  **`3.9x` faster / `8.3x` smaller** than `fused`.
- By typed length (median / p95): `1–4` `18.97 / 44.62 ms`, `5–8` `23.41 / 31.20 ms`, `9–16`
  `29.96 / 42.15 ms`, `17–24` `37.74 / 52.91 ms`, `25–32` `47.84 / 66.84 ms`, `33–48`
  `56.83 / 83.26 ms`, `49–64` `75.66 / 115.13 ms`, `65+` `90.26 / 140.40 ms`. Cold open `53.59 s`,
  warmup `0.559 s`, `83,156` tree calls, speculated row share `79.7%`.
- **FP16 ANE vs GPU BF16 parity:** `496 / 498` (`99.60%`) exact top-1 match against the PyTorch
  GPU reference dump (2 near-tie FP16 flips: record `820` `吓退恩佐啊哈哈哈` vs `吓退恩佐哈哈哈`,
  record `3829` `靠近广场的位置是家具展区` vs `靠近广场的位置是家居展区`).

## Compute ledger and archives

All Phase 3 GPU legs ran on Colab G4 (`RTX PRO 6000 Blackwell 96 GB`, `~9 CU/h`):

- **Leg 1 (`s4p3-4m` widened 27B teacher, `31,250` steps, 2 legs):** `24.0 h` (Leg 1a, `98%–100%`
  GPU util) + `5.27 h` (Leg 1b + 4-twin dev gate, `96%–100%` GPU util) = **`29.3 h` (`~264 CU`)**.
- **Leg 2 (`s4p3-400k` on-policy Stage A + Stage B, `200` shards / `400,000` rows):** `0.97 h`
  Stage A (`83%–84%` GPU util) + `5.53 h` Stage B (`90%–99%` GPU util) = **`6.5 h` (`~59 CU`)**.
- **Leg 3 (2× 400k widened S6 finalists + anchored soups + `#366` probe + 16-section test & `#282`
  arcs eval):** **`2.7 h` (`~24 CU`)**, training mean `81.7%` / median `89%` GPU util.
- **Total Phase 3:** **`~38.5 h` (`~347 CU`)**.
- **Archives (`lexoliu/mlime-resume`):**
  - Teacher: `mlime-teacher-qwen27b/s4p3-4m/{teacher-final.pt,emittable-9714.txt,metrics.jsonl,gpu.csv,dev-gate/*}`
  - On-policy labels: `mlime-distill-labels/s4p3-400k/{candidates/*.parquet,labels/*.parquet,leg2_summary.json,gpu.csv}`
  - Final student & Core ML: `final/mlime-e2e-keys-s6-p3/{run/checkpoint-final.pt,emittable-9714.txt,dev-gate-anchored-summary.json,full-test-summary.json,eval-dumps-and-reports.tar.gz,eval/**,coreml/mlime-keys-coreml-p3.tar.zst,coreml/mlime-keys-coreml-p3.tar.zst.sha256,coreml/verification.json}`

## Reproduce

```sh
# 1. Leg 1: widened 9,714 Qwen3.8-27B teacher continuation (2M examples, commit 1c87fc3+)
mlime train teacher \
  --init-from mlime-teacher-qwen27b/s4-2m/teacher-checkpoint.pt \
  --data-dir /tmp/corpus --labels /tmp/corpus/labels \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json \
  --syllables crates/ime-pinyin/data/syllables.txt \
  --emittable emittable-9714.txt --out /tmp/s4p3_out \
  --typos --unit-initials 0.50 --unit-lexicon unit-entries.tsv \
  --context-dropout 0.20 --batch-size 32 --accumulate 2 \
  --max-steps 31250 --lr 6e-5 --lora-rank 64 --lora-alpha 128.0 --skip-shards 65

# 2. Leg 2 Stage A (4 concurrent shard-partitioned workers, commit 27e65aa) + Stage B
mlime train generate-beams \
  --checkpoint final/mlime-e2e-keys-s6-distill/run/checkpoint-final.pt \
  --data-dir /tmp/corpus --labels /tmp/corpus/labels --out /tmp/candidates \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv --emittable emittable-9714.txt \
  --typo-table crates/ime-pinyin/data/typo.json --syllables crates/ime-pinyin/data/syllables.txt \
  --typos --unit-initials 0.50 --unit-lexicon unit-entries.tsv --context-dropout 0.20 \
  --beam 8 --top-k 8 --beta 2.0 --gamma 1.0 --sum --token-budget 8192 \
  --batch-records 256 --max-per-shard 2000

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True mlime train label-teacher \
  --adapter s4p3-4m/teacher-final.pt --candidates-dir /tmp/candidates --out /tmp/labels \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv --emittable emittable-9714.txt \
  --top-k-t1 32 --batch-records 16 --score-batch-size 64 --max-per-shard 2000

# 3. Leg 3: widened 9,714 S6 finalists (h1 + soft) -> parent-anchored 3-way soup (p3-s6-anchor33)
mlime train distill-keys \
  --init-from final/mlime-e2e-keys-s6-distill/run/checkpoint-final.pt \
  --emittable emittable-9714.txt --labels-dir /tmp/labels --out /tmp/p3_h1 \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json --syllables crates/ime-pinyin/data/syllables.txt \
  --charlm-teacher charlm-transformer-s1.pt \
  --base-lr 1.5e-5 --new-lr 1.5e-5 --batch-size 64 --accumulate 2 --max-steps 3125 \
  --ctc-weight 1.0 --ce-weight 0.30 --t1-weight 0.70 --t1-temperature 1.6 \
  --t1-clean-only --no-t1-gold-first --t2-weight 2.0 --t2-scale 1.5 --t2-gold-first \
  --mix-shards 16 --rank-t3-weight 0.0 --rank-online-weight 0.05 \
  --lm-weight 0.40 --lm-scale 0.6 --pool-batches 32 --prefetch-batches 8

# 4. Core ML export and M1 ANE replay
mlime export keys final/mlime-e2e-keys-s6-p3/run/checkpoint-final.pt \
  --out /tmp/p3_bundle --char-table crates/ime-pinyin/data/char_pinyin.tsv
mlime-coreml convert --bundle /tmp/p3_bundle --work-dir /tmp/p3_coreml
ime-cli replay-keys --model /tmp/p3_coreml/models --units cpu-and-neural-engine \
  --eval-set data/run3_pool/eval3.jsonl --slice dev --dev-share 0.0905 \
  --beta 2.0 --gamma 1.0 --combine sum --beam 8 --top-k 8 --out m1-replay-dev.json
```

## Next

- `final/mlime-e2e-keys-s6-p3` (`p3-s6-anchor33`, `9,714` emittable characters, `33.46 / 72.41 ms`
  on M1 ANE) replaces `s6-soup-3way` as the shipping key-level checkpoint: `+0.86 / +1.04` on full
  pinyin (halving the gap to `fused` while running `3.9x` faster and `8.3x` smaller), `+0.69`
  (`+0.71` with arcs) on abbreviated context-on (`+4.29` over `fused`), `+0.44` on `eval3-typo`
  context-on, `+2.12` on full knowledge, `+12.30 / +5.65` on `#366` single-letter `z`/`c`/`s`
  abbreviations, and `+2,392` newly emittable rare characters.
- Stage the verified `p3-s6-anchor33` Core ML bundle into `MlIme.app` once approved, and run the
  calibrated 5,000-record macOS 26.6.2 commercial baseline sweep (#371) so commercial and Phase 3
  product numbers sit side by side under the length-bucket protocol.
