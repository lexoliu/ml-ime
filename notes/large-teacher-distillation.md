# Phase 2 large teacher pilot: Qwen3.8-27B LoRA S3 (2026-11-22, #191, #328)

## Verdict

The 200k-example LoRA pilot (`S3`, `3,125` steps, `364317b`) of `Qwen/Qwen3.8-27B` (`Qwen3_5ForCausalLM`, `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) already surpasses the best Phase 1 shipping model `S4/S5-prelude` (`10M+` training examples) on both **abbreviated** (`31.79%` vs `28.42%`, **`+3.37` points**, `+16` records) and **mixed** (`43.39%` vs `42.98%`, **`+0.41` points**, `+2` records) dev slices after seeing only `0.04` epochs of data.

On **full pinyin**, S3 trails `S4/S5-prelude` on dev (`73.29%` vs `78.11%`, `−4.82` points, `−24` records). Error analysis on `eval-full-dev.jsonl` isolates the primary cause: feeding raw full-pinyin strings directly into Qwen's multilingual BPE splits them into arbitrary English/multilingual subwords (`mageqiujiganfakeyidea` → `['mage', 'qi', 'uj', 'igan', 'fake', 'y', 'idea']`), causing accuracy to collapse on long keystrokes:

- `16–25` keys (`n = 169`): **`80.47%`** top-1 (`136 / 169`), `89.35%` top-8 — already above both `S4/S5-prelude` and `fused`.
- `26–35` keys (`n = 127`): `76.38%` top-1 (`97 / 127`), `87.40%` top-8.
- `36–50` keys (`n = 84`): `73.81%` top-1 (`62 / 84`), `80.95%` top-8.
- `51–200` keys (`n = 47`): **`48.94%`** top-1 (`23 / 47`), `70.21%` top-8.

Every lowercase ASCII letter `'a'..'z'` is already a single contiguous token (`64..89`) in Qwen 3.8's vocabulary. Switching `encode_prompt` to encode `keys` **one ASCII letter per token** (while keeping `context` in Qwen's canonical BPE) eliminates BPE subword mangling cleanly before S4's `2M`-example fine-tune.

## S3 dev gate (`eval3` dev, context on, beam 8)

| set | Qwen3.8-27B S3 (200k) | S4/S5-prelude (10M+) | S3 − S4/S5-prelude | S3 top-8 | S3 char acc | S3 MRR@8 |
| --- | --- | --- | --- | --- | --- | --- |
| full (`498`) | `73.29%` (`365/498`) | `78.11%` (`389/498`) | `−4.82` (`−24`) | `85.94%` | `93.50%` | `0.7834` |
| abbreviated (`475`) | **`31.79%`** (`151/475`) | `28.42%` (`135/475`) | **`+3.37`** (`+16`) | `45.89%` | `66.69%` | `0.3718` |
| mixed (`484`) | **`43.39%`** (`210/484`) | `42.98%` (`208/484`) | **`+0.41`** (`+2`) | `59.30%` | `78.42%` | `0.4949` |

`0` unanswered records across all three sets. On full pinyin dev, records with context (`n = 393`) reach `77.61%` (`305/393`); records without context (`n = 105`) are at `57.14%` (`60/105`).

## Architecture and measured G4 throughput

- **Model**: frozen `bf16` `Qwen/Qwen3.8-27B` (64 layers: 48 `linear_attention` + 16 `full_attention`, `hidden_size = 5120`, `intermediate_size = 17408`) + LoRA (`rank = 64, alpha = 128`, 400 adapted projections across all attention and MLP layers) + `1,992` trainable residue input embedding rows + dedicated `(7323, 5120)` `emit_head` (`482,851,840` trainable parameters).
- **Kernels**: `flash-linear-attention` prebuilt wheel installed (`chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule` active); `causal-conv1d` fell back to PyTorch reference.
- **Training (`G4`, RTX PRO 6000 Blackwell 96 GB, `batch_size = 16, accumulate = 4`, gradient checkpointing)**:
  - `3,125` steps (`200,000` examples) in `13,701.76 s` (`3.81 h`, mean **`4.385 s/step`**).
  - Sustained **`97%–99%` GPU utilisation**, `541–560 W`, `61.3–63.6 / 97.9 GB` VRAM.
  - Loss fell from `4.7520` (step 1) to `0.2051` (step 3,125).
  - Compact resumable checkpoint (`teacher-checkpoint.pt`, `5.80 GB` with AdamW state) published every 250 steps and final checkpoint archived at `lexoliu/mlime-resume/mlime-teacher-qwen27b/s3-200k/teacher-final.pt`.
- **Batched lattice-constrained beam-8 evaluation (`G4`)**:
  - `~0.91 s/record` (`~7.5 min` per dev twin, `~23 min` total for all 3 twins = `1,457` records), `78%–86%` GPU utilisation, `54.2 GB` VRAM.
- **Total S3 wall time and cost**: `~4.22 h` on G4 (~**38 CU** at ~9 CU/h).

## S4 optimisations and updated budget

Before launching S4 (`2M` examples = `31,250` steps, seeded from `s3-200k/teacher-final.pt` via `--init-from` so pilot weights are inherited):

1. **One keystroke per token**: `encode_prompt` encodes `context` with canonical BPE and `keys` one ASCII letter per token (`a..z` → `64..89`), removing English BPE subword mangling on long full-pinyin strings.
2. **BF16 LoRA compute**: `TeacherLoraLinear` keeps `lora_a` and `lora_b` master weights in `fp32` for AdamW while casting the small rank-64 factors to `x.dtype` (`bf16`) in `forward`, avoiding 400× per-layer `[B, T, 17408]` activation casts to `fp32`.
3. **Rolling shuffle buffer (`4096`)**: smooths cross-shard source mixing per batch instead of shard-by-shard loss oscillation.
4. **Larger micro-batch + H100 throughput check**: increase micro-batch to `batch_size = 32, accumulate = 2` (halving 54 GB weight reads per update) and measure **H100 (80 GB HBM3, 3.35 TB/s)** vs **G4** directly from S3's checkpoint (keeping the winning leg's steps), then run S4 to `2M` examples on the faster card.

At S3's unoptimised G4 rate (`4.385 s/step`), `31,250` steps would take `38.1 h` (`~343 CU`); with BF16 LoRA + `batch_size = 32` + H100's 2× HBM3 bandwidth, target is `~2.0–2.5 s/step` (`~17–22 h`).

## Reproduce

```sh
mlime train teacher \
  --data-dir /tmp/s3_data/corpus --labels /tmp/s3_data/corpus/labels \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json \
  --unit-initials 0.50 --unit-lexicon data/lexicon/knowledge.tsv \
  --out /tmp/s3_out --batch-size 16 --accumulate 4 --max-steps 3125 \
  --checkpoint-every 250 --log-every 10 --lr 1e-4 \
  --lora-rank 64 --lora-alpha 128.0 --context-dropout 0.30 --seed 0
```

---

# Phase 2 teacher S4: Qwen3.8-27B 2M-example LoRA with one-letter keys (2026-11-24, #191, #335)

## Verdict

Scaling `Qwen/Qwen3.8-27B` LoRA to `2,000,000` examples (`31,250` steps, `04f1f6a`, `S4`, evaluated from the archived `step 31,000` checkpoint where `lr = 1.71e-8`) with one-letter key encoding, BF16 LoRA compute, rolling 4,096 shuffle buffer, and length-bucketed microbatches (#336) lifts every clean dev twin sharply over S3:

- **Abbreviated (`475`)**: **`38.32%`** top-1 (`182/475`, top-8 `54.74%`), **`+6.53` points** over S3 (`31.79%`) and **`+9.89` points** (`+47` records, `+79 / −32`) ahead of the best Phase 1 shipping model `S4/S5-prelude` (`28.42%`).
- **Mixed (`484`)**: **`53.51%`** top-1 (`259/484`, top-8 `69.83%`), **`+10.12` points** over S3 (`43.39%`) and **`+10.54` points** (`+51` records, `+86 / −35`) ahead of `S4/S5-prelude` (`42.98%`).
- **Full (`498`)**: **`76.91%`** top-1 (`383/498`, top-8 **`91.16%`**), **`+3.61` points** (`+18` records) and `+5.22` top-8 points over S3 (`73.29% / 85.94%`). On context-present records (`n = 393`), S4 ties `S4/S5-prelude` exactly at **`80.92%`** (`318/393`, top-8 `94.40%`), while the `−1.20`-point (`−6` records) overall delta sits entirely on context-absent records (`61.90%` vs `67.62%`, `n = 105`), where `S4/S5-prelude` has seen `12M+` training examples across all shards vs S4's `2M`. Record-level complementarity on full dev is wide: S4 solves `41` records `S4/S5-prelude` misses (chiefly semantic and world-knowledge disambiguations) against `47` solved only by `S4/S5-prelude`, for a combined union of **`86.35%`** (`430/498`).
- **Long full-pinyin fix**: one-letter key encoding raises every length bucket over S3 (`16–25` keys `80.47% → 83.43%`, `26–35` keys `76.38% → 79.53%`, `36–50` keys `73.81% → 76.19%` — `+1.19` above `S4/S5-prelude`, and `51–200` keys `48.94% → 55.32%` top-1 / `70.21% → 82.98%` top-8).
- **Eval3-typo (`498`)**: `54.02%` top-1 (`269/498`, top-8 `71.29%`) at fixed `γ = 1.0` (`S4/S5-prelude` `57.83%` at dev-selected `γ = 0.5`; union `66.27%`).

## S4 dev gate (`eval3` dev, context on, beam 8, `γ = 1.0`)

| set (`n`) | Qwen3.8-27B S4 (`step 31,000`) | S3 (200k) | S4 − S3 | S4/S5-prelude (10M+) | S4 − prelude | S4 top-8 | S4 char acc | S4 MRR@8 | union (S4 ∪ prelude) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full (`498`) | `76.91%` (`383/498`) | `73.29%` | `+3.61` (`+18`) | `78.11%` (`389/498`) | `−1.20` (`−6`) | `91.16%` | `95.13%` | `0.8277` | `86.35%` (`430/498`) |
| full, context present (`393`) | **`80.92%`** (`318/393`) | `77.61%` | `+3.31` (`+13`) | `80.92%` (`318/393`) | `0.00` (`0`) | `94.40%` | `96.75%` | `0.8651` | — |
| full, context absent (`105`) | `61.90%` (`65/105`) | `57.14%` | `+4.76` (`+5`) | `67.62%` (`71/105`) | `−5.71` (`−6`) | `79.05%` | `88.93%` | `0.6876` | — |
| abbreviated (`475`) | **`38.32%`** (`182/475`) | `31.79%` | **`+6.53`** (`+31`) | `28.42%` (`135/475`) | **`+9.89`** (`+47`) | `54.74%` | `72.61%` | `0.4435` | `45.05%` (`214/475`) |
| mixed (`484`) | **`53.51%`** (`259/484`) | `43.39%` | **`+10.12`** (`+49`) | `42.98%` (`208/484`) | **`+10.54`** (`+51`) | `69.83%` | `84.12%` | `0.5946` | `60.74%` (`294/484`) |
| eval3-typo (`498`) | `54.02%` (`269/498`) | — | — | `57.83%` (`288/498`, `γ=0.5`) | `−3.82` (`−19`) | `71.29%` | `86.94%` | `0.6056` | `66.27%` (`330/498`) |

`0` unanswered records across all four sets. Full-pinyin dev accuracy by keystroke length (S4 vs S3 vs `S4/S5-prelude`):

| keystrokes (`n`) | S4 top-1 | S4 top-8 | S3 top-1 | S4/S5-prelude top-1 | S4 − S3 | S4 − prelude |
| --- | --- | --- | --- | --- | --- | --- |
| `1–15` (`71`) | `71.83%` (`51/71`) | `92.96%` | — | `74.65%` (`53/71`) | — | `−2.82` |
| `16–25` (`169`) | `83.43%` (`141/169`) | `92.90%` | `80.47%` | `83.43%` (`141/169`) | `+2.96` | `0.00` |
| `26–35` (`127`) | `79.53%` (`101/127`) | `92.13%` | `76.38%` | `79.53%` (`101/127`) | `+3.15` | `0.00` |
| `36–50` (`84`) | **`76.19%`** (`64/84`) | `89.29%` | `73.81%` | `75.00%` (`63/84`) | `+2.38` | **`+1.19`** |
| `51–200` (`47`) | `55.32%` (`26/47`) | `82.98%` | `48.94%` | `65.96%` (`31/47`) | `+6.38` | `−10.64` |

## Training run and batched decode throughput

- **Training (`G4`, RTX PRO 6000 Blackwell 96 GB, `04f1f6a`, `batch_size = 32, accumulate = 2`, gradient checkpointing, length bucketing #336)**:
  - H100 runtimes were unavailable on Colab capacity (503) at leg start, so both legs ran on G4 (`~9 CU/h`).
  - **Leg 1**: steps `1–25,000` in `82,103.1 s` (`22.81 h`, **`3.284 s/step`**).
  - **Leg 2**: resumed from `step 25,000`, finished steps `25,001–31,250` in `20,290.5 s` (`5.64 h`, **`3.247 s/step`**).
  - **Total training time**: `102,393.6 s` (`28.44 h`, **`~256 CU`** on G4) — `25%` faster per step than S3 (`4.385 → 3.277 s/step`), with mean padding efficiency `pad_eff = 0.928` (`0.921–0.939`) and `98%–100%` GPU utilisation.
  - Loss fell from `0.4525` (step 1, initialised from `s3-200k/teacher-final.pt`) to `0.1855` at `step 31,000` (`lr = 1.71e-8`) and `0.1997` at `step 31,250` (`lr = 0.0`).
  - Archived checkpoint: `lexoliu/mlime-resume/mlime-teacher-qwen27b/s4-2m/teacher-checkpoint.pt` (`step 31,000 / 31,250`, `5.80 GB`).
- **Batched multi-record decode (`G4`, `98600da`, #338 + #344)**:
  - Span-vectorised `_SpanLattice`, left-padded multi-record prefill/decode (`batch_records = 16`, up to `128` active beams), and `consume=True` in `_select_cache_rows` (#344, halving decode cache VRAM to **`75.2 / 97.9 GB`** — fitting both 80 GB H100 and 96 GB G4) cut evaluation wall time by **6–7×** over S3 (`0.91 s/record`):
    - `full` dev (`498`): `99.3 s` (`0.199 s/record`, includes first-batch JIT warmup)
    - `abbr` dev (`475`): `64.9 s` (`0.137 s/record`)
    - `mixed` dev (`484`): `68.8 s` (`0.142 s/record`)
    - `typo` dev (`498`): `72.6 s` (`0.146 s/record`)
  - All four dev twins (`1,955` records total) completed in **`306 s` (`5.1 min`)** at `90%–96%` GPU utilisation.

## Updated S5 offline labelling budget

At the measured `98600da` G4 throughput (`~0.14–0.16 s/record` beam-8 decode plus `~0.03–0.04 s/record` prefix-reusing batched T1/T2 scoring = `~0.18–0.20 s/record`):

- `200,000` labelled examples (`100` interleaved shards × `2,000` rows): **`~10–11 h` on G4 (`~95 CU`)**, or **`~5–6 h` on H100**.
- `400,000` labelled examples (`200` interleaved shards × `2,000` rows): **`~20–22 h` on G4 (`~190 CU`)**, or **`~10–12 h` on H100**.
- Mid-shard `.part-*.parquet` checkpointing every `1,000` rows and per-shard resumability let S6 (`mlime train distill-keys`, `~15–20 min` per run) evaluate the first `100` shards (`200k` examples) before deciding whether to label the second `200k`.

## Reproduce S4

```sh
mlime train teacher \
  --data-dir /tmp/s4_data/corpus --labels /tmp/s4_data/corpus/labels \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json \
  --init-from s3-200k/teacher-final.pt \
  --unit-initials 0.50 --unit-lexicon data/lexicon/knowledge.tsv \
  --out /tmp/s4_out --batch-size 32 --accumulate 2 --max-steps 31250 \
  --checkpoint-every 500 --log-every 20 --lr 1e-4 \
  --lora-rank 64 --lora-alpha 128.0 --context-dropout 0.30 \
  --shuffle-buffer 4096 --seed 0
```

---

# Phase 2 S5 offline labelling and S6 distillation into the shipping model (2026-11-28, #191, #335)

## Verdict

Offline distillation of the `Qwen/Qwen3.8-27B` LoRA S4 teacher (`step 31,000`, `400,000` clean `KeySampleBuilder` examples in `S5-v2`) into the shipping key-level student (`S4/S5-prelude` parent, `mlime-e2e-keys-s6-distill`, equal 3-way weight soup `s6-soup-3way` at `748a31b`) lifts the shipping model across abbreviated, mixed, context-off full pinyin, and the world-knowledge slice while holding typo accuracy and M1 Core ML ANE latency unchanged.

- **Test sentence top-1 (no arcs, context on / off, beam 8, dev-selected weights):**
  - **Abbreviated (`5,050`):** **`31.92% / 19.37%`** (`+0.47 / +0.26` over `S4/S5-prelude`, **`+3.50 / +2.10`** above `fused`); with `#282` word arcs (`π = 4`), **`32.00% / 19.37%`** (**`+3.58 / +2.10`** above `fused`).
  - **Mixed (`5,041`):** **`42.09% / 30.55%`** (`+0.21 / +0.73` over `S4/S5-prelude`, **`+3.86 / +1.41`** above `fused`); top-8 with context reaches `58.96%` (`+0.92`) and character accuracy reaches `78.57%` (`+0.67`).
  - **Full (`5,027`):** `77.08% / 70.00%` (`−0.04 / +0.46` vs `S4/S5-prelude`, character accuracy with context `95.51% → 95.63%`, `−1.65 / −1.85` vs `fused`).
  - **`eval3-typo` (`5,027`):** `56.61% / 47.26%` (`0.00 / −0.08` vs `S4/S5-prelude`).
- **World-knowledge slice (`ime-knowledge`, test, context on, no arcs):** abbreviated slice top-1 rises **`30.08% → 33.20%`** (`+3.12`, `22` gained vs `6` lost, `z = 3.02`), entity exact rises `67.84% → 70.65%` (`z = 2.83`), and character accuracy rises `70.96% → 73.27%` (`z = 3.93`) with every category (`idiom`, `internet`, `organisation`, `person`, `place`) gaining or tying. Even without `#282` word arcs, abbreviated idiom entity exact (`53.85%`) already clears `fused` (`52.88%`) and mixed idiom entity exact (`58.18%`) matches `fused`. Adding `#282` word arcs (`π = 4`) lifts abbreviated knowledge top-1 to **`34.38%`** (`+8.79` above `fused`) and idiom entity exact to `74.04%` (`z = 4.58`).
- **M1 Core ML ANE latency (`Mac mini M1 8 GB`):** identical architecture and tensor shapes to `S4/S5-prelude`; all 10 Core ML functions pass Neural Engine verification with `0` failing checks, replaying `eval3` dev (`14,625` keystrokes) at **`29.29 ms`** median / **`63.92 ms`** p95 (`148 MB` phys footprint, `364 MB` peak RSS) — 3.7× under the `#216 §8` gate (`≤ 109 / 236 ms`).

Full-pinyin context-on test remains `1.65` points below `fused` (`77.08%` vs `78.73%`), matching the ceiling of the `2M`-example S4 teacher itself (`76.91%` on full dev, `−1.20` under `S4/S5-prelude` due to its context-absent gap) whereas the teacher led by `+9.89` on abbreviated and `+10.54` on mixed.

## S5 offline labelling: S5-v1 diagnosis and clean S5-v2 (`400,000` rows)

Offline labelling (`mlime train label-teacher`, `d2c8fe2` #339, `71db79f` #347) emits Parquet shards containing per-position top-32 teacher log-probabilities (`T1`), teacher sequence scores over the gold and 8 teacher-beam candidates (`T2`), and teacher-beam negatives (`T3`).

1. **S5-v1 (`100` interleaved shards, `200,000` rows, `s5-labels/`):** ran with `SampleBuilder` before #349. Auditing the emitted Parquet rows revealed two distribution mismatches against the student's `KeySampleBuilder` training pipeline: missing `unit-entries.tsv` initial-only unit samples and legacy `SampleBuilder` typo/lattice handling.
2. **S5-v2 (`200` interleaved shards, `400,000` rows, `s5-labels-v2/`, `69b9f1a` #351 + `748a31b` #356):** switched teacher streaming and labelling onto `KeySampleBuilder` with `unit-entries.tsv` (`--typos --unit-initials 0.5 --context-dropout 0.25`, `0.00%` illegal rows, `33.8%` typo rows). Two resumable G4 legs (`100` shards × `2,000` rows each, `batch_records = 16`, `score_batch_size = 64`) labelled all `400,000` rows at `~0.19–0.20 s/record` (`~10.6 h` per 100-shard leg, `~92%` GPU utilisation, `~95 CU` per leg, `980 MB` compressed Parquet).

## S6 distillation recipe and dev ablations

Initial S6 runs (`t1-only`, `ablb`) regressed sharply on dev (`1,773` and `1,841` vs parent `1,886/3,910`). Four fixes isolated the causes and built the final recipe:

1. **Unified residual T2 + on-policy beam MMI + Char-LM calibration (#350, PR #352 `5347d94`):** matching teacher sequence scores as a residual over the student's online beam (`--rank-online 0.05`) while retaining the frozen 60M Char-LM transition calibration prevented transition-scale drift and typo collapse (`1,841 → 1,898` on S5-v1, `able` and `s6-ablg`).
2. **Spawned multiprocessing prefetcher and vectorised `min_cost_span_ends` (#353, PR #354 `60d5aaa`):** cut 200k-example S6 training time on G4 from `1,844 s` to `1,211 s` (`~0.77 s/step`, `34%` faster) while raising GPU utilisation.
3. **Agreement-gated T1/T2 and cross-shard Parquet mixing (#355, PR #356 `748a31b`):** running ungated `s6-ablg` on `S5-v2` regressed to `1,871` (`−15` vs parent) because S4 trails `S4/S5-prelude` on `eval3-typo` (`54.02%` vs `57.83%`), causing teacher `T2` errors to spike on `S5-v2`'s `33.8%` `KeySampleBuilder` typo rows (`net = −6` flips on a parent-vs-teacher zero-shot check vs `+13` on `S5-v1`). Adding `--t2-gold-first` (gates `T2` KL on rows where the teacher ranks gold first, guaranteeing zero harmful flips), `--t1-clean-only` (masks `T1` KL off on typo rows while restoring full `(ce + t1) × gold_ce`), `--mix-shards 16` (eliminating per-shard source oscillation), and lowering the 60M Char-LM weight (`1.0 → 0.35–0.45`) so the 27B teacher dominates lifted `S5-v2` dev from `1,871 → 1,904` (`+33` hits, `s6-v2-h1-200k`).
4. **Equal 3-way weight soup (`s6-soup-3way`):** averaging the weights of `s6-v2-h1-400k` (`394/359` full, `208` mixed-on), `s6-v2-soft-400k` (`395/358` full, `262` typo-off), and `s6-v2-h1-200k` (`139/104` abbr, `208/155` mixed) from the same parent basin achieved the best dev total (**`1,905 / 3,910`**, `+19` over `S4/S5-prelude`) without losing the 400k full-pinyin gains or the 200k abbreviated/mixed gains.

**Dev gate across S6 ablations** (records right on `eval3` dev, `3,910` total across 8 sections, beam 8, dev-selected weights per section):

| run | data / steps | key recipe settings | full (498) on/off | abbr (475) on/off | mixed (484) on/off | typo (498) on/off | total (/3,910) | Δ parent |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S4/S5-prelude` | 2.32M (parent) | baseline | 389 / 356 | 135 / 99 | 208 / 153 | 288 / 258 | `1,886` | `0` |
| `t1-only` | S5-v1 200k / 1,562 | `lr=1e-5, t1=0.5, t2=0`, no rank | 387 / 353 | 131 / 94 | 197 / 148 | 253 / 210 | `1,773` | `−113` |
| `ablb` | S5-v1 200k / 1,562 | `t1=0.5, t2=1.0@0.6, rank_t3=0.05` | 390 / 360 | 134 / 97 | 202 / 148 | 272 / 238 | `1,841` | `−45` |
| `ablc` | S5-v1 200k / 1,562 | #350 online MMI, `t2=1.0@1.0`, `lm=0` | 391 / 360 | 131 / 100 | 197 / 145 | 275 / 244 | `1,843` | `−43` |
| `abld` | S5-v1 200k / 1,562 | decoder-only, `lr=2e-5`, `lm=0` | 388 / 354 | 137 / 98 | 201 / 146 | 277 / 248 | `1,849` | `−37` |
| `able` | S5-v1 200k / 1,562 | `lr=1e-5, t1=0.5@1.9, t2=1.0@0.6, lm=1.0` | 390 / 355 | 135 / 104 | 203 / 156 | 294 / 261 | `1,898` | `+12` |
| `s6-ablf` | S5-v1 200k / 1,562 | `lr=2e-5, t1=0.75@1.25, t2=1.5@0.8, rank_t3=0.025` | 392 / 356 | 129 / 99 | 205 / 154 | 292 / 260 | `1,887` | `+1` |
| `s6-ablg` | S5-v1 200k / 1,562 | `lr=1.5e-5, t1=0.55@1.9, t2=1.5@0.8, lm=1.0` | 391 / 359 | 133 / 101 | 203 / 151 | 296 / 264 | `1,898` | `+12` |
| `s6-ablg-ep2` | S5-v1 200k / 3,125 | 2 epochs over S5-v1 | 388 / 357 | 131 / 101 | 200 / 152 | 294 / 265 | `1,888` | `+2` |
| `s6-v2-200k` | S5-v2 200k / 1,562 | ungated `s6-ablg` on S5-v2 | 391 / 355 | 134 / 100 | 198 / 148 | 291 / 254 | `1,871` | `−15` |
| `s6-v2-gated-200k` | S5-v2 200k / 1,562 | #355: `t1_clean, t1_gf, t2_gf@1.2, mix=16, lm=1.0` | 388 / 357 | 133 / 103 | 204 / 150 | 293 / 263 | `1,891` | `+5` |
| `s6-v2-h1-200k` | S5-v2 200k / 1,562 | `lr=1.5e-5, t1=0.7@1.6 clean, t2=2.0@1.5 gf, lm=0.35` | 389 / 357 | **139 / 104** | **208 / 155** | **296** / 256 | `1,904` | `+18` |
| `s6-v2-h2-200k` | S5-v2 200k / 1,562 | `lr=2.5e-5, t1=0.75@1.5 clean, t2=2.5@1.5 gf, lm=0.50` | 391 / **361** | 130 / 96 | 206 / 150 | 294 / 255 | `1,883` | `−3` |
| `s6-v2-h1-400k` | S5-v2 400k / 3,125 | `lr=1.5e-5, t1=0.7@1.6 clean, t2=2.0@1.5 gf, lm=0.40` | 394 / 359 | 133 / 102 | **208** / 150 | **296** / 257 | `1,899` | `+13` |
| `s6-v2-soft-400k` | S5-v2 400k / 3,125 | `lr=1.0e-5, t1=0.6@1.9 clean, t2=2.0@1.5 gf, lm=0.45` | **395** / 358 | 135 / 98 | 200 / 154 | 291 / 262 | `1,893` | `+7` |
| `s6-soup-2way` | `½(h1-400k + h1-200k)` | 2-way equal weight average | 393 / 358 | 136 / 103 | 207 / 153 | 294 / 257 | `1,901` | `+15` |
| **`s6-soup-3way`** | `⅓(h1-400k + soft-400k + h1-200k)` | **3-way equal weight average (selected)** | **393 / 358** | **138 / 102** | **207 / 153** | **296 / 258** | **`1,905`** | **`+19`** |

## Official test evaluation (`s6-soup-3way`, `step 3,125`)

**Sentence top-1 on test** (no word arcs, beam 8, `β ∈ {1, 2, 4, 8}` and `γ ∈ {0.5, 1, 2}` for typo chosen on dev per section, sum combination, context on / off):

| set (`n`) | `s6-soup-3way` | `S4/S5-prelude` | `s6 − prelude` | `fused` | `s6 − fused` | `#132` (on) |
| --- | --- | --- | --- | --- | --- | --- |
| full (`5,027`) | **77.08 / 70.00** | 77.12 / 69.54 | −0.04 / **+0.46** | 78.73 / 71.85 | −1.65 / −1.85 | 77.44 |
| abbreviated (`5,050`) | **31.92 / 19.37** | 31.45 / 19.11 | **+0.47 / +0.26** | 28.42 / 17.27 | **+3.50 / +2.10** | 28.89 |
| mixed (`5,041`) | **42.09 / 30.55** | 41.88 / 29.82 | **+0.21 / +0.73** | 38.23 / 29.14 | **+3.86 / +1.41** | 38.42 |
| `eval3-typo` (`5,027`) | **56.61 / 47.26** | 56.61 / 47.34 | 0.00 / −0.08 | — | — | — |

Dev-selected weights for `s6-soup-3way`: `β = 1` on full (on/off), `β = 2` on abbreviated (on/off), `β = 2 / 4` on mixed (on/off), and `β = 4, γ = 0.5` on `eval3-typo` (on/off). Top-8 on test (context on / off): `91.39 / 87.27` full, `47.54 / 31.45` abbreviated (`+0.77` on vs prelude), `58.96 / 46.22` mixed (`+0.92` on vs prelude), `71.71 / 63.88` `eval3-typo`. Character accuracy (on / off): `95.63% / 93.74%` full (`+0.12` on vs prelude), `70.97% / 59.86%` abbreviated (`+0.30` on), `78.57% / 70.62%` mixed (`+0.67` on), `88.48% / 84.71%` `eval3-typo`. MRR@8 (on / off): `0.8277 / 0.7670` full, `0.3780 / 0.2373` abbreviated, `0.4844 / 0.3642` mixed, `0.6259 / 0.5368` `eval3-typo`. `0` unanswered records across all sections.

**With `#282` word arcs (`prior = 4`, `5,082` active emittable idioms of `5,119` `≥ 20` occurrences, test, context on / off):**

| section | `s6-soup-3way` (no arcs) | `s6-soup-3way` + arcs (`π = 4`) | records Δ | vs `fused` |
| --- | --- | --- | --- | --- |
| full, context on / off | 77.08 / 70.00 | 77.04 / 69.98 | −2 / −1 | −1.69 / −1.87 |
| abbreviated, on / off | 31.92 / 19.37 | **32.00 / 19.37** | +4 / 0 | **+3.58 / +2.10** |
| mixed, on / off | 42.09 / 30.55 | 42.06 / 30.47 | −2 / −4 | **+3.83 / +1.33** |

**Knowledge slice** (`ime-knowledge`, test, context on; slice top-1, then idiom entity exact):

| slice | `s6-soup-3way` (no arcs) | `s6-soup-3way` + arcs (`π = 4`) | `S4/S5-prelude` (no arcs) | `S4/S5-prelude` + arcs | `fused` |
| --- | --- | --- | --- | --- | --- |
| full, all entities (`518`) | **77.80%** | 77.41% | 77.61% | — | 80.12% |
| abbreviated, all (`512`) | **33.20%** (`z = 3.02`) | **34.38%** (`z = 3.67`) | 30.08% | 31.64% | 25.59% |
| mixed, all (`522`) | **41.00%** (`z = 0.85`) | **41.76%** (`z = 1.57`) | 40.23% | 41.95% | 37.36% |
| abbreviated, idiom entity exact (`104`) | **53.85%** | **74.04%** (`z = 4.58` vs no-arcs) | 50.96% | 78.85% | 52.88% |
| mixed, idiom entity exact (`110`) | **58.18%** | **71.82%** (`z = 3.87` vs no-arcs) | 57.27% | 71.82% | 58.18% |

Against `S4/S5-prelude` (no arcs), `s6-soup-3way` without arcs separates cleanly on abbreviated across records (`22` gained, `6` lost, `z = 3.02`), entities exact (`67.84% → 70.65%`, `24` gained, `8` lost, `z = 2.83`), and entity characters (`70.96% → 73.27%`, `60` gained, `24` lost, `z = 3.93`), lifting every category (`idiom` `50.96% → 53.85%`, `internet` `55.00% → 60.00%`, `organisation` `75.00% → 87.50%`, `person` `65.74% → 68.53%`, `place` `81.18% → 83.33%`). On full pinyin, `internet` (`100.00%`), `organisation` (`100.00%`), and `place` (`100.00%`) reach perfect entity exactness.

**Ambiguity slice** (`ime-ambiguity`, test, context on, no arcs; `s6-soup-3way` then `S4/S5-prelude`): sentence top-1 `76.54% / 76.76%` full (`1,880`), `31.91% / 31.49%` abbreviated (`1,902`; `46` gained, `38` lost, `z = 0.87`), `41.17% / 41.22%` mixed (`1,897`). Confusable characters: `95.72% / 95.90%` full (`他/她/它` `84.19%`, `的/地/得` `97.15%`), `82.64% / 82.85%` abbreviated, **`86.61% / 85.84%`** mixed (`55` gained, `37` lost, `z = 1.88`; `的/地/得` `86.78% → 87.65%`).

## Core ML export and M1 ANE latency

Exported `s6-soup-3way` (`step 3,125`) via `mlime export keys` and `mlime-coreml convert`: all 10 Core ML functions (`ctx_64`, `prelude_64`, `keys_{16,32,64,128}`, `tree_{32,64,128,256}`) verified with `0` failing checks on the Neural Engine (`mlime-keys-coreml-step3125.tar.zst`, `680 MB`, `sha256 = 19311f1a3a46cc2cfa45c3f429f150060ab5c95cb8a23ab1f85da1ca81f121ce`). Replaying `eval3` dev on a Mac mini M1 8 GB (`498` records, `14,625` keystrokes, context on, `β = 1, γ = 1, sum`, `0` records too long):

| engine | median | p95 | max | phys footprint | peak RSS |
| --- | --- | --- | --- | --- | --- |
| `s6-soup-3way` (Core ML ANE) | **29.29 ms** | **63.92 ms** | 153.27 ms | **148 MB** | 364 MB |
| `S4/S5-prelude` (Core ML ANE) | 28.71 ms | 61.54 ms | 152.01 ms | 146 MB | 376 MB |
| `#216 §8` target | ≤ 109 ms | ≤ 236 ms | — | — | — |
| `fused` (M1 product) | 130.6 ms | 270.8 ms | 3,450 ms | 1.32 GB | 2.89 GB |

By typed length (median / p95): `1–4` `17.9 / 42.4 ms`, `5–8` `21.2 / 28.1 ms`, `9–16` `26.6 / 37.4 ms`, `17–24` `33.3 / 46.7 ms`, `25–32` `42.6 / 60.7 ms`, `33–48` `49.9 / 73.8 ms`, `49–64` `65.5 / 100.8 ms`, `65+` `74.7 / 124.1 ms`. Cold model open `53.31 s`, warmup `0.358 s`, `83,825` tree calls, speculated row share `78.9%`.

## Compute ledger and archives

All S5 labelling and S6 training/evaluation legs ran on Colab G4 (`RTX PRO 6000 Blackwell 96 GB`, `~9 CU/h`):

- **S5-v1 (`100` shards, `200k` rows):** `~10.5 h` (`~95 CU`).
- **S5-v2 (`200` shards, `400k` rows, 2 legs):** `~21.2 h` (`~191 CU`), `~92%` GPU utilisation.
- **S6 ablations + 400k finalists + 16-section test & `#282` arcs eval (`1,991.7 s`):** `~5.8 h` (`~52 CU`; `20.2 min` per 200k run, `41.6 min` per 400k run at `~0.79 s/step`).
- **Archives:** `lexoliu/mlime-resume/final/mlime-e2e-keys-s6-distill/` holds `run/checkpoint-final.pt` (`1.24 GB`), all 14 test reports, dev selections, `s6_final_eval_bundle.tar.gz` (`35.3 MB`), and `coreml/mlime-keys-coreml-step3125.tar.zst` (`680 MB`) with `.sha256` and `verification.json`.

## Reproduce S5-v2 and S6

```sh
# 1. Offline labelling (S5-v2, 200 interleaved shards x 2,000 rows)
mlime train label-teacher \
  --adapter s4-2m/teacher-checkpoint.pt \
  --data-dir /tmp/data/corpus --labels /tmp/data/corpus/labels \
  --out /tmp/s5_v2_labels \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json \
  --syllables crates/ime-pinyin/data/syllables.txt \
  --typos --unit-initials 0.5 --unit-lexicon unit-entries.tsv \
  --context-dropout 0.25 --beam 8 --gamma 1.0 --top-k-t1 32 \
  --batch-records 16 --score-batch-size 64 \
  --checkpoint-every-rows 1000 --max-per-shard 2000 --seed 0

# 2. Student distillation (one component of s6-soup-3way: s6-v2-h1-400k)
mlime train distill-keys \
  --init-from final/mlime-e2e-keys-s4-prelude/run/checkpoint-final.pt \
  --labels-dir /tmp/s5_v2_labels --out /tmp/s6_h1_400k \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv \
  --typo-table crates/ime-pinyin/data/typo.json \
  --syllables crates/ime-pinyin/data/syllables.txt \
  --charlm-teacher charlm-transformer-s1.pt \
  --base-lr 1.5e-5 --new-lr 1.5e-5 \
  --batch-size 64 --accumulate 2 --max-steps 3125 \
  --log-every 40 --checkpoint-every 500 \
  --ctc-weight 1.0 --ce-weight 0.30 \
  --t1-weight 0.70 --t1-temperature 1.6 --t1-clean-only --no-t1-gold-first \
  --t2-weight 2.0 --t2-scale 1.5 --t2-gold-first \
  --mix-shards 16 --rank-t3-weight 0.0 --rank-online-weight 0.05 \
  --lm-weight 0.40 --lm-scale 0.6 --pool-batches 32 --prefetch-batches 8

# 3. Export and M1 Core ML ANE replay
mlime export keys checkpoint-final.pt --out /tmp/s6_bundle \
  --char-table crates/ime-pinyin/data/char_pinyin.tsv
mlime-coreml convert --bundle /tmp/s6_bundle --work-dir /tmp/s6_coreml
ime-cli replay-keys --model /tmp/s6_coreml/models --units cpu-and-neural-engine \
  --eval-set data/run3_pool/eval3.jsonl --slice dev --dev-share 0.0905 \
  --beta 1.0 --gamma 1.0 --combine sum --beam 8 --top-k 8 --out m1-replay-dev.json
```

## Next

- `mlime-e2e-keys-s6-distill` (`s6-soup-3way`) replaces `S4/S5-prelude` as the shipping key-level checkpoint: ahead on abbreviated (`+3.58 / +2.10` above `fused` with arcs), mixed (`+3.86 / +1.41` above `fused`), context-off full pinyin (`+0.46` over prelude), and abbreviated world knowledge (`+3.12`, `z = 3.02`), at `29.29 / 63.92 ms` on M1 ANE.
- Closing the remaining `1.65 / 1.85`-point full-pinyin gap to `fused` requires a stronger full-pinyin teacher — trained beyond S4's `2M` examples on `KeySampleBuilder` with `unit-entries.tsv` and lower context dropout — or scoring the student's own on-policy beams directly with the 27B teacher rather than offline teacher-beam `T3` negatives.
