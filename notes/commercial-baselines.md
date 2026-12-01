# Commercial baselines on the eval3 twins (2026-09-25, GUI engines 2026-09-27, fair Sogou 2026-11-29, calibration 2026-11-30, calibrated macOS 26.6.2 sweep 2026-12-01)

Issue #51. Every number the project reports is relative to its own trigram
(`notes/route-a-v2.md`, `notes/char-lm-v1.md`) or to the GPT-6 ceiling
(`notes/generate-ceiling.md`). This note places the engines a Mac user can
install on the same test slices, with the same records and the same
definitions. Each engine gets the record's keystrokes and nothing else: the
sentence scored is what a user gets by accepting the default candidate
until the input is consumed. RIME is bound through its library; Apple
Pinyin, Sogou and Baidu are driven through the screen on a fresh macOS VM
per twin (issue #59).

## RIME, luna_pinyin_simp (issue #58)

`mlime eval rime` binds librime 1.17.0 (Homebrew) through its C API with
`ctypes`, deploys `rime/plum` `:preset` into `data/rime/user` with
`luna_pinyin_simp.custom.yaml` (`translator/enable_user_dict: false`, so
nothing is learnt between records; `menu/page_size: 10`), and types each
record into a fresh session. The first page of candidates is kept as well;
"first page exact" is the share of records whose expected sentence is one
of them. Characters are scored positionally when the committed sentence has
the expected length, by edit distance otherwise, as `mlime eval generate`
does.

| twin | records | RIME top-1 | first page exact | characters right | length mismatches | decoder (route A v2 + char LM) | trigram alone |
|---|---|---|---|---|---|---|---|
| full | 5,027 | **39.63%** | 39.63% | 82.51% | 24 | 77.50% | 55.10% |
| abbreviated | 5,050 | **4.75%** | 4.83% | 39.37% | 571 | 25.54% | 7.01% |
| mixed | 5,041 | **8.55%** | 8.59% | 50.85% | 474 | 35.39% | 16.19% |

Among the committed sentences of the expected length (5,003 / 4,479 /
4,567 records) the positional character accuracy is 82.66 / 41.44 / 52.68%.
The whole run takes about a minute per twin.

What the numbers say. RIME's default schema is a dictionary and a small
essay-based language model, with no corpus n-gram behind it and no view of
the context, and it shows: on full pinyin it converts four sentences in ten
where the run3 trigram alone converts five and a half and the decoder
nearly eight; on abbreviated input it accepts initials (`nkykk` →
你可以看看) but ranks them by frequency alone and gets one sentence in
twenty. It is the floor of the comparison, not the target; the target is
what Sogou, Baidu and Apple's engine do with a corpus model and a cloud
behind them.

## Apple Pinyin, Sogou, Baidu (issue #59 — INVALIDATED, see #371)

> [!CAUTION]
> **Aggregate GUI rankings invalidated (#371).** Do not read the single-number aggregate tables
> below as a valid ranking of Apple Pinyin over Sogou. Calibration under #371 established two
> root causes: (1) Sogou macOS 6.25.3 hard-disables cloud reranking at **10+ Han characters**
> (cloud slot-#2 gain drops from `+9.55 pp` at 9 chars to `+0.00 pp` at 10 chars, a `-18.72 pp`
> single-character cliff), and `41.4%` (`2,082 / 5,027`) of `eval3` consists of unbroken 10–25
> character pinyin bursts without clause commits; and (2) the earlier `macos/ImeDrive` runs lacked
> syllable-boundary chunking, keystroke pacing, and three-component Sogou readiness checks, while
> the September `apple-eval3` journal (`5,306` records on macOS 26.5.2) had no `learned_files`
> verification. See the `#371` calibration and full 5,000-record calibrated macOS 26.6.2 sweep
> sections below for the length-bucket protocol and verified Apple Pinyin vs three-component Sogou
> 6.25.3 results.

These engines expose no API. `macos/ImeDrive` (Swift) types each record's
keystrokes through `CGEvent` into a text view of its own process with the
engine's input source selected, reads the candidate window through the
accessibility tree, accepts the default candidate until the composition is
consumed, and journals one JSON line per record; `mlime eval gui` scores
the journal with the same `evaluate` as the RIME row. Commercial Chinese
input methods are never installed on a machine of ours: every run was a
Devin macOS VM (macOS 26.5.2, Apple silicon), one twin per fresh VM.

One twin per fresh engine state is the protocol, and it was learnt the hard
way: the three twins are the same sentences typed three ways, and every
engine learns each sentence it commits into its personal dictionary, so a
twin typed after another on the same machine recalls the sentences it just
saw. Sogou's abbreviated twin typed after its full-pinyin twin scored 48.42%
(record 0, `zxmlnd`, came back as the exact sentence); on a fresh VM it
scores 6.89%. The harness records the engine's learned-dictionary state in
the journal's meta line so a report says what produced it.

Engine settings are the defaults after installation from the official
installer: Sogou 6.25.1 with cloud candidates and local learning on and no
account (its kernel store counted 184k cloud requests during the runs);
Baidu 6.0.3 (6.0.5 on the full twin) with its custom-drawn candidate panel,
which exposes no accessibility text, so its "first page exact" cannot be
read and its candidate window is detected by window-server geometry; Apple
Pinyin (SCIM/ChineseIM 104) as shipped. The VMs had internet. A record is
given 20 s; a record over budget is journaled as a failure and scored as a
miss (3 / 0 / 0 for Baidu's twins, 1 / 0 / 0 for Apple's, 3 / 0 / 0 for
Sogou's).

| twin | engine | top-1 | first page exact | characters right | length mismatches | s / record |
|---|---|---|---|---|---|---|
| full | Apple Pinyin | **60.10%** | 63.40% | 90.49% | 31 | 1.11 |
| full | Sogou | 52.99% | 56.93% | 85.09% | 203 | 1.06 |
| full | Baidu | 43.23% | | 81.43% | 203 | 1.06 |
| full | RIME | 39.63% | 39.63% | 82.51% | 24 | |
| abbreviated | Apple Pinyin | **11.64%** | 13.23% | 51.46% | 957 | 0.87 |
| abbreviated | Baidu | 6.93% | | 38.90% | 569 | 0.63 |
| abbreviated | Sogou | 6.89% | 9.82% | 37.25% | 801 | 0.72 |
| abbreviated | RIME | 4.75% | 4.83% | 39.37% | 571 | |
| mixed | Apple Pinyin | **18.77%** | 20.43% | 61.45% | 744 | 0.84 |
| mixed | Baidu | 12.36% | | 51.14% | 535 | 0.89 |
| mixed | Sogou | 12.02% | 16.23% | 50.29% | 635 | 0.79 |
| mixed | RIME | 8.55% | 8.59% | 50.85% | 474 | |

Against the decoder (`notes/char-lm-v2.md`, route A v2 + the transformer
character LM, context on, test slices): 78.16 / 28.26 / 38.54% top-1 and
95.87 / 67.90 / 76.23% characters on full / abbreviated / mixed; the trigram
alone 55.10 / 7.01 / 16.19%.

What the numbers say. On full pinyin the best commercial engine, Apple's,
converts six sentences in ten and the decoder nearly eight: the context on
screen, which no engine sees, is worth eighteen points there. On
abbreviated and mixed input every engine is far below the decoder (11.6 and
18.8% against 28.3 and 38.5%): Sogou and Baidu accept initials but rank
them by frequency and get one sentence in fourteen, about what RIME gets;
Apple's engine is the only one that does better than a lexicon lookup. The
gap the product has to close is therefore not to the commercial engines but
to the hinted-generation ceiling of `notes/generate-ceiling.md` (36.7 / 49.2
/ 84.7); against the engines a user can install today the decoder already
leads on all three typing styles, by 18 points on full pinyin and by 17 to
20 on the abbreviated styles, with the caveat that the engines were
measured without context and without a personal dictionary, which is the
comparison the product's first-day user faces.

## Fair Sogou re-measurement and length-bucket audit (2026-11-29, issue #362 — INVALIDATED, see #371)

Auditing the September journals and `macos/ImeDrive` surfaced five harness biases that
specifically depressed Sogou (and Baidu):

1. `waitForCandidates` returned as soon as the candidate strip was stable for two 30 ms polls
   (~60–90 ms), racing Sogou's asynchronous cloud candidate response before pressing Space.
2. Sogou places its cloud candidate in slot #2 rather than overwriting slot #1, so top-1 alone
   discards every cloud win.
3. `eval3` contains 162 test records (3.22%) longer than 64 keystrokes (`44` on mixed, `6` on
   abbreviated); Sogou and Baidu drop keystrokes past their 64-byte preedit cap, scoring
   `0/162` exact when typed in one burst.
4. Apple's accessibility tree exposed up to 201 strings (including a leading `"列表"` header and
   off-page candidates) vs Sogou's 5-item page.
5. Rapid `CGEvent` posting occasionally raced trailing keystrokes into the commit.

Issue #362 fixed `macos/ImeDrive` (`--cloud-wait-ms 600` cloud settle wait, automatic Space
chunk-commit on >64-key preedit stalls with per-record `chunk_commits` accounting, and
normalised 5-item first-page capture stripping Apple's `"列表"` header) and extended
`mlime eval gui` with `top-2`, `first-page-5`, and length buckets (`han_le_9` vs `han_ge_10`,
`keys_le_64` vs `keys_gt_64`).

Sogou 6.25.3 (build `12008`) was then re-run across all three `eval3` test twins on three fresh
Apple silicon macOS 26.6.2 VMs (one twin per VM, no account, personal dictionary files verified
absent in each journal's meta line, `cloud_wait_ms = 600`, `0` failed records across all three
twins). Re-scoring all journals with the updated `mlime eval gui`:

| twin | engine | top-1 | top-2 | first-page-5 | characters right | length mismatches | chunk commits (recs) | s / record |
|---|---|---|---|---|---|---|---|---|
| full (`5,027`) | Apple Pinyin (Sep 27) | **60.10%** | **62.86%** | **63.40%** | **90.49%** | 31 | — | 1.11 |
| full (`5,027`) | Sogou 6.25.3 (Nov 29, fair) | 53.43% | 57.37% | 57.41% | 86.24% | 154 | 177 (175) | 1.37 |
| full (`5,027`) | Sogou 6.25.1 (Sep 27) | 52.99% | 56.87% | 56.93% | 85.09% | 203 | — | 1.06 |
| full (`5,027`) | Baidu 6.0.5 (Sep 27) | 43.23% | — | — | 81.43% | 203 | — | 1.06 |
| abbreviated (`5,050`) | Apple Pinyin (Sep 27) | **11.64%** | **13.05%** | **13.23%** | **51.46%** | 957 | — | 0.87 |
| abbreviated (`5,050`) | Baidu 6.0.3 (Sep 27) | 6.93% | — | — | 38.90% | 569 | — | 0.63 |
| abbreviated (`5,050`) | Sogou 6.25.3 (Nov 29, fair) | 6.85% | 9.21% | 9.84% | 37.28% | 798 | 6 (6) | 1.13 |
| abbreviated (`5,050`) | Sogou 6.25.1 (Sep 27) | 6.89% | 9.19% | 9.84% | 37.25% | 801 | — | 0.72 |
| mixed (`5,041`) | Apple Pinyin (Sep 27) | **18.77%** | **20.35%** | **20.43%** | **61.45%** | 744 | — | 0.84 |
| mixed (`5,041`) | Baidu 6.0.3 (Sep 27) | 12.36% | — | — | 51.14% | 535 | — | 0.89 |
| mixed (`5,041`) | Sogou 6.25.3 (Nov 29, fair) | 12.04% | 15.10% | 16.72% | 50.48% | 617 | 52 (52) | 1.20 |
| mixed (`5,041`) | Sogou 6.25.1 (Sep 27) | 12.02% | 14.76% | 16.25% | 50.29% | 635 | — | 0.79 |

Baidu's custom-drawn candidate window exposes no accessibility text, so its `top-2` and
`first-page-5` are omitted (equal to `top-1` in the raw JSON).

**Length and key-cap buckets (top-1 / top-2 / first-page-5, with length mismatches in parentheses):**

| twin | bucket (`n`) | Apple Pinyin | Sogou 6.25.3 (fair) | Sogou 6.25.1 (Sep 27) | Baidu (top-1) |
|---|---|---|---|---|---|
| full | `han_le_9` (`2,945`) | 66.08 / 70.63 / 71.54% (`11`) | 65.40 / **71.92** / **71.99%** (`27`) | 65.03 / 71.41 / 71.51% (`31`) | 51.38% (`25`) |
| full | `han_ge_10` (`2,082`) | **51.63 / 51.87 / 51.87%** (`20`) | 36.50 / 36.79 / 36.79% (`127`) | 35.98 / 36.31 / 36.31% (`172`) | 31.70% (`178`) |
| full | `keys_le_64` (`4,865`) | **61.05 / 63.91 / 64.46%** (`19`) | 54.98 / 59.05 / 59.10% (`62`) | 54.76 / 58.77 / 58.83% (`53`) | 44.67% (`53`) |
| full | `keys_gt_64` (`162`) | **31.48 / 31.48 / 31.48%** (`12`) | 6.79 / 6.79 / 6.79% (`92`) | 0.00 / 0.00 / 0.00% (`150`) | 0.00% (`150`) |
| abbreviated | `han_le_9` (`2,949`) | **15.80 / 18.18 / 18.48%** (`464`) | 10.72 / 14.75 / 15.84% (`462`) | 10.78 / 14.68 / 15.80% (`462`) | 10.65% (`248`) |
| abbreviated | `han_ge_10` (`2,101`) | **5.81 / 5.85 / 5.85%** (`493`) | 1.43 / 1.43 / 1.43% (`336`) | 1.43 / 1.48 / 1.48% (`339`) | 1.71% (`321`) |
| mixed | `han_le_9` (`2,932`) | **23.57 / 26.23 / 26.36%** (`384`) | 18.04 / 23.19 / 25.99% (`293`) | 18.01 / 22.65 / 25.20% (`287`) | 17.09% (`259`) |
| mixed | `han_ge_10` (`2,109`) | **12.09 / 12.19 / 12.19%** (`360`) | 3.70 / 3.84 / 3.84% (`324`) | 3.70 / 3.79 / 3.79% (`348`) | 5.78% (`276`) |

What the fair re-run settles:

1. **Chunk-committing past 64 keys** recovers `11/162` exact sentences on full-pinyin
   `keys_gt_64` (`0.00% → 6.79%`), cuts full-pinyin length mismatches from `203` to `154`, and
   lifts Sogou's full-pinyin character accuracy by `+1.15` points (`85.09% → 86.24%`) and top-1
   by `+0.44` points (`52.99% → 53.43%`).
2. **Sogou's cloud candidate slot #2 is real on short sentences (`≤ 9` Han chars), and absent
   on long sentences (`≥ 10` Han chars).** On full-pinyin `han_le_9`, crediting slot #2 adds
   `+6.52` points (`65.40% → 71.92%`), putting Sogou ahead of Apple Pinyin's top-2 (`70.63%`)
   and even Apple's first-page-5 (`71.54%`); on mixed `han_le_9`, slot #2 adds `+5.15` points
   (`18.04% → 23.19%`). On `han_ge_10`, slot #2 adds only `+0.29` points (`36.50% → 36.79%`),
   leaving Sogou `15.1` points behind Apple Pinyin (`51.63%`), which explains why Apple leads
   overall (`60.10%` vs `53.43%` top-1 / `57.37%` top-2).
3. **Against the shipping key-level student** (`s6-soup-3way`, `notes/large-teacher-distillation.md`,
   Core ML ANE, test slices, context on / off): `77.08 / 70.00%` full (`95.63 / 93.74%` chars),
   `31.92 / 19.37%` abbreviated (`70.97 / 59.86%` chars), and `42.09 / 30.55%` mixed
   (`78.57 / 70.62%` chars). Even with context turned off, `s6-soup-3way` leads Apple Pinyin by
   `+9.90 / +7.73 / +11.78` top-1 points and leads fair Sogou 6.25.3 top-2 (crediting cloud
   slot #2) by `+12.63 / +10.16 / +15.45` points; with context on, the lead widens to
   `+16.98 / +20.28 / +23.32` over Apple top-1 and `+19.71 / +22.71 / +26.99` over fair Sogou
   top-2.

Journals and reports for the fair Sogou re-run live under `data/gui/sogou-v2/` (SHA-256:
`9005eb7590b70e212a2a431bc085e197c605794a64a904c37dede6701dffd79f` full,
`a4f66d084c7c83c65f7ee6a296fba214baf598334acbafede3079eaf81316886` abbreviated,
`6470cc652496edaa589b4dcf9dc0808907f6ec31e831be5d893e433b85b5bba0` mixed).

## Harness calibration, 9-character cliff, and length-bucket protocol (2026-11-30, issue #371)

Controlled diagnostics on fresh Apple silicon macOS 26.6.2 VMs (official Sogou 6.25.3 build
`12008`, Developer ID `DFD88F82SU`) resolved why the prior aggregate tables ranked Apple Pinyin
above Sogou and established the protocol required for all future GUI commercial baselines.

### 1. Sogou's 9-character cloud cliff explains the aggregate ranking inversion

Expanding the 5,027 common full-pinyin test records (`sogou-v2` vs `apple-eval3`) by exact target
character length exposes a vertical cutoff between 9 and 10 Han characters:

| Han chars | records | Apple top-1 | Sogou v2 top-1 | Sogou v2 top-2 | cloud slot-#2 gain | Sogou top-2 − Apple |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 493 | 61.46% | 60.45% | **63.49%** | +3.04 pp | **+2.03 pp** |
| 5 | 505 | 69.11% | 67.33% | **73.47%** | +6.14 pp | **+4.36 pp** |
| 6 | 521 | 69.10% | **70.06%** | **75.82%** | +5.76 pp | **+6.72 pp** |
| 7 | 511 | 66.54% | 65.95% | **73.97%** | +8.02 pp | **+7.44 pp** |
| 8 | 496 | 65.73% | **66.33%** | **73.39%** | +7.06 pp | **+7.66 pp** |
| **9** | 419 | 63.96% | 61.34% | **70.88%** | **+9.55 pp** | **+6.92 pp** |
| **10** | 324 | **61.11%** | 52.16% | 52.16% | **+0.00 pp** | **−8.95 pp** |
| 11 | 328 | **56.10%** | 41.16% | 41.46% | +0.30 pp | **−14.63 pp** |
| 12 | 273 | **56.04%** | 42.86% | 43.22% | +0.37 pp | **−12.82 pp** |
| 13 | 236 | **53.39%** | 38.56% | 38.98% | +0.42 pp | **−14.41 pp** |
| 14 | 180 | **57.78%** | 38.89% | 38.89% | +0.00 pp | **−18.89 pp** |
| 15 | 126 | **43.65%** | 31.75% | 31.75% | +0.00 pp | **−11.90 pp** |
| 16 | 110 | **52.73%** | 33.64% | 34.55% | +0.91 pp | **−18.18 pp** |
| **`<= 9` (58.6%)** | **2,945** | 66.08% | 65.40% | **71.92%** | **+6.52 pp** | **+5.84 pp** |
| **`>= 10` (41.4%)** | **2,082** | **51.63%** | 36.50% | 36.79% | +0.29 pp | **−14.84 pp** |

- Across every short-to-normal clause length (`4..9` characters, `58.6%` of `eval3`), Sogou leads
  Apple Pinyin (`+2.03` to `+7.66 pp` on top-2, `+5.84 pp` overall on `han_le_9`).
- At exactly 10 characters, Sogou's cloud slot-#2 gain collapses from `+9.55 pp` to `+0.00 pp` in
  one character (`70.88% → 52.16%`, `-18.72 pp`), and above 64 keys its preedit buffer caps out
  (`6.79%` vs Apple `31.48%`). The same cliff appears on abbreviated (`han_le_9` fp5 `15.84%` vs
  `han_ge_10` `1.43%`) and mixed (`han_le_9` fp5 `25.99%` vs `han_ge_10` `3.84%`).
- Because `eval3` feeds `41.4%` of records as unbroken 10–25 character bursts without clause
  commits, a single unweighted aggregate mixes normal clause typing with Sogou's post-9-character
  offline fallback.

### 2. Unbiased 200-full / 100-abbreviated macOS 26.6.2 calibration matrix

To isolate each Sogou subsystem and compare against a fresh macOS 26.6.2 Apple Pinyin run (with
`DynamicPhraseLexicon_zh_Hans.db` verified absent), we evaluated an unbiased 200-record full-pinyin
subset (`115` `han_le_9`, `85` `han_ge_10`, `6` `keys_gt_64`) and 100 disjoint abbreviated records:

| run (macOS 26.6.2) | bigram (`*.serdata`) | local 452 MB neural | live cloud | full all (200) t1 / t2 | `han <= 9` (115) t1 / t2 | `han >= 10` (85) t1 | abbr (100) t1 / t2 / fp5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apple Pinyin (fresh) | — | — | — | 54.50 / 57.50% | 61.74 / 66.96% | **44.71%** | 8.00 / 9.00 / 9.00% |
| Sogou `v2` (2026-11-29) | intact | absent | **live** | **56.00 / 61.00%** | **66.96 / 75.65%** | 41.18% | **10.00 / 15.00 / 16.00%** |
| Sogou `r2` (broken serdata) | deleted | loaded | **live** | 46.00 / 54.00% | 59.13 / 73.04% | 28.24% | 8.00 / 12.00 / 16.00% |
| Sogou `r3` (cloud offline) | intact | loaded | offline (0/200) | 48.00 / 48.50% | 53.04 / 53.91% | 41.18% | 9.00 / 11.00 / 11.00% |
| Sogou `r4` (`54k`, cloud offline) | intact | loaded | offline (0/200) | 48.00 / 48.50% | 53.04 / 53.91% | 41.18% | 9.00 / 11.00 / 11.00% |
| Sogou `r4` (blind `24k` chunks) | intact | loaded | offline (0/200) | 39.50 / 40.00% | 50.43 / 51.30% | 24.71% | — |

Key lessons encoded into `macos/ImeDrive` (PRs #373, #374, and this follow-up):

1. **Healthy Sogou beats fresh macOS 26.6.2 Apple Pinyin on both twins**: on the exact same 200
   full / 100 abbreviated records, `sogou-v2` leads fresh Apple overall (`56.00 / 61.00%` vs
   `54.50 / 57.50%`), leads `han_le_9` by `+5.22 / +8.69 pp` (`66.96 / 75.65%` vs
   `61.74 / 66.96%`), and leads abbreviated by `+2.00 / +6.00 / +7.00 pp` (`10 / 15 / 16%` vs
   `8 / 9 / 9%`).
2. **All three Sogou subsystems are mandatory; losing any one invalidates the run**:
   - Deleting `*.serdata.bin.*` or making `SogouInput.app` read-only (`r2`) destroys local bigram
     decoding (`han_ge_10` drops `-12.94 pp`, `41.18% → 28.24%`).
   - Running with silent cloud failure (`r3` and `r4`, which produced `200/200` bit-for-bit
     identical `first_page` lists across two VMs 9 hours apart) drops `han_le_9` by
     `-13.92 pp` top-1 and `-21.74 pp` top-2 (`66.96 / 75.65% → 53.04 / 53.91%`).
   - The initial cloud probe (`woqimengle`, `yiwansanqianwubaifa`, `jintianshigutongsedewo`)
     suffered a false positive once Sogou's downloaded 452.5 MB on-device neural model
     (`gen_f2_v50_g1`) finished loading, because the first two phrases were solved offline at
     slot #1 while the cloud-only third phrase missed. `Driver.verifySogouHealth()` now gates on
     three verified cloud-only phrases (`yuanquanshijieheping`, `fangshoujianzhidishuibulou`,
     `jintianshigutongsedewo`) that the offline 452 MB engine misses on the entire first page.
3. **Blind short chunking is not a valid workaround**: cutting long sentences at `--max-chunk-keys 24`
   splits across Chinese word boundaries and drops `han_ge_10` from `41.18%` to `24.71%`.
   `--max-chunk-keys 54` (syllable-boundary splitting only to stay inside the 64-byte buffer cap)
   remains the default, and **all future GUI commercial baseline tables must report `han_le_9`,
   `han_ge_10`, and overall separately with both `top-1` and `top-2` / `first-page-5`**.
4. **Full calibrated sweep (#371)**: completed below on six fresh Apple silicon macOS 26.6.2 VMs
   with both engines verified under the finalized `macos/ImeDrive` gates (PR #375) alongside the
   shipping Phase 3 student (`p3-s6-anchor33`, `notes/phase3-on-policy-distillation.md`).

## Calibrated full 5,000-record macOS 26.6.2 sweep (2026-12-01, issue #371)

All six test twins (`5,027` full, `5,050` abbreviated, `5,041` mixed; `30,236` records total) ran
on six fresh Apple silicon macOS `26.6.2` (`Build 25G83`) VMs — one twin per fresh VM, `0` failed
records across every run — using `macos/ImeDrive` at `e1b24b9` (PR #375):

- **Apple Pinyin (`com.apple.inputmethod.SCIM.ITABC`)**: `--slice test --max-chunk-keys 90
  --key-delay-ms 20 --warmup-ms 2000 --cloud-wait-ms 0`. `DynamicPhraseLexicon_zh_Hans.db` was
  absent on full and mixed and at virgin empty-schema size (`12,288` bytes, created at run start)
  on abbreviated.
- **Sogou `6.25.3.12008` (`DFD88F82SU`, `com.sogou.inputmethod.sogou.pinyin`)**: `--slice test
  --max-chunk-keys 54 --key-delay-ms 20 --warmup-ms 15000 --cloud-wait-ms 600` without
  `--allow-unready-models`. Keeping the fresh post-install processes intact after the asynchronous
  model download completed allowed all three startup gates to pass simultaneously on every twin:
  `452.5 MB` downloaded on-device neural models (`gen_f2_v50_g1` + `lang_f2_v50`), intact
  `*.serdata.bin.*` bigram probe (`还有一定要以清淡为主`), and `3/3` cloud-only probes hitting
  slot #1 (`愿全世界和平`, `防守简直滴水不漏`, `今天是古铜色的我`).

### 1. Length-bucket comparison (`top-1 / top-2 / first-page-5`, test slices)

| twin | bucket (`records`) | Apple 26.6.2 t1 / t2 / fp5 (mismatch) | Sogou 6.25.3 (3-comp) t1 / t2 / fp5 (mismatch) | `p3-s6-anchor33` + arcs on / off |
|---|---|---:|---:|---:|
| full | **all (`5,027`)** | 59.96 / 62.66 / 63.26% (`19`) | 53.61 / 57.77 / 57.79% (`55`) | **77.94 / 71.04%** |
| full | **`han_le_9` (`2,945`)** | 65.87 / 70.32 / 71.34% (`10`) | 65.60 / **72.46 / 72.50%** (`30`) | — |
| full | **`han_ge_10` (`2,082`)** | **51.59 / 51.83 / 51.83%** (`9`) | 36.65 / 36.98 / 36.98% (`25`) | — |
| full | `keys_gt_64` (`162`) | **32.10 / 32.10 / 32.10%** (`2`) | 12.96 / 12.96 / 12.96% (`2`) | — |
| abbreviated | **all (`5,050`)** | 11.64 / 13.05 / 13.23% (`959`) | 6.89 / 9.35 / 9.98% (`805`) | **32.71 / 19.13%** |
| abbreviated | `han_le_9` (`2,949`) | **15.80 / 18.18 / 18.48%** (`465`) | 10.78 / 14.99 / 16.07% (`467`) | — |
| abbreviated | `han_ge_10` (`2,101`) | **5.81 / 5.85 / 5.85%** (`494`) | 1.43 / 1.43 / 1.43% (`338`) | — |
| mixed | **all (`5,041`)** | 18.81 / 20.39 / 20.47% (`742`) | 12.08 / 15.18 / 16.80% (`596`) | **41.98 / 30.27%** |
| mixed | `han_le_9` (`2,932`) | **23.70 / 26.36 / 26.50%** (`380`) | 18.14 / 23.33 / 26.13% (`292`) | — |
| mixed | `han_ge_10` (`2,109`) | **12.00 / 12.09 / 12.09%** (`362`) | 3.65 / 3.84 / 3.84% (`304`) | — |

Character accuracy and speed on the overall test slices (`apple` / `sogou` / `p3-s6-anchor33` on,
off):

- **full**: `90.70%` (`1.45 s/rec`) / `86.67%` (`1.96 s/rec`) / **`95.78%`**, `93.99%`
- **abbreviated**: `51.46%` (`1.05 s/rec`) / `37.28%` (`1.50 s/rec`) / **`70.99%`**, `56.67%`
- **mixed**: `61.48%` (`1.16 s/rec`) / `50.50%` (`1.63 s/rec`) / **`77.53%`**, `70.16%`

### 2. Full-pinyin accuracy by exact character length (`5,027` common test records, macOS 26.6.2)

| Han chars | records | Apple t1 | Apple t2 | Apple fp5 | Sogou t1 | Sogou t2 | cloud slot-#2 gain | Sogou t2 − Apple t1 | Sogou t2 − Apple t2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 493 | 61.05% | **67.55%** | 69.17% | 60.24% | 63.69% | +3.45 pp | +2.64 pp | −3.85 pp |
| 5 | 505 | 68.51% | 73.07% | 74.46% | 67.52% | **73.66%** | +6.14 pp | +5.15 pp | **+0.59 pp** |
| 6 | 521 | 69.48% | **75.82%** | 77.16% | 69.48% | 75.62% | +6.14 pp | +6.14 pp | −0.19 pp |
| 7 | 511 | 66.14% | 72.60% | 73.78% | 65.95% | **74.17%** | +8.22 pp | +8.02 pp | **+1.57 pp** |
| 8 | 496 | 65.52% | 66.73% | 66.94% | **66.13%** | **73.79%** | +7.66 pp | +8.27 pp | **+7.06 pp** |
| **9** | 419 | 63.96% | 64.92% | 65.16% | 63.72% | **73.75%** | **+10.03 pp** | **+9.79 pp** | **+8.83 pp** |
| **10** | 324 | **61.42%** | **62.04%** | 62.04% | 52.16% | 52.16% | **+0.00 pp** | −9.26 pp | −9.88 pp |
| 11 | 328 | **56.10%** | **56.10%** | 56.10% | 40.55% | 41.46% | +0.91 pp | −14.63 pp | −14.63 pp |
| 12 | 273 | **56.04%** | **56.78%** | 56.78% | 42.86% | 43.22% | +0.36 pp | −12.82 pp | −13.55 pp |
| 13 | 236 | **54.24%** | **54.24%** | 54.24% | 38.56% | 38.98% | +0.42 pp | −15.25 pp | −15.25 pp |
| 14 | 180 | **57.78%** | **57.78%** | 57.78% | 38.89% | 38.89% | +0.00 pp | −18.89 pp | −18.89 pp |
| 15 | 126 | **42.86%** | **42.86%** | 42.86% | 31.75% | 31.75% | +0.00 pp | −11.11 pp | −11.11 pp |
| 16 | 110 | **50.00%** | **50.91%** | 50.91% | 33.64% | 34.55% | +0.91 pp | −15.45 pp | −16.36 pp |
| **`<= 9` (58.6%)** | **2,945** | 65.87% | 70.32% | 71.34% | 65.60% | **72.46%** | **+6.86 pp** | **+6.59 pp** | **+2.14 pp** |
| **`>= 10` (41.4%)** | **2,082** | **51.59%** | **51.83%** | 51.83% | 36.65% | 36.98% | +0.33 pp | −14.60 pp | −14.84 pp |
| **all (`100%`)** | **5,027** | **59.96%** | **62.66%** | 63.26% | 53.61% | 57.77% | +4.16 pp | −2.19 pp | −4.89 pp |

What the calibrated sweep settles:

1. **Three-component Sogou 6.25.3 beats Apple Pinyin on normal full-pinyin clauses (`<= 9` Han
   chars)**: with its `452.5 MB` downloaded neural model, intact `*.serdata.bin.*` bigram cache,
   and `3/3` verified live cloud active simultaneously, Sogou reaches `72.46%` top-2 (`+6.86 pp`
   cloud slot-#2 gain, peaking at `+10.03 pp` at 9 chars), beating fresh macOS 26.6.2 Apple Pinyin
   by `+6.59 pp` over Apple top-1 (`65.87%`), `+2.14 pp` over Apple top-2 (`70.32%`), and
   `+1.12 pp` over Apple's entire first-page-5 (`71.34%`). On `7..9`-character clauses Sogou leads
   Apple top-2 by `+1.57`, `+7.06`, and `+8.83 pp`. Compared to `sogou-v2` (which ran without the
   downloaded `452.5 MB` model), full-pinyin character accuracy rises `+0.43 pp` (`86.24% →
   86.67%`), `han_le_9` top-2 rises `+0.54 pp` (`71.92% → 72.46%`), `keys_gt_64` nearly doubles
   (`6.79% → 12.96%`), and full-pinyin length mismatches drop from `154` to `55`.
2. **The 9→10 character cloud cliff is inherent to Sogou macOS 6.25.3**, not an artifact of
   missing local models: even with all three subsystems verified live, Sogou's cloud slot-#2 gain
   still drops from `+10.03 pp` at 9 chars to `+0.00 pp` at 10 chars (`73.75% → 52.16%`,
   `-21.59 pp`), leaving Sogou `-14.84 pp` behind Apple on `han_ge_10` (`36.98%` vs `51.83%`).
   Fresh macOS 26.6.2 Apple Pinyin reproduces the September scores within `0.14 pp` (`59.96 /
   11.64 / 18.81%` vs `60.10 / 11.64 / 18.77%`) while `--max-chunk-keys 90` reduces its full
   length mismatches from `31` to `19`.
3. **Against the shipping Phase 3 student (`p3-s6-anchor33`, `9,714` chars, `#282` word arcs,
   Core ML ANE)**:
   - With **context off** (`71.04 / 19.13 / 30.27%`), `p3-s6-anchor33` leads fresh macOS 26.6.2
     Apple Pinyin top-1 by **`+11.08 / +7.49 / +11.46 pp`** (and Apple first-page-5 by
     `+7.78 / +5.90 / +9.80 pp`) and leads three-component Sogou 6.25.3 top-2 by
     **`+13.27 / +9.78 / +15.09 pp`**.
   - With **context on** (`77.94 / 32.71 / 41.98%`), the lead widens to
     **`+17.98 / +21.07 / +23.17 pp`** over Apple Pinyin top-1 and
     **`+20.17 / +23.36 / +26.80 pp`** over three-component Sogou 6.25.3 top-2 — exceeding even
     Sogou's `han_le_9` cloud top-2 (`72.46%`) by `+5.48 pp` across the full `eval3` test set.

Journals and official `mlime eval gui` JSON reports live under `data/gui/cal371-26.6.2/` (SHA-256
of the six journals):

- Apple `26.6.2`: `3ca85048e8b59e9c3a28c5361bb97e0dad536bf7c86df27550b0e1c315dad918` (full),
  `9712a6e5f010fbd1ebaab966de11495b5d496cccac528fe4578da6086a90de67` (abbreviated),
  `ae44cddf18bcbfffa51ae609f2120ff0edd7de8a8616dacbbb78bbd1bf307c18` (mixed).
- Sogou `6.25.3.12008` (3-comp): `8f029594d24068089939a90cd4331bde592cfdcd2d4bd3a4bd8b4b8a281132d0`
  (full), `1295a1c7a0c070bb496e8fb4b5a09f2d68c39bda98615a5313d999ff8f6d070d` (abbreviated),
  `73293f809772fc242e81a068f7c0a5fe9b0002f0f135ac1fd3d7db6fc8a596de` (mixed).

## Reproduce

RIME:

```
brew install librime
git clone --depth 1 https://github.com/rime/plum.git data/rime/plum
rime_dir=data/rime/user bash data/rime/plum/rime-install :preset
printf 'patch:\n  translator/enable_user_dict: false\n  menu/page_size: 10\n' > data/rime/user/luna_pinyin_simp.custom.yaml
(cd data/rime/user && rime_deployer --add-schema luna_pinyin_simp && rime_deployer --build . . build)
mlime eval rime --dump data/rescore-v2/eval3-abbreviated/neural-w1.500-kn-trigram-test.jsonl \
  --eval-set data/run3_pool/eval3-abbreviated.jsonl \
  --library /opt/homebrew/lib/librime.dylib --data-dir data/rime/user --out abbreviated.json
```

The dump names the test slice's records (`fused-eval --dump`, as in
`notes/rescore-ceiling.md`); the full and mixed twins use their own dumps
and eval sets.

The GUI engines, on a fresh macOS VM per twin (`macos/ImeDrive/README.md`
has the install and enable steps per engine and the fresh-state rule):

```
macos/ImeDrive/build.sh
macos/ImeDrive/build/ImeDrive.app/Contents/MacOS/ime-drive --engine sogou --cloud-wait-ms 600 \
  --eval-set data/run3_pool/eval3-abbreviated.jsonl --slice test --out data/gui/sogou-v2/eval3-abbreviated.jsonl
mlime eval gui --engine sogou --results data/gui/sogou-v2/eval3-abbreviated.jsonl \
  --eval-set data/run3_pool/eval3-abbreviated.jsonl --out sogou-v2-eval3-abbreviated.json
```

The journal is resumable: started again with the same `--out` path the
driver skips the records already in it. The journals and reports behind the
table are under `data/gui/` (`<engine>-<twin>/`).
