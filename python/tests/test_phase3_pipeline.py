"""Unit tests for Phase 3 teacher continuation and two-stage on-policy scoring (#361)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
import torch
from test_e2e_model import READER_TINY, TINY
from test_keys import CPU, KEYS, KeyTokenizer
from test_teacher import _FakeTokenizer, _tiny_qwen35

from mlime.data.corpus import SAMPLE_SCHEMA
from mlime.legality import OFFLINE, Legality
from mlime.train.beams import generate_student_beams
from mlime.train.charlm_vocab import CharVocab
from mlime.train.distill import (
    DistillConfig,
    collate_distill_batch,
    distill_batch_loss,
    read_teacher_label_shard,
)
from mlime.train.e2e_model import E2EConfig, emittable_ids
from mlime.train.key_eval import KeyDecoder, KeyWeights, build_key_collator
from mlime.train.key_model import KeyE2EModel
from mlime.train.labels import LABEL_SCHEMA
from mlime.train.lexicon import build_lexicon, read_char_readings
from mlime.train.qwen_tower import LoraConfig
from mlime.train.spans import SpanVocab
from mlime.train.teacher import (
    DEFAULT_HELD_OUT_SHARDS,
    TEACHER_LORA_TARGETS,
    EmittableVocab,
    QwenTeacher,
    TeacherStreamState,
    TeacherTrainConfig,
    corpus_teacher_stream,
    label_candidates_shards,
    recorded_teacher_stream_state,
    select_training_shards,
    train_teacher_loop,
)

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "crates/ime-pinyin/data"
CHAR_TABLE = DATA / "char_pinyin.tsv"
TYPO_TABLE = DATA / "typo.json"
SYLLABLES = DATA / "syllables.txt"


def _write_synthetic_shard(
    samples_dir: Path,
    labels_dir: Path,
    name: str,
    rows: list[tuple[str, str, list[str], str | None]],
) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    sample_dicts = [
        {
            "id": f"{name}-{idx}",
            "source": name.split("-")[0],
            "doc_id": f"doc-{idx}",
            "context": ctx,
            "text": text,
        }
        for idx, (_tag, text, _syls, ctx) in enumerate(rows)
    ]
    label_dicts = [
        {"id": f"{name}-{idx}", "syllables": syls}
        for idx, (_tag, _text, syls, _ctx) in enumerate(rows)
    ]
    pl.DataFrame(sample_dicts, schema=SAMPLE_SCHEMA).write_parquet(samples_dir / name)
    pl.DataFrame(label_dicts, schema=LABEL_SCHEMA).write_parquet(labels_dir / name)


def test_select_training_shards_excludes_held_out_and_refuses_overlap(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    for name in (
        "news-00000.parquet",
        "news-00001.parquet",
        "wiki-00000.parquet",
        "wiki-00001.parquet",
    ):
        (samples / name).write_bytes(b"")

    kept = [p.name for p in select_training_shards(samples, held_out=DEFAULT_HELD_OUT_SHARDS)]
    assert set(kept) == {"news-00000.parquet", "wiki-00000.parquet"}

    with pytest.raises(ValueError, match="both selected and held out"):
        select_training_shards(
            samples,
            shards=["news-00001.parquet"],
            held_out=DEFAULT_HELD_OUT_SHARDS,
        )


def test_teacher_stream_skip_shards_and_cursor_persistence_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spans = SpanVocab.load()
    readings = read_char_readings(CHAR_TABLE)
    chars = tuple(sorted({"我", "爱", "北", "京", "中", "国", "天", "安", "门", "人", "民"}))
    vocab_map = {ch: 10 + i for i, ch in enumerate(chars)}
    lexicon = build_lexicon(readings, vocab_map, spans, emittable=chars)
    monkeypatch.setattr("mlime.train.teacher.load_student_lexicon", lambda _p, **_: lexicon)

    samples_dir = tmp_path / "samples"
    labels_dir = tmp_path / "labels"
    _write_synthetic_shard(
        samples_dir,
        labels_dir,
        "news-00000.parquet",
        [("s0", "我爱北京", ["wo3", "ai4", "bei3", "jing1"], "今天")] * 6,
    )
    _write_synthetic_shard(
        samples_dir,
        labels_dir,
        "news-00001.parquet",
        [("s1", "中国天安门", ["zhong1", "guo2", "tian1", "an1", "men2"], "首都")] * 6,
    )
    _write_synthetic_shard(
        samples_dir,
        labels_dir,
        "news-00002.parquet",
        [("s2", "人民中国", ["ren2", "min2", "zhong1", "guo2"], None)] * 6,
    )

    # Excluding news-00001 (DEFAULT_HELD_OUT_SHARDS) leaves [news-00000, news-00002].
    # skip_shards=1 jumps directly to news-00002 without touching news-00000.
    state = TeacherStreamState()
    stream = iter(
        corpus_teacher_stream(
            samples_dir,
            labels_dir,
            CHAR_TABLE,
            held_out=DEFAULT_HELD_OUT_SHARDS,
            typos=False,
            typo_table=TYPO_TABLE,
            syllables=SYLLABLES,
            context_dropout=0.0,
            seed=0,
            skip_shards=1,
            state_out=state,
            shuffle_buffer=1,
        )
    )
    first_three = [next(stream) for _ in range(3)]
    assert all(text == "人民中国" for _, _, text in first_three)
    assert state.epoch == 0
    assert state.shard == 1
    assert state.row == 2

    # Train 2 steps with state tracking and verify teacher-final.pt persists stream_cursor.
    tok = _FakeTokenizer()
    emit_vocab = EmittableVocab.build(chars, tok)
    lora = LoraConfig(rank=4, alpha=8.0, targets=TEACHER_LORA_TARGETS)
    teacher = QwenTeacher(_tiny_qwen35(), emit_vocab, lora, gradient_checkpointing=False)
    live_state = TeacherStreamState()
    train_stream = corpus_teacher_stream(
        samples_dir,
        labels_dir,
        CHAR_TABLE,
        held_out=DEFAULT_HELD_OUT_SHARDS,
        typos=False,
        typo_table=TYPO_TABLE,
        syllables=SYLLABLES,
        context_dropout=0.0,
        seed=0,
        state_out=live_state,
        shuffle_buffer=1,
    )
    cfg = TeacherTrainConfig(
        lora_rank=4,
        lora_alpha=8.0,
        lr=1e-3,
        batch_size=2,
        accumulate=1,
        max_steps=2,
        log_every=1,
        checkpoint_every=1,
        gradient_checkpointing=False,
    )
    summary = train_teacher_loop(
        teacher,
        tok,
        train_stream,
        tmp_path / "run",
        cfg,
        stream_state=live_state,
    )
    saved_state = recorded_teacher_stream_state(Path(summary["checkpoint"]))
    assert saved_state is not None
    assert saved_state == live_state
    assert saved_state.row >= 0

    # Resuming from saved_state starts strictly after saved_state without re-walking shard 0.
    resumed_state = TeacherStreamState()
    resumed = iter(
        corpus_teacher_stream(
            samples_dir,
            labels_dir,
            CHAR_TABLE,
            held_out=DEFAULT_HELD_OUT_SHARDS,
            typos=False,
            typo_table=TYPO_TABLE,
            syllables=SYLLABLES,
            context_dropout=0.0,
            seed=0,
            start_cursor=TeacherStreamState(epoch=0, shard=0, row=5),
            state_out=resumed_state,
            shuffle_buffer=1,
        )
    )
    _, _, next_text = next(resumed)
    assert next_text == "人民中国"
    assert resumed_state == TeacherStreamState(epoch=0, shard=1, row=0)


def test_stage_a_student_beams_to_stage_b_scoring_to_s6_distill_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spans = SpanVocab.load()
    readings = read_char_readings(CHAR_TABLE)
    reader_vocab = CharVocab.from_char_table(CHAR_TABLE)
    chars = tuple(sorted({"我", "爱", "北", "京", "中", "国", "天", "安", "门", "人", "民"}))
    vocab_map = {ch: 10 + i for i, ch in enumerate(chars)}
    lexicon = build_lexicon(readings, vocab_map, spans, emittable=chars)
    legality = Legality.load(
        lexicon.characters,
        char_table=CHAR_TABLE,
        typo_table=TYPO_TABLE,
        syllables=SYLLABLES,
    )

    samples_dir = tmp_path / "samples"
    labels_dir = tmp_path / "labels"
    _write_synthetic_shard(
        samples_dir,
        labels_dir,
        "news-00000.parquet",
        [
            ("a", "我爱北京", ["wo3", "ai4", "bei3", "jing1"], "今天"),
            ("b", "中国人民", ["zhong1", "guo2", "ren2", "min2"], None),
            ("c", "北京天安门", ["bei3", "jing1", "tian1", "an1", "men2"], "旅游"),
            ("d", "我爱中国", ["wo3", "ai4", "zhong1", "guo2"], "历史"),
            ("e", "人民北京", ["ren2", "min2", "bei3", "jing1"], None),
        ],
    )

    # Build tiny student KeyE2EModel + KeyDecoder.
    keys_cfg = replace(KEYS, decoder_prelude=True, score_eos=True)
    e2e_cfg = E2EConfig(
        cross_attention_layers=1,
        decoder=READER_TINY,
        keys=keys_cfg,
        key_warm_up=False,
    )
    torch.manual_seed(0)
    student = KeyE2EModel.compose(
        TINY, lexicon, e2e_cfg, len(reader_vocab), emittable_ids(lexicon, reader_vocab)
    ).eval()
    tokenizer = KeyTokenizer()
    collator = build_key_collator(
        spans,
        lexicon,
        tokenizer,
        tokenizer,
        with_context=True,
        max_context_tokens=32,
    )
    decoder = KeyDecoder(
        model=student,
        lexicon=lexicon,
        collator=collator,
        legality=legality,
        options=keys_cfg.options,
        device=CPU,
        token_budget=512,
        beam=4,
        top_k=4,
    )

    # Stage A: generate student beams with mid-shard part checkpointing + skip on re-run.
    cand_dir = tmp_path / "candidates"
    a_summary = generate_student_beams(
        decoder,
        samples_dir,
        labels_dir,
        cand_dir,
        weights=KeyWeights(beta=2.0, gamma=1.0, viterbi=False),
        typos=True,
        typo_table=TYPO_TABLE,
        context_dropout=0.25,
        seed=0,
        batch_records=2,
        checkpoint_every_rows=2,
    )
    assert a_summary == {"written_shards": 1, "skipped_shards": 0, "total_rows": 5}
    a_rerun = generate_student_beams(
        decoder,
        samples_dir,
        labels_dir,
        cand_dir,
        typos=True,
        typo_table=TYPO_TABLE,
        seed=0,
    )
    assert a_rerun == {"written_shards": 0, "skipped_shards": 1, "total_rows": 0}

    cand_rows = pq.read_table(cand_dir / "news-00000.parquet").to_pylist()
    assert len(cand_rows) == 5
    for row in cand_rows:
        assert row["candidates"][0] == row["text"]
        assert len(row["candidates"]) == len(set(row["candidates"]))

    # Stage B: score Stage A Parquet directly with 27B teacher, asserting NO 27B beam decode.
    def _forbid_beam_decode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Stage B must skip _decode_from_prefill")

    monkeypatch.setattr("mlime.train.teacher._decode_from_prefill", _forbid_beam_decode)

    tok = _FakeTokenizer()
    emit_vocab = EmittableVocab.build(lexicon.characters, tok)
    lora = LoraConfig(rank=4, alpha=8.0, targets=TEACHER_LORA_TARGETS)
    teacher = QwenTeacher(_tiny_qwen35(), emit_vocab, lora, gradient_checkpointing=False).eval()

    labels_out = tmp_path / "s5-labels"
    b_summary = label_candidates_shards(
        teacher,
        tok,
        cand_dir,
        labels_out,
        top_k_t1=4,
        batch_records=2,
        score_batch_size=8,
        checkpoint_every_rows=2,
    )
    assert b_summary == {"written_shards": 1, "skipped_shards": 0, "total_rows": 5}
    b_rerun = label_candidates_shards(teacher, tok, cand_dir, labels_out, top_k_t1=4)
    assert b_rerun == {"written_shards": 0, "skipped_shards": 1, "total_rows": 0}

    # S6 consumption: Stage B output feeds collate_distill_batch + distill_batch_loss directly.
    s5_rows = read_teacher_label_shard(labels_out / "news-00000.parquet")
    assert len(s5_rows) == 5
    for s5 in s5_rows:
        assert s5.candidates[0] == s5.text
        assert len(s5.candidates) == len(s5.candidate_scores)
        assert len(s5.t1_ids) == len(s5.text) + 1

    student.train()
    batch = collate_distill_batch(
        s5_rows,
        collator,
        legality,
        score_eos=True,
        options=OFFLINE,
        include_online=False,
    )
    assert batch is not None
    losses = distill_batch_loss(
        student,
        batch,
        DistillConfig(
            t1_weight=0.5,
            t2_weight=1.0,
            t2_gold_first=False,
            rank_online_weight=0.0,
            lm_weight=0.0,
        ),
    )
    assert torch.isfinite(losses.total)
    losses.total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())
