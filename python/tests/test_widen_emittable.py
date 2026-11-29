"""Unit tests for emittable set widening (#214)."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from test_e2e_model import READER_TINY, TINY
from test_keys import CPU, KEYS, KeyTokenizer
from test_teacher import _FakeTokenizer, _tiny_qwen35
from transformers import BertForMaskedLM

from mlime.legality import Legality
from mlime.train.charlm_vocab import CharVocab
from mlime.train.distill import DistillConfig, DistillTrainConfig, save_distill_checkpoint
from mlime.train.e2e import (
    load_key_model,
    recorded_characters,
    remap_emittable_weights,
)
from mlime.train.e2e_model import E2EConfig, emittable_ids
from mlime.train.key_bundle import write_key_bundle
from mlime.train.key_manifest import KeyManifest
from mlime.train.key_model import KeyE2EModel
from mlime.train.lexicon import (
    NO_TOKEN_ID,
    build_lexicon,
    build_widened_emittable,
    read_char_readings,
    read_emittable,
    write_emittable,
)
from mlime.train.model import RestrictedMlmHead
from mlime.train.qwen_tower import LoraConfig
from mlime.train.spans import SpanVocab
from mlime.train.teacher import (
    TEACHER_LORA_TARGETS,
    EmittableVocab,
    QwenTeacher,
    TeacherTrainConfig,
    recorded_teacher_characters,
    save_teacher_checkpoint,
)

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "crates/ime-pinyin/data"
CHAR_TABLE = DATA / "char_pinyin.tsv"
TYPO_TABLE = DATA / "typo.json"
SYLLABLES = DATA / "syllables.txt"


def test_build_lexicon_tokenless_rows_and_widened_emittable(tmp_path: Path) -> None:
    spans = SpanVocab.load()
    readings = read_char_readings(CHAR_TABLE)
    base_vocab = {"我": 10, "爱": 11, "北": 12, "京": 13, "中": 14, "国": 15}
    widened_chars = tuple(sorted([*base_vocab, "弑", "玑"]))

    lexicon = build_lexicon(readings, base_vocab, spans, emittable=widened_chars)
    assert lexicon.characters == widened_chars
    assert lexicon.size == len(widened_chars)
    for idx, ch in enumerate(lexicon.characters):
        if ch in base_vocab:
            assert lexicon.token_ids[idx] == base_vocab[ch]
        else:
            assert lexicon.token_ids[idx] == NO_TOKEN_ID

    with pytest.raises(ValueError, match="without readings in char_pinyin"):
        build_lexicon(readings, base_vocab, spans, emittable=[*base_vocab, "€"])

    emittable_file = tmp_path / "emittable.txt"
    assert write_emittable(emittable_file, lexicon) == len(widened_chars)
    assert read_emittable(emittable_file) == widened_chars

    # Synthetic sample Parquet shards: "弑" occurs 4 times (>= 3), "玑" occurs 2 times (< 3).
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    pq.write_table(
        pa.table({"text": ["我爱弑京", "中国弑弑", "北京弑玑", "我爱玑"]}),
        samples_dir / "shard-000.parquet",
    )
    computed = build_widened_emittable(samples_dir, CHAR_TABLE, base_vocab, min_count=3)
    assert "弑" in computed
    assert "玑" not in computed
    assert set(base_vocab).issubset(computed)
    assert computed == tuple(sorted(computed))


def test_restricted_mlm_head_initialises_tokenless_rows_from_valid_min_bias() -> None:
    torch.manual_seed(0)
    mlm = BertForMaskedLM(TINY)
    with torch.no_grad():
        mlm.cls.predictions.decoder.bias.copy_(
            torch.linspace(-5.0, 5.0, TINY.vocab_size, dtype=torch.float32)
        )
    token_ids = (10, NO_TOKEN_ID, 20, NO_TOKEN_ID, 30)
    head = RestrictedMlmHead(
        mlm.cls.predictions.transform,
        mlm.cls.predictions.decoder,
        torch.tensor(token_ids, dtype=torch.long),
    )

    src_w = mlm.cls.predictions.decoder.weight.detach()
    src_b = mlm.cls.predictions.decoder.bias.detach()
    expected_min = float(torch.stack([src_b[10], src_b[20], src_b[30]]).min().item())

    for row, tid in enumerate(token_ids):
        if tid >= 0:
            torch.testing.assert_close(head.decoder.weight[row].detach(), src_w[tid])
            assert float(head.decoder.bias[row].detach()) == pytest.approx(float(src_b[tid]))
        else:
            assert torch.isfinite(head.decoder.weight[row].detach()).all()
            assert float(head.decoder.bias[row].detach()) == pytest.approx(expected_min)


def test_key_model_checkpoint_widening_remaps_shifted_indices_and_bundles(tmp_path: Path) -> None:
    spans = SpanVocab.load()
    readings = read_char_readings(CHAR_TABLE)
    reader_vocab = CharVocab.from_char_table(CHAR_TABLE)

    # Parent characters include the REFERENCE_PROBES characters so write_key_bundle works too.
    old_chars = tuple(sorted({"我", "们", "吃", "水", "饺", "中", "国", "好", "北", "京"}))
    # Insert characters whose Unicode code points fall between existing old_chars to shift indices.
    added_chars = ("一", "丁", "弑", "玑", "龘")
    new_chars = tuple(sorted([*old_chars, *added_chars]))
    assert [new_chars.index(ch) for ch in old_chars] != list(range(len(old_chars)))

    old_vocab = {ch: 10 + i for i, ch in enumerate(old_chars)}
    old_lexicon = build_lexicon(readings, old_vocab, spans, emittable=old_chars)
    new_lexicon = build_lexicon(readings, old_vocab, spans, emittable=new_chars)

    keys_cfg = replace(KEYS, decoder_prelude=True, score_eos=True)
    cfg = E2EConfig(
        cross_attention_layers=1,
        decoder=READER_TINY,
        keys=keys_cfg,
        key_warm_up=False,
    )
    torch.manual_seed(42)
    old_model = KeyE2EModel.compose(
        TINY, old_lexicon, cfg, len(reader_vocab), emittable_ids(old_lexicon, reader_vocab)
    ).eval()
    with torch.no_grad():
        old_model.head.decoder.weight.copy_(
            torch.arange(old_lexicon.size * TINY.hidden_size, dtype=torch.float32).reshape(
                old_lexicon.size, TINY.hidden_size
            )
        )
        old_model.head.decoder.bias.copy_(torch.linspace(-3.0, -0.5, old_lexicon.size))

    # 1. Legacy checkpoint (no "characters"): source chars recovered via decoder.emit_ids.
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save(
        {
            "step": 12,
            "e2e": asdict(cfg),
            "model": old_model.state_dict(),
        },
        legacy_ckpt,
    )
    assert recorded_characters(legacy_ckpt) is None

    with pytest.raises(ValueError, match="emittable characters"):
        load_key_model(legacy_ckpt, new_lexicon, CPU, bert_config=TINY, allow_widen=False)

    widened, step = load_key_model(
        legacy_ckpt,
        new_lexicon,
        CPU,
        bert_config=TINY,
        char_table=CHAR_TABLE,
        allow_widen=True,
    )
    assert step == 12
    assert widened.emittable_characters == new_chars
    assert int(widened.decoder.emit_ids.numel()) == len(new_chars)

    expected_min_bias = float(old_model.head.decoder.bias.min().item())
    old_index = {ch: i for i, ch in enumerate(old_chars)}
    reader_index = reader_vocab.index
    for new_idx, ch in enumerate(new_chars):
        assert int(widened.decoder.emit_ids[new_idx]) == reader_index[ch]
        if ch in old_index:
            old_idx = old_index[ch]
            torch.testing.assert_close(
                widened.head.decoder.weight[new_idx].detach(),
                old_model.head.decoder.weight[old_idx].detach(),
            )
            assert float(widened.head.decoder.bias[new_idx].detach()) == pytest.approx(
                float(old_model.head.decoder.bias[old_idx].detach())
            )
        else:
            assert torch.isfinite(widened.head.decoder.weight[new_idx].detach()).all()
            assert float(widened.head.decoder.bias[new_idx].detach()) == pytest.approx(
                expected_min_bias
            )

    # 2. Direct remap_emittable_weights refuses shrinking (dropped source character).
    with pytest.raises(ValueError, match="absent from target emittable set"):
        remap_emittable_weights(
            old_model.state_dict(),
            source_characters=old_chars,
            target_lexicon=build_lexicon(readings, old_vocab, spans, emittable=old_chars[:-1]),
            target_emit_ids=emittable_ids(
                build_lexicon(readings, old_vocab, spans, emittable=old_chars[:-1]), reader_vocab
            ),
            target_state=old_model.state_dict(),
            path=legacy_ckpt,
        )

    # 3. save_distill_checkpoint persists "characters" and recorded_characters round-trips it.
    opt = torch.optim.SGD(widened.parameters(), lr=1e-3)
    saved_path = save_distill_checkpoint(
        tmp_path / "distill",
        widened,
        opt,
        step=25,
        config=DistillTrainConfig(distill=DistillConfig()),
    )
    assert recorded_characters(saved_path) == new_chars

    reloaded, reloaded_step = load_key_model(saved_path, new_lexicon, CPU, bert_config=TINY)
    assert reloaded_step == 25
    assert reloaded.emittable_characters == new_chars
    torch.testing.assert_close(reloaded.head.decoder.weight, widened.head.decoder.weight)

    # 4. write_key_bundle exports the widened model cleanly and passes its internal tree checks.
    legality = Legality.load(
        new_lexicon.characters,
        char_table=CHAR_TABLE,
        typo_table=TYPO_TABLE,
        syllables=SYLLABLES,
    )
    bundle_dir = tmp_path / "bundle"
    manifest_path = write_key_bundle(
        reloaded,
        reloaded_step,
        new_lexicon,
        legality,
        KeyTokenizer(),
        bundle_dir,
    )
    assert manifest_path.is_file()
    manifest = KeyManifest.read(bundle_dir)
    assert manifest.dims.emitted == len(new_chars)
    assert manifest.characters == new_chars


def test_qwen_teacher_adapter_widening_preserves_lora_head_and_residue(tmp_path: Path) -> None:
    tok = _FakeTokenizer()
    old_chars = tuple(sorted(("我", "爱", "北", "京", "中", "国", "弑", "玑")))
    # Add both single-token ("天", "人") and multi-byte residue ("一", "龘") characters
    # whose code points interleave with old_chars.
    new_chars = tuple(sorted([*old_chars, "一", "天", "人", "龘"]))
    assert [new_chars.index(ch) for ch in old_chars] != list(range(len(old_chars)))

    old_vocab = EmittableVocab.build(old_chars, tok)
    new_vocab = EmittableVocab.build(new_chars, tok)
    lora = LoraConfig(rank=4, alpha=8.0, targets=TEACHER_LORA_TARGETS)

    parent = QwenTeacher(_tiny_qwen35(), old_vocab, lora, gradient_checkpointing=False)
    with torch.no_grad():
        for param in parent.parameters():
            if param.requires_grad:
                param.copy_(torch.randn_like(param))
    parent_state = parent.adapter_state_dict()

    # Save and verify recorded_teacher_characters round-trip.
    opt = torch.optim.SGD([p for p in parent.parameters() if p.requires_grad], lr=1e-3)
    ckpt_path = save_teacher_checkpoint(
        tmp_path / "teacher",
        parent,
        opt,
        step=5,
        config=TeacherTrainConfig(lora_rank=4, lora_alpha=8.0, gradient_checkpointing=False),
    )
    assert recorded_teacher_characters(ckpt_path) == old_chars

    widened = QwenTeacher(_tiny_qwen35(), new_vocab, lora, gradient_checkpointing=False)
    init_emit = widened.emit_head.weight.detach().clone()
    init_res = widened.residue_embed.weight.detach().clone()

    # Loading widened shape without source_characters raises a clear ValueError.
    with pytest.raises(ValueError, match="pass source_characters to widen"):
        widened.load_adapter_state_dict(parent_state)

    widened.load_adapter_state_dict(parent_state, source_characters=old_chars, tokenizer=tok)

    # Every LoRA weight matches parent verbatim.
    for name, param in widened.named_parameters():
        if param.requires_grad and name not in {"emit_head.weight", "residue_embed.weight"}:
            torch.testing.assert_close(param.detach(), parent_state[name])

    # Existing emit_head rows and <eos> copied by character key; new rows keep Qwen init.
    old_idx = old_vocab.char_to_emit()
    for new_i, ch in enumerate(new_chars):
        if ch in old_idx:
            torch.testing.assert_close(
                widened.emit_head.weight[new_i].detach(),
                parent.emit_head.weight[old_idx[ch]].detach(),
            )
        else:
            torch.testing.assert_close(widened.emit_head.weight[new_i].detach(), init_emit[new_i])
    torch.testing.assert_close(
        widened.emit_head.weight[new_vocab.eos_emit_id].detach(),
        parent.emit_head.weight[old_vocab.eos_emit_id].detach(),
    )

    # Existing residue_embed rows copied by character key; new residue rows keep byte-piece mean.
    old_res_by_char = {old_chars[eid]: i for i, (eid, _) in enumerate(old_vocab.residue)}
    for new_res_i, (new_eid, _) in enumerate(new_vocab.residue):
        ch = new_chars[new_eid]
        if ch in old_res_by_char:
            torch.testing.assert_close(
                widened.residue_embed.weight[new_res_i].detach(),
                parent.residue_embed.weight[old_res_by_char[ch]].detach(),
            )
        else:
            torch.testing.assert_close(
                widened.residue_embed.weight[new_res_i].detach(), init_res[new_res_i]
            )
