"""Stage A student on-policy beam generator for Phase 3 distillation (#361).

Decodes corpus shards through the key-level student's KV-cached constrained
search (:class:`~mlime.train.key_eval.KeyDecoder`) and writes resumable
per-shard Zstd Parquet files with ``(id, context, keys, text, candidates)``
where ``candidates[0] == text`` (gold) followed by the student's deduplicated
top-k beam hypotheses.

Stage B (``mlime train label-teacher --candidates-dir``) reads these shards
and scores gold + student beams directly with the 27B teacher in a single
prefill-sharing pass, avoiding 27B autoregressive beam decoding (~5x cheaper)
while focusing distillation directly on the student's own beam errors.
"""

from __future__ import annotations

import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from mlime.logging import log
from mlime.train.arbitration import ReadingArbitration
from mlime.train.key_eval import KeyDecoder, KeyRecord, KeyWeights
from mlime.train.keys import KeyFrontConfig, KeySampleBuilder
from mlime.train.samples import Augmentation, read_pair
from mlime.train.spans import SpanVocab
from mlime.train.teacher import select_training_shards
from mlime.train.units import UnitMatcher
from mlime.typo import NoiseModel, default_typo_table


def _candidates_parquet_schema() -> pa.Schema:
    return pa.schema(
        [
            ("id", pa.string()),
            ("context", pa.string()),
            ("keys", pa.string()),
            ("text", pa.string()),
            ("candidates", pa.list_(pa.string())),
        ]
    )


def write_candidates_parquet(rows: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    """Atomically write Stage A student beam rows as a Zstd Parquet shard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    normalised = [{**row, "context": row.get("context")} for row in rows]
    table = pa.Table.from_pylist(normalised, schema=_candidates_parquet_schema())
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)


def _merge_candidate_parts(
    part_paths: Sequence[Path],
    tail_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Atomically combine partial Stage A Parquet files and *tail_rows* into *out_path*."""
    tables = [pq.read_table(p) for p in part_paths]
    if tail_rows:
        normalised = [{**row, "context": row.get("context")} for row in tail_rows]
        tables.append(pa.Table.from_pylist(normalised, schema=_candidates_parquet_schema()))
    merged = (
        pa.concat_tables(tables)
        if tables
        else pa.Table.from_pylist([], schema=_candidates_parquet_schema())
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(merged, tmp, compression="zstd")
    tmp.replace(out_path)
    for part in part_paths:
        part.unlink(missing_ok=True)


DEFAULT_BEAM_WEIGHTS = KeyWeights(beta=2.0, gamma=1.0, viterbi=False)


def generate_student_beams(
    decoder: KeyDecoder,
    samples_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    *,
    weights: KeyWeights = DEFAULT_BEAM_WEIGHTS,
    shards: Sequence[str] | None = None,
    held_out: Sequence[str] | None = None,
    skip_shards: int = 0,
    typos: bool = True,
    typo_table: Path | None = None,
    unit_initials: float = 0.0,
    unit_lexicon: Path | None = None,
    context_dropout: float = 0.25,
    seed: int = 0,
    max_per_shard: int | None = None,
    batch_records: int = 256,
    checkpoint_every_rows: int = 2000,
) -> dict[str, Any]:
    """Decode training shards with the student *decoder* into Stage A Parquet shards (#361).

    Resumable per shard and mid-shard via ``.part-*.parquet`` checkpoints.
    Context dropout uses the same deterministic per-shard RNG seeding as
    :func:`~mlime.train.teacher.label_corpus_shards`.
    """
    if skip_shards < 0:
        raise ValueError(f"skip_shards must be non-negative, got {skip_shards}")
    spans = SpanVocab.load()
    arbitration = ReadingArbitration.load(spans)
    noise: NoiseModel | None = None
    if typos:
        table_path = typo_table or default_typo_table()
        if table_path is None:
            raise FileNotFoundError("no typo.json found; pass --typo-table")
        noise = NoiseModel.load(table_path)
    units: UnitMatcher | None = None
    if unit_initials > 0.0:
        if unit_lexicon is None:
            raise ValueError("unit_initials > 0 requires unit_lexicon")
        units = UnitMatcher.load(unit_lexicon)

    lexicon = decoder.lexicon
    characters = lexicon.characters
    builder = KeySampleBuilder(
        lexicon,
        spans,
        arbitration,
        decoder.legality,
        KeyFrontConfig(),
        augmentation=Augmentation(typos=typos, unit_initials=unit_initials),
        seed=seed,
        noise=noise,
        units=units,
    )
    selected = select_training_shards(samples_dir, shards=shards, held_out=held_out)
    decoder.model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    written_shards = 0
    skipped_shards = 0
    total_rows = 0
    step_size = max(1, batch_records)
    flush_rows = max(1, checkpoint_every_rows)

    for shard_idx, shard_path in enumerate(selected):
        if shard_idx < skip_shards:
            continue
        out_pq = out_dir / shard_path.name
        if out_pq.is_file():
            skipped_shards += 1
            log.info("student beam shard skipped (exists)", shard=shard_path.name)
            continue

        part_prefix = f".{shard_path.stem}.part-"
        existing_parts = sorted(out_dir.glob(f"{part_prefix}*.parquet"))
        done_ids: set[str] = set()
        for part in existing_parts:
            col = pq.read_table(part, columns=["id"]).column("id").to_pylist()
            done_ids.update(str(x) for x in col)
        if done_ids:
            log.info(
                "student beam shard resumed",
                shard=shard_path.name,
                parts=len(existing_parts),
                done=len(done_ids),
            )

        ctx_rng = random.Random(seed + 4_000_003 + shard_idx * 9973)
        pending: list[tuple[str, KeyRecord]] = []
        eligible_seen = 0
        for sample, syls in read_pair(shard_path, labels_dir):
            ex = builder.build(sample, syls, epoch=0)
            if ex is None:
                continue
            text = "".join(characters[t] for t in ex.targets)
            drop_ctx = ex.context is None or ctx_rng.random() < context_dropout
            ctx = None if drop_ctx else ex.context
            eligible_seen += 1
            if ex.id not in done_ids:
                pending.append(
                    (
                        ex.id,
                        KeyRecord(record=eligible_seen - 1, keys=ex.keys, text=text, context=ctx),
                    )
                )
            if max_per_shard is not None and eligible_seen >= max_per_shard:
                break

        part_paths = list(existing_parts)
        next_part_idx = len(part_paths)
        part_rows: list[dict[str, Any]] = []
        decoded_new = 0
        t0 = time.monotonic()

        for start in range(0, len(pending), step_size):
            chunk = pending[start : start + step_size]
            records = [rec for _, rec in chunk]
            hyps_batch = decoder.decode(records, [weights])[0]
            for (rec_id, rec), hyps in zip(chunk, hyps_batch, strict=True):
                candidates: list[str] = [rec.text]
                seen_cands: set[str] = {rec.text}
                for hyp in hyps:
                    cand = "".join(characters[idx] for idx in hyp.ids)
                    if cand and cand not in seen_cands:
                        seen_cands.add(cand)
                        candidates.append(cand)
                part_rows.append(
                    {
                        "id": rec_id,
                        "context": rec.context,
                        "keys": rec.keys,
                        "text": rec.text,
                        "candidates": candidates,
                    }
                )
            decoded_new += len(chunk)
            if len(part_rows) >= flush_rows:
                part_path = out_dir / f"{part_prefix}{next_part_idx:05d}.parquet"
                write_candidates_parquet(part_rows, part_path)
                part_paths.append(part_path)
                next_part_idx += 1
                part_rows.clear()
                elapsed = time.monotonic() - t0
                log.info(
                    "student beam shard checkpoint",
                    shard=shard_path.name,
                    done=len(done_ids) + decoded_new,
                    total=len(done_ids) + len(pending),
                    rec_per_sec=round(decoded_new / max(1e-6, elapsed), 2),
                )

        if part_paths:
            _merge_candidate_parts(part_paths, part_rows, out_pq)
        else:
            write_candidates_parquet(part_rows, out_pq)
        shard_total = len(done_ids) + decoded_new
        written_shards += 1
        total_rows += shard_total
        elapsed = time.monotonic() - t0
        log.info(
            "student beam shard written",
            shard=shard_path.name,
            rows=shard_total,
            rec_per_sec=round(decoded_new / max(1e-6, elapsed), 2),
        )

    return {
        "written_shards": written_shards,
        "skipped_shards": skipped_shards,
        "total_rows": total_rows,
    }
