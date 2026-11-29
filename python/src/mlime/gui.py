"""Score a GUI input-method run exactly as ``mlime eval rime`` scores RIME.

Issue #59. Apple Pinyin, Sogou and Baidu expose no API a harness could bind,
so ``macos/ImeDrive`` types each record's keystrokes into a text view of its
own process through ``CGEvent``, reads the candidate window through the
accessibility tree, and accepts the first candidate until the composition is
consumed -- the sentence a user gets by pressing space. It writes one JSON
line per record: the record index, the engine, the committed text, the first
candidate page and the wall time.

This module joins those lines with the eval set (the committed text is scored
against the record's expected text, as everywhere else), restricts to a slice
with the same keyed split ``EvalRecord::digest`` implements -- BLAKE2b-64 of
the record's fields, dev share 0.0905 -- and reuses ``rime.evaluate`` so every
field means what the RIME row means.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from mlime.rescore import DumpedRecord
from mlime.rime import RimeResult, Typed, evaluate

#: The share of each eval set reserved for tuning, as in
#: ``ime-eval``'s ``--dev-share 0.0905``.
DEV_SHARE = 0.0905

#: Non-candidate AX chrome headers Apple's TextInputUI panel prepends to its
#: candidate list ("列表"/"精选" in Chinese locale, "list" in English).
AX_CHROME_HEADERS: frozenset[str] = frozenset({"列表", "精选", "list"})


class BucketMetrics(TypedDict):
    """Exact and fair first-page metrics for one length bucket."""

    records: int
    top1: float
    top2: float
    first_page_5: float
    length_mismatches: int


def _clean_candidates(first_page: Sequence[str]) -> tuple[str, ...]:
    """Strip leading AX chrome headers so candidate slots align across engines."""
    start = 0
    while start < len(first_page) and first_page[start] in AX_CHROME_HEADERS:
        start += 1
    return tuple(first_page[start:])


def _bucket_metrics(items: Sequence[Typed]) -> BucketMetrics:
    """Compute exact top-1, cleaned top-2 / first-page-5 and length mismatches."""
    total = len(items)
    if total == 0:
        return {
            "records": 0,
            "top1": 0.0,
            "top2": 0.0,
            "first_page_5": 0.0,
            "length_mismatches": 0,
        }
    top1_hits = 0
    top2_hits = 0
    fp5_hits = 0
    mismatches = 0
    for item in items:
        expected = item.record.text
        cleaned = _clean_candidates(item.first_page)
        if item.committed == expected:
            top1_hits += 1
            top2_hits += 1
            fp5_hits += 1
        elif expected in cleaned[:2]:
            top2_hits += 1
            fp5_hits += 1
        elif expected in cleaned[:5]:
            fp5_hits += 1
        if len(item.committed) != len(expected):
            mismatches += 1
    return {
        "records": total,
        "top1": top1_hits / total,
        "top2": top2_hits / total,
        "first_page_5": fp5_hits / total,
        "length_mismatches": mismatches,
    }


def digest(pinyin: str, text: str, context: str | None) -> int:
    """The record's 64-bit digest, identical to ``EvalRecord::digest`` in Rust.

    BLAKE2b with an 8-byte output over the pinyin, a NUL, the text, a NUL and
    the context (empty string where the record has none), read big-endian.
    """
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(pinyin.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(text.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update((context or "").encode("utf-8"))
    return int.from_bytes(hasher.digest(), "big")


def slice_indices(rows: Sequence[dict[str, Any]], slice_: str, dev_share: float) -> list[int]:
    """The eval-set indices belonging to *slice_* ("test", "dev" or "all").

    A record is development data when ``digest / u64::MAX < dev_share`` — the
    same comparison ``Slice::holds`` makes, done in f64 in all three
    implementations so every u64 classifies identically. A typo twin's record
    is identified by its ``clean`` keystrokes, as ``EvalRecord::digest`` does,
    so the twin slices exactly as its parent.
    """
    if slice_ not in ("dev", "test", "all"):
        raise ValueError(f"slice {slice_!r} is not one of 'dev', 'test', 'all'")
    assert 0.0 <= dev_share <= 1.0, f"dev_share {dev_share} is not a share"
    u64_max = float(2**64 - 1)
    dev = {
        index
        for index, row in enumerate(rows)
        if float(
            digest(
                str(row.get("clean") or row["pinyin"]),
                str(row["text"]),
                row.get("context") or None,
            )
        )
        / u64_max
        < dev_share
    }
    if slice_ == "dev":
        return sorted(dev)
    if slice_ == "test":
        return [index for index in range(len(rows)) if index not in dev]
    return list(range(len(rows)))


def read_eval_set(path: Path) -> list[dict[str, Any]]:
    """The eval set's rows, in file order."""
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass(frozen=True)
class GuiRow:
    """One line of an ime-drive results file."""

    index: int
    committed: str
    first_page: tuple[str, ...]
    wall_ms: int
    candidate_window: bool


def read_results(path: Path) -> tuple[dict[str, Any], list[GuiRow]]:
    """The run's meta line (if any) and one row per typed record.

    Strict: nothing is skipped silently. A line that fails to parse — most
    often a torn tail from a killed run — raises a ValueError saying to start
    the driver again on the same --out path (it repairs the tail). The meta
    line is the first line of the file; a second one, or a duplicate record
    index, is an error too.
    """
    meta: dict[str, Any] = {}
    rows: list[GuiRow] = []
    seen: set[int] = set()
    repair = f"start the driver again on {path} as its --out path (it repairs the tail)"
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{path}:{number}: unreadable journal line ({error}); {repair}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: journal line is not an object; {repair}")
        if "record" not in record:
            if number == 1:
                meta = record
                continue
            raise ValueError(f"{path}:{number}: a meta line past the first line; {repair}")
        try:
            row = GuiRow(
                index=int(record["record"]),
                committed=str(record["committed"]),
                first_page=tuple(str(s) for s in record.get("first_page", [])),
                wall_ms=int(record["wall_ms"]),
                candidate_window=bool(record.get("candidate_window", True)),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{path}:{number}: malformed journal line ({error}); {repair}"
            ) from error
        if row.index in seen:
            raise ValueError(f"{path}:{number}: record {row.index} appears twice; {repair}")
        seen.add(row.index)
        rows.append(row)
    return meta, rows


@dataclass(frozen=True)
class GuiReport:
    """What one engine did on one slice of one eval set."""

    engine: str
    meta: dict[str, Any]
    result: RimeResult
    rows: tuple[GuiRow, ...]
    typed: tuple[Typed, ...]
    top2: float
    first_page_5: float
    buckets: dict[str, BucketMetrics]

    @property
    def wall_ms(self) -> tuple[int, ...]:
        """Per-record wall times, in record order."""
        return tuple(row.wall_ms for row in self.rows)

    def as_dict(self) -> dict[str, object]:
        """A JSON-friendly view, with every sentence so the answers can be inspected."""
        return {
            "engine": self.engine,
            "run": self.meta,
            "result": self.result.as_dict(),
            "top2": self.top2,
            "first_page_5": self.first_page_5,
            "buckets": self.buckets,
            "wall_ms": {
                "total": sum(self.wall_ms),
                "mean": statistics.mean(self.wall_ms) if self.wall_ms else 0.0,
                "median": statistics.median(self.wall_ms) if self.wall_ms else 0.0,
            },
            "typed": [
                {
                    "record": t.record.index,
                    "expected": t.record.text,
                    "committed": t.committed,
                    "first_page": list(t.first_page),
                    "wall_ms": row.wall_ms,
                    "candidate_window": row.candidate_window,
                }
                for t, row in zip(self.typed, self.rows, strict=True)
            ],
        }

    def render(self) -> str:
        """A few lines for the terminal."""
        r = self.result
        wall = f"{sum(self.wall_ms) / 60000:.1f} min" if self.wall_ms else "0 min"
        lines = [
            f"engine {self.engine} ({self.meta.get('input_source_id', 'no meta')})",
            f"{r.records} records: top-1 {r.top1:.4f}, top-2 {self.top2:.4f}, "
            f"first-page-5 {self.first_page_5:.4f}, "
            f"first page exact {r.first_page_exact:.4f}, "
            f"characters right {r.characters_right:.4f} of {r.characters}, "
            f"length mismatches {r.length_mismatches}, wall {wall}",
        ]
        for name, bucket in self.buckets.items():
            lines.append(
                f"  {name} ({bucket['records']}): "
                f"top-1 {bucket['top1']:.4f}, top-2 {bucket['top2']:.4f}, "
                f"first-page-5 {bucket['first_page_5']:.4f}, "
                f"length mismatches {bucket['length_mismatches']}"
            )
        return "\n".join(lines)


def measure(
    results: Path, eval_set: Path, engine: str, slice_: str = "test", dev_share: float = DEV_SHARE
) -> GuiReport:
    """Score the committed sentences of *results* against *eval_set*'s *slice_*.

    Only result lines naming a record in the slice are scored; a record the
    harness never typed contributes nothing. The file must have been typed
    with a --slice that covers what is scored ("all" covers any slice, and is
    what files written before --slice existed count as).
    """
    rows = read_eval_set(eval_set)
    keep = set(slice_indices(rows, slice_, dev_share))
    meta, gui_rows = read_results(results)
    ran_engine = meta.get("engine")
    if ran_engine is not None and ran_engine != engine:
        raise ValueError(
            f"{results} was typed by engine {ran_engine!r}, not {engine!r}; "
            "a mismatched report would carry the wrong engine's name"
        )
    ran = meta.get("slice", "all")
    if ran not in ("all", slice_):
        raise ValueError(f"{results} was typed with --slice {ran}; cannot score the {slice_} slice")
    kept = [row for row in gui_rows if row.index in keep]
    if not kept:
        raise ValueError(f"{results} holds no records of the {slice_} slice of {eval_set}")
    typed = [
        Typed(
            record=DumpedRecord(
                index=row.index,
                text=str(rows[row.index]["text"]),
                pinyin=str(rows[row.index]["pinyin"]),
                context=rows[row.index].get("context"),
                hypotheses=(),
            ),
            committed=row.committed,
            first_page=row.first_page,
        )
        for row in kept
    ]
    overall = _bucket_metrics(typed)
    buckets: dict[str, BucketMetrics] = {
        "han_le_9": _bucket_metrics([t for t in typed if len(t.record.text) <= 9]),
        "han_ge_10": _bucket_metrics([t for t in typed if len(t.record.text) >= 10]),
        "keys_le_64": _bucket_metrics([t for t in typed if len(t.record.pinyin) <= 64]),
        "keys_gt_64": _bucket_metrics([t for t in typed if len(t.record.pinyin) > 64]),
    }
    return GuiReport(
        engine=engine,
        meta=meta,
        result=evaluate(typed),
        rows=tuple(kept),
        typed=tuple(typed),
        top2=overall["top2"],
        first_page_5=overall["first_page_5"],
        buckets=buckets,
    )


def write_report(report: GuiReport, out: Path) -> None:
    """Write the report, with every committed sentence, as JSON."""
    out.write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n", "utf-8")
