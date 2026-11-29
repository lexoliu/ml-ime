"""The GUI harness's scoring: keyed slice selection and `evaluate` parity."""

import json
import math
from pathlib import Path

import pytest

from mlime.gui import (
    DEV_SHARE,
    BucketMetrics,
    _clean_candidates,
    digest,
    measure,
    read_results,
    slice_indices,
    write_report,
)


def _eval_rows() -> list[dict[str, object]]:
    return [
        {"pinyin": "zhongguo", "text": "中国", "context": None},
        {"pinyin": "renmin", "text": "人民"},
        {"pinyin": "yinhang", "text": "银行", "context": "我要去"},
        {"pinyin": "beijing", "text": "北京", "context": None},
        {"pinyin": "tianqi", "text": "天气", "context": "今天的"},
    ]


def _write(tmp_path: Path, name: str, lines: list[dict[str, object]]) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n")
    return path


def test_digest_matches_the_rust_layout() -> None:
    import hashlib

    expected = hashlib.blake2b(b"zhongguo\x00\xe4\xb8\xad\xe5\x9b\xbd\x00", digest_size=8)
    assert digest("zhongguo", "中国", None) == int.from_bytes(expected.digest(), "big")
    # A missing context is hashed as the empty string.
    assert digest("zhongguo", "中国", None) == digest("zhongguo", "中国", "")


def test_slice_indices_splits_on_the_share() -> None:
    rows = _eval_rows()
    assert slice_indices(rows, "dev", 0.0) == []
    assert slice_indices(rows, "test", 0.0) == list(range(5))
    assert slice_indices(rows, "test", 1.0) == []
    dev = slice_indices(rows, "dev", DEV_SHARE)
    test = slice_indices(rows, "test", DEV_SHARE)
    assert sorted(dev + test) == list(range(5))
    assert not set(dev) & set(test)


def test_slice_boundary_matches_the_rust_formula() -> None:
    # Golden digests: BLAKE2b-64 of pinyin \x00 text \x00 context, big-endian;
    # dev iff float(digest) / float(u64::MAX) < share, as Rust's Slice::holds.
    golden = [
        ("zhongguo", "中国", None, 1483103352520586474, "dev"),
        ("renmin", "人民", None, 5258366442535009459, "test"),
        ("yinhang", "银行", "我要去", 9404986330596425458, "test"),
        ("beijing", "北京", None, 8823118165217649467, "test"),
        ("tianqi", "天气", "今天的", 17299626687068035301, "test"),
    ]
    rows = [{"pinyin": p, "text": t, "context": c} for p, t, c, _, _ in golden]
    for index, (pinyin, text, context, expected, side) in enumerate(golden):
        assert digest(pinyin, text, context) == expected
        assert index in slice_indices(rows, side, DEV_SHARE)
        assert index not in slice_indices(rows, "dev" if side == "test" else "test", DEV_SHARE)

    # Within a few ulps of the threshold the strict `<` still decides, exactly
    # as Rust's `f64 < f64` does.
    ratio = float(golden[0][3]) / float(2**64 - 1)
    assert slice_indices(rows, "dev", ratio) == []  # equal is not under the share
    assert slice_indices(rows, "dev", math.nextafter(ratio, math.inf)) == [0]
    assert slice_indices(rows, "dev", math.nextafter(ratio, -math.inf)) == []


def test_slice_indices_rejects_an_unknown_slice() -> None:
    with pytest.raises(ValueError, match="dev"):
        slice_indices(_eval_rows(), "devs", DEV_SHARE)


def test_measure_scores_like_eval_rime(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path,
        "results.jsonl",
        [
            {"type": "meta", "engine": "apple", "input_source_id": "com.apple.inputmethod.X"},
            {"record": 0, "committed": "中国", "first_page": ["中国", "种过"], "wall_ms": 10},
            {"record": 1, "committed": "人名", "first_page": ["人名"], "wall_ms": 20},
            {"record": 2, "committed": "银行", "first_page": ["银行"], "wall_ms": 30},
            {
                "record": 3,
                "committed": "",
                "first_page": [],
                "wall_ms": 40,
                "candidate_window": False,
            },
            {"record": 4, "committed": "天气", "first_page": ["天气"], "wall_ms": 50},
        ],
    )
    meta, rows = read_results(results)
    assert meta["input_source_id"] == "com.apple.inputmethod.X"
    assert rows[3].candidate_window is False

    report = measure(results, eval_set, "apple", slice_="all")
    r = report.result
    assert r.records == 5
    assert r.top1 == pytest.approx(3 / 5)
    assert r.first_page_exact == pytest.approx(3 / 5)
    assert r.beam_top1 is None
    assert r.characters == 10
    # 人名 keeps one of two characters; the empty commit keeps none.
    assert r.characters_right == pytest.approx((2 + 1 + 2 + 0 + 2) / 10)
    assert r.length_mismatches == 1  # only the empty commit differs in length

    assert report.wall_ms == (10, 20, 30, 40, 50)
    rendered = report.render()
    assert "apple" in rendered and "top-1" in rendered

    out = tmp_path / "report.json"
    write_report(report, out)
    payload = json.loads(out.read_text())
    assert payload["engine"] == "apple"
    assert payload["result"]["records"] == 5
    assert payload["wall_ms"]["total"] == 150
    assert payload["typed"][3]["candidate_window"] is False


def test_measure_restricts_to_the_slice(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path,
        "results.jsonl",
        [{"record": i, "committed": "中国", "first_page": [], "wall_ms": 1} for i in range(5)],
    )
    report = measure(results, eval_set, "apple", slice_="test", dev_share=0.0)
    assert report.result.records == 5


def test_measure_rejects_a_slice_with_no_rows(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path, "results.jsonl", [{"record": 0, "committed": "x", "first_page": [], "wall_ms": 1}]
    )
    # dev_share 0 leaves no dev records, so scoring dev has nothing to say.
    with pytest.raises(ValueError, match="no records"):
        measure(results, eval_set, "apple", slice_="dev", dev_share=0.0)


def test_read_results_raises_on_a_torn_line(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"type": "meta", "engine": "apple"}\n'
        '{"record": 0, "committed": "\u4e2d\u56fd", "first_page": [], "wall_ms": 1}\n'
        '{"record": 1, "committed": "\u4eba'  # the torn tail a kill leaves behind
    )
    with pytest.raises(ValueError, match=r"results\.jsonl:3.*--out"):
        read_results(path)


def test_read_results_raises_on_duplicate_and_late_meta(tmp_path: Path) -> None:
    dup = _write(
        tmp_path,
        "dup.jsonl",
        [
            {"record": 0, "committed": "x", "first_page": [], "wall_ms": 1},
            {"record": 0, "committed": "y", "first_page": [], "wall_ms": 1},
        ],
    )
    with pytest.raises(ValueError, match="twice"):
        read_results(dup)
    # The meta line is the first line; a second meta line is an error.
    late = _write(
        tmp_path,
        "late.jsonl",
        [
            {"type": "meta", "engine": "apple"},
            {"record": 0, "committed": "x", "first_page": [], "wall_ms": 1},
            {"type": "meta", "engine": "apple"},
        ],
    )
    with pytest.raises(ValueError, match="meta"):
        read_results(late)


def test_measure_refuses_a_mismatched_engine(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path,
        "results.jsonl",
        [
            {"type": "meta", "engine": "apple", "slice": "all"},
            {"record": 0, "committed": "\u4e2d\u56fd", "first_page": [], "wall_ms": 1},
        ],
    )
    with pytest.raises(ValueError, match="sogou"):
        measure(results, eval_set, "sogou", slice_="test", dev_share=0.0)


def test_measure_refuses_a_mismatched_run_slice(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path,
        "results.jsonl",
        [
            {"type": "meta", "engine": "apple", "slice": "dev"},
            {"record": 0, "committed": "中国", "first_page": [], "wall_ms": 1},
        ],
    )
    with pytest.raises(ValueError, match="--slice dev"):
        measure(results, eval_set, "apple", slice_="test")
    # A run typed with --slice all covers every scoring slice.
    results_all = _write(
        tmp_path,
        "results-all.jsonl",
        [
            {"type": "meta", "engine": "apple", "slice": "all"},
            {"record": 0, "committed": "中国", "first_page": [], "wall_ms": 1},
        ],
    )
    report = measure(results_all, eval_set, "apple", slice_="test", dev_share=0.0)
    assert report.result.records == 1
    # Runs written before --slice existed have no meta field and count as all.
    results_plain = _write(
        tmp_path,
        "results-plain.jsonl",
        [{"record": 0, "committed": "中国", "first_page": [], "wall_ms": 1}],
    )
    scored = measure(results_plain, eval_set, "apple", slice_="test", dev_share=0.0)
    assert scored.result.records == 1


def test_clean_candidates_strips_leading_ax_chrome() -> None:
    assert _clean_candidates(["列表", "中国", "种过"]) == ("中国", "种过")
    assert _clean_candidates(["精选", "中国"]) == ("中国",)
    assert _clean_candidates(["list", "中国", "种过"]) == ("中国", "种过")
    assert _clean_candidates(["列表", "精选", "中国"]) == ("中国",)
    # Non-leading occurrences are genuine candidates and stay intact.
    assert _clean_candidates(["中国", "列表", "精选"]) == ("中国", "列表", "精选")
    assert _clean_candidates(["列表"]) == ()
    assert _clean_candidates([]) == ()


def test_measure_apple_chrome_stripping_and_first_page_5_cap(tmp_path: Path) -> None:
    eval_set = _write(tmp_path, "eval.jsonl", _eval_rows())
    results = _write(
        tmp_path,
        "apple.jsonl",
        [
            {"type": "meta", "engine": "apple", "slice": "all"},
            # Leading "列表" shifts slots: after stripping, "中国" sits at slot #2.
            {
                "record": 0,
                "committed": "种过",
                "first_page": ["列表", "种过", "中国", "中过", "终过", "众过"],
                "wall_ms": 10,
            },
            # After stripping "列表", "人民" sits at slot #7 (index 6):
            # counts in raw first_page_exact, NOT in fair first_page_5.
            {
                "record": 1,
                "committed": "人名",
                "first_page": ["列表", "人名", "仁民", "任敏", "韧民", "忍民", "认民", "人民"],
                "wall_ms": 20,
            },
            # Committed exact hit counts in top1, top2 and first_page_5 even if
            # first_page is empty.
            {"record": 2, "committed": "银行", "first_page": [], "wall_ms": 30},
        ],
    )
    report = measure(results, eval_set, "apple", slice_="all")
    assert report.result.top1 == pytest.approx(1 / 3)
    assert report.result.first_page_exact == pytest.approx(2 / 3)
    assert report.top2 == pytest.approx(2 / 3)
    assert report.first_page_5 == pytest.approx(2 / 3)

    payload = report.as_dict()
    assert payload["top2"] == pytest.approx(2 / 3)
    assert payload["first_page_5"] == pytest.approx(2 / 3)
    _assert_bucket(
        report.buckets["han_ge_10"],
        records=0,
        top1=0.0,
        top2=0.0,
        first_page_5=0.0,
        length_mismatches=0,
    )
    rendered = report.render()
    assert "top-2" in rendered and "first-page-5" in rendered


def _assert_bucket(
    bucket: BucketMetrics,
    *,
    records: int,
    top1: float,
    top2: float,
    first_page_5: float,
    length_mismatches: int,
) -> None:
    assert bucket["records"] == records
    assert bucket["top1"] == pytest.approx(top1)
    assert bucket["top2"] == pytest.approx(top2)
    assert bucket["first_page_5"] == pytest.approx(first_page_5)
    assert bucket["length_mismatches"] == length_mismatches


def test_measure_sogou_slot2_cloud_hit(tmp_path: Path) -> None:
    eval_set = _write(
        tmp_path,
        "eval.jsonl",
        [
            {"pinyin": "yunduanhouxuan", "text": "云端候选"},
            {"pinyin": "bendihouxuan", "text": "本地候选"},
        ],
    )
    results = _write(
        tmp_path,
        "sogou.jsonl",
        [
            {"type": "meta", "engine": "sogou", "slice": "all", "cloud_wait_ms": 600},
            # Sogou places its cloud candidate in slot #2 while Space commits slot #1.
            {
                "record": 0,
                "committed": "运段后选",
                "first_page": ["运段后选", "云端候选", "云段", "运段"],
                "wall_ms": 650,
                "chunk_commits": 0,
            },
            {
                "record": 1,
                "committed": "本地候选",
                "first_page": ["本地候选", "本地后选", "本地", "奔地"],
                "wall_ms": 640,
                "chunk_commits": 0,
            },
        ],
    )
    report = measure(results, eval_set, "sogou", slice_="all")
    assert report.result.top1 == pytest.approx(1 / 2)
    assert report.top2 == pytest.approx(1.0)
    assert report.first_page_5 == pytest.approx(1.0)


def test_measure_length_buckets(tmp_path: Path) -> None:
    eval_rows: list[dict[str, object]] = [
        # 9 Han chars (han_le_9), 18 keys (keys_le_64): exact top-1 hit.
        {"pinyin": "a" * 18, "text": "一二三四五六七八九"},
        # 10 Han chars (han_ge_10), 64 keys (keys_le_64): slot #2 hit, same length.
        {"pinyin": "b" * 64, "text": "一二三四五六七八九十"},
        # 12 Han chars (han_ge_10), 65 keys (keys_gt_64): slot #4 hit, length mismatch.
        {"pinyin": "c" * 65, "text": "甲乙丙丁戊己庚辛壬癸子丑"},
        # 4 Han chars (han_le_9), 70 keys (keys_gt_64): miss + length mismatch.
        {"pinyin": "d" * 70, "text": "春夏秋冬"},
    ]
    eval_set = _write(tmp_path, "eval.jsonl", eval_rows)
    results = _write(
        tmp_path,
        "results.jsonl",
        [
            {"type": "meta", "engine": "sogou", "slice": "all"},
            {
                "record": 0,
                "committed": "一二三四五六七八九",
                "first_page": ["一二三四五六七八九"],
                "wall_ms": 100,
            },
            {
                "record": 1,
                "committed": "错错错错错错错错错错",
                "first_page": ["错错错错错错错错错错", "一二三四五六七八九十"],
                "wall_ms": 200,
            },
            {
                "record": 2,
                "committed": "甲乙丙丁戊己",
                "first_page": ["甲乙丙丁戊己", "错1", "错2", "甲乙丙丁戊己庚辛壬癸子丑"],
                "wall_ms": 300,
                "chunk_commits": 1,
            },
            {
                "record": 3,
                "committed": "春夏秋",
                "first_page": ["春夏秋", "错1", "错2", "错3", "错4", "错5", "春夏秋冬"],
                "wall_ms": 400,
                "chunk_commits": 1,
            },
        ],
    )
    report = measure(results, eval_set, "sogou", slice_="all")
    buckets = report.buckets

    _assert_bucket(
        buckets["han_le_9"],
        records=2,
        top1=1 / 2,
        top2=1 / 2,
        first_page_5=1 / 2,
        length_mismatches=1,
    )
    _assert_bucket(
        buckets["han_ge_10"],
        records=2,
        top1=0.0,
        top2=1 / 2,
        first_page_5=1.0,
        length_mismatches=1,
    )
    _assert_bucket(
        buckets["keys_le_64"],
        records=2,
        top1=1 / 2,
        top2=1.0,
        first_page_5=1.0,
        length_mismatches=0,
    )
    _assert_bucket(
        buckets["keys_gt_64"],
        records=2,
        top1=0.0,
        top2=0.0,
        first_page_5=1 / 2,
        length_mismatches=2,
    )

    out = tmp_path / "report.json"
    write_report(report, out)
    payload = json.loads(out.read_text())
    assert set(payload["buckets"]) == {"han_le_9", "han_ge_10", "keys_le_64", "keys_gt_64"}
    assert payload["buckets"]["keys_gt_64"]["records"] == 2
    assert "keys_gt_64" in report.render()
