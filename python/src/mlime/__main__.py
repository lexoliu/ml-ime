"""Command line entry point for the ml-ime data pipeline.

The pipeline is four commands run in order -- ``corpus fetch``, ``corpus
prepare``, ``g2p annotate``, ``export eval-set`` -- with ``g2p probe`` and ``g2p
report`` alongside to check that the annotators work and to publish what they
agreed on. Every one of them takes ``--data-dir``, because the same commands run
against a checkout and inside a Kaggle kernel where no path is the same.

Heavy imports live inside the command bodies: loading an ONNX session or the
``datasets`` library to print ``--help`` would make the whole tool feel broken.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import typer

from mlime.data import DataLayout
from mlime.logging import configure

if TYPE_CHECKING:  # the training modules pull in torch; --help must not
    from collections.abc import Sequence

    from mlime.data import idiom_set
    from mlime.train.e2e_model import E2EConfig, KeyRankingConfig, RankingConfig
    from mlime.train.keys import FillTowerTraining, KeyFrontConfig
    from mlime.train.qwen_tower import QwenContextConfig
    from mlime.train.run import RunPaths, Slices

app = typer.Typer(help="ml-ime data pipeline", no_args_is_help=True)
corpus_app = typer.Typer(help="Acquire and filter training corpora", no_args_is_help=True)
g2p_app = typer.Typer(help="Dual pinyin annotation and its agreement report", no_args_is_help=True)
export_app = typer.Typer(help="Emit artefacts for the Rust side", no_args_is_help=True)
lexicon_app = typer.Typer(
    help="Manage external word-pinyin lexicons (Sogou scel, etc.)", no_args_is_help=True
)
train_app = typer.Typer(help="Route A training and the labels it needs", no_args_is_help=True)
eval_app = typer.Typer(help="Experiments over the decoder's output", no_args_is_help=True)
e2e_app = typer.Typer(help="The end-to-end model's runs", no_args_is_help=True)
app.add_typer(corpus_app, name="corpus")
app.add_typer(g2p_app, name="g2p")
app.add_typer(export_app, name="export")
app.add_typer(lexicon_app, name="lexicon")
app.add_typer(train_app, name="train")
app.add_typer(eval_app, name="eval")
app.add_typer(e2e_app, name="e2e")

#: A polyphone-dense sentence: 重 chong/zhong, 还 huan/hai, 得 de/dei, 绿 lv.
PROBE_SENTENCE = "他还了钱还差一点，我得到了那件重要的绿色东西"

DATA_DIR = typer.Option(Path("data"), "--data-dir", help="Root the pipeline reads and writes")
VERBOSE = typer.Option(False, "--verbose", "-v")
SOURCE = typer.Option(None, "--source", help="Source to use; repeatable, defaults to all")
EXCLUDE = typer.Option(
    None,
    "--exclude",
    help="JSON Lines file whose `text` fields are held out of the corpus; repeatable",
)

# What a route A command needs to know to read the corpus the way training will.
# Shared between `train route-a` and `train count-batches` because a count taken
# under a different token budget or a different seed is a count of a different
# run, and two copies of these definitions is how that happens.
LABELS = typer.Option(None, "--labels", help="Label shards; defaults to <data-dir>/labels")
CHAR_TABLE = typer.Option(None, "--char-table", help="ime-pinyin's char_pinyin.tsv")
EMITTABLE = typer.Option(
    None,
    "--emittable",
    help="One-character-per-line emittable character file (#214); defaults to the base "
    "tokenizer intersection (or the checkpoint's recorded set)",
)
TRAIN_SHARD = typer.Option(
    None,
    "--train-shard",
    help="Shard to train on; repeatable. Omitted, every shard that is not held out",
)
HELD_OUT_SHARD = typer.Option(
    None, "--held-out-shard", help="Shard to score but never train on; repeatable"
)
TOKEN_BUDGET = typer.Option(
    8192, "--token-budget", help="Padded positions per step, both towers together"
)
SEED = typer.Option(0, "--seed", help="Augmentation and initialisation seed")
RANKING = typer.Option(
    False,
    "--ranking/--no-ranking",
    help="Add the sequence-level ranking loss over each example's segmentations (#116)",
)
SEGMENTER = typer.Option(
    None, help="The ime-segment binary the ranking loss reads segmentations from"
)
RANK_SEGMENTATIONS = typer.Option(
    None, help="Readings of each example's keystrokes to rank over (default 8)"
)
RANK_BEAM = typer.Option(None, help="Beam width of the negative search (default 4)")
RANK_NEGATIVES = typer.Option(
    None, help="Negatives each example ranks the gold sentence against (default 8)"
)
RANK_WEIGHT = typer.Option(None, help="Weight of the ranking loss inside the total (default 1.0)")
CONTEXT_TOWER = typer.Option(
    None,
    "--context-tower",
    help="Read the context with this Qwen model (#222), such as Qwen/Qwen3-0.6B-Base; "
    "omitted, with the base model's own MacBERT tower",
)
CONTEXT_REVISION = typer.Option(
    None,
    "--context-revision",
    help="The Qwen model's commit; the pinned Qwen3-0.6B-Base one by default",
)
CONTEXT_LORA_RANK = typer.Option(
    0, "--context-lora-rank", help="LoRA rank on the Qwen tower's attention; 0 keeps it frozen"
)
CONTEXT_LORA_ALPHA = typer.Option(
    16.0, "--context-lora-alpha", help="LoRA alpha, with --context-lora-rank"
)
CONTEXT_LAYERS = typer.Option(
    None,
    "--context-layers",
    help="Keep only the Qwen tower's first N decoder blocks and read the context after "
    "block N (#237); the blocks above are never built. Omitted, every block",
)
CONTEXT_WARM_UP = typer.Option(
    False,
    "--context-warm-up/--no-context-warm-up",
    help="Train only the context path -- the gated blocks and the tower's additions (S0)",
)
KEYS = typer.Option(
    False,
    "--keys/--no-keys",
    help="Read keystrokes through a key front with a per-key CTC head (#223)",
)
KEY_FRONT_LAYERS = typer.Option(
    None, "--key-front-layers", help="Causal layers in the key front, with --keys (default 2)"
)
DISTILL_WEIGHT = typer.Option(
    None,
    "--distill-weight",
    help="Weight of the S1 distillation beside the constrained CTC, with --keys (default 1.0)",
)
FRAME_WEIGHT = typer.Option(
    None,
    "--frame-weight",
    help="Weight of the parent's per-position loss on the student's states in S1, with --keys "
    "(default 0: the term is left out)",
)
TRANSITION_WEIGHT = typer.Option(
    None,
    "--transition-weight",
    help="Weight of the decoder's transition term beside the constrained CTC in the joint "
    "stage (S2: --keys without --key-warm-up; default 1.0)",
)
UNIT_INITIALS = typer.Option(
    0.0,
    "--unit-initials",
    help="Probability that an idiom or internet phrase in a sentence is typed as initials whole; "
    "needs --unit-lexicon",
)
UNIT_LEXICON = typer.Option(
    None,
    "--unit-lexicon",
    help="The knowledge lexicon (`word<TAB>category` rows) whose idiom and internet entries "
    "are the units; needs --unit-initials",
)
CORRECT_SYLLABLES = typer.Option(
    True,
    "--correct-syllables/--no-correct-syllables",
    help="Let corrections read spans that are themselves syllables, with --keys",
)
DECODER_PRELUDE = typer.Option(
    False,
    "--decoder-prelude/--no-decoder-prelude",
    help="Feed the joint-stage decoder `<bos> context <sep>` before the sentence (#309)",
)
SCORE_EOS = typer.Option(
    False,
    "--score-eos/--no-score-eos",
    help="Include `<eos>` in the joint-stage decoder's vocabulary and sentence score (#309)",
)
KEY_WARM_UP = typer.Option(
    False,
    "--key-warm-up/--no-key-warm-up",
    help="Train only the key front and the CTC head, distilling the parent (S1)",
)
TRAIN_FILL_TOWER = typer.Option(
    False,
    "--train-fill-tower/--no-train-fill-tower",
    help="Train the fill tower too in the key warm-up, at --base-lr, against a frozen parent copy",
)
TRAIN_CROSS_ATTENTION = typer.Option(
    False,
    "--train-cross-attention/--no-train-cross-attention",
    help="With --train-fill-tower, train its gated context blocks too, against a frozen copy",
)


KEY_RANKING = typer.Option(
    False,
    "--key-ranking/--no-key-ranking",
    help="Add the sequence-level term over the key-level model's own constrained search to "
    "the joint stage (S4, #278); needs --keys",
)
KEY_RANK_BEAM = typer.Option(None, help="Beam width of each cover lane's search (default 8)")
KEY_RANK_NEGATIVES = typer.Option(
    None, help="Negatives each example ranks the gold sentence against (default 8)"
)
KEY_RANK_OTHER_LENGTHS = typer.Option(
    None, help="Lanes of the model's best cover of another length than the gold's (default 1)"
)
KEY_RANK_WEIGHT = typer.Option(
    None, help="Weight of the sequence-level term beside the joint stage's (default 0.05)"
)
KEY_RANK_BETA = typer.Option(
    None, help="The transition's weight in the sentence score, a constant of the stage (default 2)"
)
KEY_RANK_GAMMA = typer.Option(
    None, help="The correction cost's weight in the sentence score (default 1)"
)
KEY_RANK_OBJECTIVE = typer.Option(
    None, help="rank: softmax over the gold and the negatives; risk: their expected edit distance"
)
KEY_RANK_TEACHER_WEIGHT = typer.Option(
    None,
    help="Weight of the character LM teacher's KL term over the list (S5, #298); 0 is S4 "
    "(default 0). A positive weight needs --key-rank-teacher on every leg",
)
KEY_RANK_TEACHER_SCALE = typer.Option(
    None, help="The LM's log-probability's weight in the teacher's distribution (default 0.6)"
)


@app.callback()
def main() -> None:
    """ml-ime data pipeline."""


@app.command("gen-pinyin-tables")
def gen_pinyin_tables(
    out_dir: Path = typer.Option(
        Path("crates/ime-pinyin/data"), help="Directory to write the tables into"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Regenerate the syllable inventory and character->pinyin table from pypinyin."""
    configure(verbose)
    from mlime.data.pinyin_tables import build

    build(out_dir)


@app.command("gen-key-tree-fixture")
def gen_key_tree_fixture(
    out: Path = typer.Option(
        Path("crates/ime-neural/tests/fixtures/key-tree.json"), help="The fixture file to write"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Regenerate the tree-packing fixture the Rust session reproduces."""
    configure(verbose)
    from mlime.logging import log
    from mlime.train.key_tree import write_tree_fixture

    calls = write_tree_fixture(out)
    log.info("key_tree_fixture.written", path=str(out), calls=calls)


@app.command("gen-key-search-fixture")
def gen_key_search_fixture(
    data_dir: Path = typer.Option(
        Path("crates/ime-pinyin/data"), help="Directory holding the generated pinyin tables"
    ),
    legality_fixture: Path = typer.Option(
        Path("crates/ime-pinyin/tests/fixtures/legality.json"),
        help="The legality fixture the training key strings are read from",
    ),
    out: Path = typer.Option(
        Path("crates/ime-decode/tests/fixtures/key-search.json"),
        help="The fixture file to write",
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Regenerate the key-search fixture the Rust search reproduces."""
    configure(verbose)
    from mlime.legality import Legality
    from mlime.logging import log
    from mlime.train.key_search_fixture import write_search_fixture

    char_table = data_dir / "char_pinyin.tsv"
    legality = Legality.load(
        None,
        char_table=char_table,
        typo_table=data_dir / "typo.json",
        syllables=data_dir / "syllables.txt",
    )
    runs = write_search_fixture(legality, char_table, legality_fixture, out)
    log.info("key_search_fixture.written", path=str(out), runs=runs)


@app.command("probe-report")
def probe_report(
    log: Path = typer.Option(
        None, help="Probe log to read (defaults to the location the probe writes to)"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Summarise which applications supply text around the caret."""
    configure(verbose)
    from mlime.data.probe_report import DEFAULT_LOG, render, summarise

    render(summarise(log or DEFAULT_LOG))


@corpus_app.command("fetch")
def corpus_fetch(
    source: list[str] = SOURCE,
    data_dir: Path = DATA_DIR,
    limit: int = typer.Option(None, help="Stop after this many upstream documents"),
    verbose: bool = VERBOSE,
) -> None:
    """Stream the upstream corpora into normalised document shards."""
    configure(verbose)
    from mlime.data.corpus import SOURCES, fetch

    layout = DataLayout(data_dir)
    for name in _requested(source):
        fetch(SOURCES[name], layout.documents, limit)


@corpus_app.command("prepare")
def corpus_prepare(
    source: list[str] = SOURCE,
    data_dir: Path = DATA_DIR,
    char_table: Path = typer.Option(
        None, help="ime-pinyin's char_pinyin.tsv; found in the repository when omitted"
    ),
    context_segments: int = typer.Option(3, help="Preceding sentences or turns kept as context"),
    max_context_characters: int = typer.Option(256, help="Longest context carried per sample"),
    min_characters: int = typer.Option(4, help="Shortest target sentence kept"),
    max_characters: int = typer.Option(64, help="Longest target sentence kept"),
    min_han_ratio: float = typer.Option(0.9, help="Least share of Han characters in a target"),
    limit: int = typer.Option(None, help="Stop after this many samples per source"),
    verbose: bool = VERBOSE,
) -> None:
    """Split fetched documents into filtered, deduplicated samples with context."""
    configure(verbose)
    from mlime.data.corpus import default_char_table, load_reference_characters, prepare

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter(
            "no char_pinyin.tsv found above the working directory; pass --char-table"
        )
    layout = DataLayout(data_dir)
    prepare(
        layout.documents,
        layout.samples,
        load_reference_characters(table),
        _requested(source),
        context_segments=context_segments,
        max_context_characters=max_context_characters,
        min_characters=min_characters,
        max_characters=max_characters,
        min_han_ratio=min_han_ratio,
        limit=limit,
    )


@corpus_app.command("judge")
def corpus_judge(
    data_dir: Path = typer.Option(
        ...,
        "--data-dir",
        help="The streamed corpus root holding ingest/fineweb2-mined, or a candidate set's root",
    ),
    layout: Literal["mined", "candidates"] = typer.Option(
        "mined",
        "--input",
        help="mined: the mining run's state; candidates: a set written by write_candidates",
    ),
    entries: Path = typer.Option(
        None, help="#215's entry table; defaults to <data-dir>/inputs/entries-215.tsv"
    ),
    ordinary_cache: Path = typer.Option(
        None,
        help="Where jieba's pinned dictionary is kept; defaults to <data-dir>/.knowledge-cache",
    ),
    jev_concurrency: int = typer.Option(32, help="Jev requests in flight at once"),
    review_concurrency: int = typer.Option(32, help="Review-model requests in flight at once"),
    verbose: bool = VERBOSE,
) -> None:
    """Keep only the sentences that are natural usage of their entry, resuming.

    Reads JEV_API_KEY and MLIME_JUDGE_LLM_BASE_URL, _MODEL, _KEY_FILE and, optionally,
    _TEMPERATURE.
    """
    configure(verbose)
    from mlime.data import judge, knowledge

    ordinary = knowledge.read_ordinary_vocabulary(
        knowledge.fetch_ordinary_vocabulary(ordinary_cache or data_dir / ".knowledge-cache")
    )
    lexicon = judge.BoundaryLexicon.load(
        entries or data_dir / "inputs" / "entries-215.tsv", ordinary
    )
    candidates: judge.Candidates = (
        judge.MinedLayout(data_dir) if layout == "mined" else judge.CandidateSet(data_dir)
    )
    asyncio.run(
        judge.judge_with_endpoints(candidates, lexicon, jev_concurrency, review_concurrency)
    )


@g2p_app.command("probe")
def g2p_probe(
    sentence: str = typer.Option(PROBE_SENTENCE, help="Sentence to annotate with both systems"),
    g2pw_model: Path = typer.Option(None, help="Directory holding (or to hold) the g2pW model"),
    verbose: bool = VERBOSE,
) -> None:
    """Annotate one sentence with both systems and show them side by side."""
    configure(verbose)
    from mlime.data.probe import probe

    asyncio.run(probe(sentence, g2pw_model))


@g2p_app.command("annotate")
def g2p_annotate(
    data_dir: Path = DATA_DIR,
    limit: int = typer.Option(None, help="Stop after this many samples"),
    concurrency: int = typer.Option(8, help="Simultaneous requests in flight to the LLM"),
    batch_size: int = typer.Option(32, help="Sentences handed to the annotators at once"),
    g2pw_model: Path = typer.Option(None, help="Directory holding (or to hold) the g2pW model"),
    verbose: bool = VERBOSE,
) -> None:
    """Annotate prepared samples with both g2p systems and record where they agree."""
    configure(verbose)
    import itertools

    from mlime.data.corpus import Sample
    from mlime.data.g2p import annotate
    from mlime.data.g2pw_annotator import DEFAULT_MODEL_DIR, G2pwAnnotator
    from mlime.data.llm_annotator import LlmAnnotator
    from mlime.settings import LlmSettings

    layout = DataLayout(data_dir)
    samples = itertools.islice(Sample.read(layout.samples), limit)
    asyncio.run(
        annotate(
            samples,
            G2pwAnnotator(g2pw_model or DEFAULT_MODEL_DIR, batch_size=batch_size),
            LlmAnnotator.from_settings(LlmSettings.load(), concurrency=concurrency),
            layout.annotations,
            batch_size=batch_size,
        )
    )


@g2p_app.command("report")
def g2p_report(data_dir: Path = DATA_DIR, verbose: bool = VERBOSE) -> None:
    """Print the agreement rate, its frequency breakdown, and the worst characters."""
    configure(verbose)
    from mlime.data.g2p_report import report

    report(DataLayout(data_dir).annotations)


@export_app.command("eval-set")
def export_eval_set_command(
    data_dir: Path = DATA_DIR,
    out: Path = typer.Option(Path("data/eval.jsonl"), help="JSON Lines file to write"),
    size: int = typer.Option(1000, help="Number of evaluation items to draw"),
    seed: int = typer.Option(0, help="Sampling seed; the same seed reproduces the same set"),
    verbose: bool = VERBOSE,
) -> None:
    """Draw a seeded, source-stratified evaluation set from the agreed annotations."""
    configure(verbose)
    from mlime.data.export import export_eval_set
    from mlime.data.g2p import read_annotated

    export_eval_set(read_annotated(DataLayout(data_dir).annotations), out, size, seed)


@export_app.command("ngram-corpus")
def export_ngram_corpus_command(
    data_dir: Path = DATA_DIR,
    out: Path = typer.Option(Path("data/corpus.txt"), help="Plain text file to write"),
    exclude: list[Path] = EXCLUDE,
    verbose: bool = VERBOSE,
) -> None:
    """Dump prepared targets as one line each, minus the sentences held out for evaluation."""
    configure(verbose)
    from mlime.data.export import export_ngram_corpus, read_exclusions

    layout = DataLayout(data_dir)
    export_ngram_corpus(layout.samples, out, read_exclusions(exclude or ()))


@lexicon_app.command("fetch")
def lexicon_fetch(
    dict_slug: list[str] = typer.Option(
        None, "--dict", help="Dict slug to fetch; repeatable, defaults to all"
    ),
    data_dir: Path = DATA_DIR,
    verbose: bool = VERBOSE,
) -> None:
    """Download Sogou scel dictionaries and write word-pinyin lexicon shards."""
    configure(verbose)
    from mlime.data.scel import DICTS, fetch_lexicon

    slugs = tuple(dict_slug) if dict_slug else tuple(DICTS)
    unknown = set(slugs) - set(DICTS)
    if unknown:
        raise typer.BadParameter(f"unknown dict slug(s) {sorted(unknown)}; have {sorted(DICTS)}")

    layout = DataLayout(data_dir)
    counts = fetch_lexicon(slugs, layout.lexicon, layout.scel_cache)
    for slug, count in counts.items():
        typer.echo(f"{slug}: {count} entries")


@lexicon_app.command("knowledge")
def lexicon_knowledge(
    data_dir: Path = DATA_DIR,
    out: Path = typer.Option(
        Path("data/lexicon/knowledge.tsv"), help="The `word<TAB>category` lexicon to write"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Write the knowledge slice's lexicon from the fetched Sogou dictionaries and 梗百科."""
    configure(verbose)
    from mlime.data import knowledge

    layout = DataLayout(data_dir)
    ordinary = knowledge.read_ordinary_vocabulary(
        knowledge.fetch_ordinary_vocabulary(layout.root / ".knowledge-cache")
    )
    sources = [
        *knowledge.sogou_sources(layout.lexicon),
        knowledge.gengbaike_source(layout.root / "gengbaike" / "gengbaike.jsonl"),
    ]
    lexicon = knowledge.build(sources, ordinary)
    knowledge.write(lexicon, out)
    for category in sorted(set(lexicon.values())):
        typer.echo(f"{category}: {sum(c == category for c in lexicon.values())} entries")
    typer.echo(f"{out}: {len(lexicon)} entries")


@lexicon_app.command("arcs")
def lexicon_arcs(
    entries: Path = typer.Option(
        ..., help="The corpus audit's entries table (entry, category, occurrences, ...)"
    ),
    out: Path = typer.Option(..., help="The `word<TAB>category` arc lexicon to write"),
    min_occurrences: int = typer.Option(
        20, help="Keep the entries the corpus holds at least this often"
    ),
    category: list[str] = typer.Option(
        ["idiom"], "--category", help="A category to keep; repeat for several"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Write the key search's word-arc lexicon: the entries frequent enough to propose (#282)."""
    configure(verbose)
    from mlime.train.key_arcs import frequent_entries

    kept = frequent_entries(entries, category, min_occurrences)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{word}\t{kind}\n" for word, kind in kept), encoding="utf-8")
    typer.echo(f"wrote {len(kept)} entries to {out}")


@lexicon_app.command("list")
def lexicon_list() -> None:
    """Show the available Sogou dictionaries and their quality metadata."""
    from mlime.data.scel import DICTS

    for slug, d in DICTS.items():
        typer.echo(f"  {slug}  (id={d.id})  {d.name}")
        typer.echo(f"    quality: {d.quality}")
        typer.echo(f"    url: {d.detail_url}")
        typer.echo()


@train_app.command("gen-spans")
def train_gen_spans(
    out: Path = typer.Option(None, help="Where to write the table; defaults to the package's own"),
    syllables: Path = typer.Option(
        None, help="ime-pinyin's syllables.txt; found upwards when omitted"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Regenerate the typed-span table the fill tower is indexed by."""
    configure(verbose)
    from mlime.train.spans import TYPED_SPANS_PATH, build

    spans = build(out or TYPED_SPANS_PATH, syllables)
    typer.echo(f"{len(spans)} typed spans")


@train_app.command("labels")
def train_labels(
    data_dir: Path = DATA_DIR,
    out: Path = typer.Option(None, help="Where the label shards go; defaults to <data-dir>/labels"),
    shards: int = typer.Option(None, help="Stop after this many sample shards"),
    shard: list[str] = typer.Option(
        None, "--shard", help="Sample shard to label; repeatable, overrides --shards"
    ),
    batch_size: int = typer.Option(512, help="Sentences handed to g2pW at once"),
    onnx_batch_size: int = typer.Option(256, help="Query positions per ONNX call"),
    num_workers: int = typer.Option(
        None, help="DataLoader workers g2pW prepares batches with; platform default when omitted"
    ),
    g2pw_model: Path = typer.Option(None, help="Directory holding the g2pW model"),
    cuda: bool = typer.Option(False, help="Require the ONNX session to run on CUDA"),
    verbose: bool = VERBOSE,
) -> None:
    """Label the prepared samples with g2pW, one label shard per sample shard."""
    configure(verbose)
    from mlime.data.g2pw_annotator import DEFAULT_MODEL_DIR, G2pwAnnotator
    from mlime.train.labels import generate, load_cuda_annotator, select_shards

    layout = DataLayout(data_dir)
    model_dir = g2pw_model or DEFAULT_MODEL_DIR
    annotator = (
        load_cuda_annotator(model_dir, onnx_batch_size, num_workers)
        if cuda
        else G2pwAnnotator(model_dir, batch_size=onnx_batch_size, num_workers=num_workers)
    )
    labels = out or data_dir / "labels"
    counts = asyncio.run(
        generate(
            select_shards(layout.samples, shard, shards),
            labels,
            annotator,
            sentences_per_batch=batch_size,
            metrics=labels / "throughput.jsonl",
        )
    )
    typer.echo(
        f"{counts.labelled} labelled, {counts.refused} refused, "
        f"{counts.sentences_per_second:.1f} sentences/s"
    )


def route_a_paths(
    data_dir: Path,
    labels: Path | None,
    char_table: Path | None,
    out: Path,
    unit_lexicon: Path | None = None,
) -> RunPaths:
    """The paths a route A command reads and writes, with the table located.

    The import is inside the body for the same reason the commands' are: this
    module is also the one that prints ``--help``, and ``mlime.train.run`` pulls
    in torch.
    """
    from mlime.data.corpus import default_char_table
    from mlime.train.run import RunPaths

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    layout = DataLayout(data_dir)
    return RunPaths(
        samples=layout.samples,
        labels=labels or data_dir / "labels",
        char_table=table,
        out=out,
        unit_lexicon=unit_lexicon,
    )


def ranking_settings(
    ranking: bool,
    segmentations: int | None,
    beam: int | None,
    negatives: int | None,
    weight: float | None,
) -> RankingConfig | None:
    """The ranking loss's settings from its switch and its ``--rank-*`` knobs."""
    if not ranking:
        if any(value is not None for value in (segmentations, beam, negatives, weight)):
            raise typer.BadParameter("the --rank-* options set the ranking loss; pass --ranking")
        return None
    from mlime.train.e2e_model import RankingConfig

    default = RankingConfig()
    return RankingConfig(
        segmentations=default.segmentations if segmentations is None else segmentations,
        beam=default.beam if beam is None else beam,
        negatives=default.negatives if negatives is None else negatives,
        weight=default.weight if weight is None else weight,
    )


def key_ranking_settings(
    key_ranking: bool,
    keys: bool,
    key_warm_up: bool,
    beam: int | None,
    negatives: int | None,
    other_lengths: int | None,
    weight: float | None,
    beta: float | None,
    gamma: float | None,
    objective: str | None,
    teacher_weight: float | None,
    teacher_scale: float | None,
) -> KeyRankingConfig | None:
    """The key ranking term's settings from its switch and its ``--key-rank-*`` knobs."""
    knobs = (
        beam,
        negatives,
        other_lengths,
        weight,
        beta,
        gamma,
        objective,
        teacher_weight,
        teacher_scale,
    )
    if not key_ranking:
        if any(value is not None for value in knobs):
            raise typer.BadParameter(
                "the --key-rank-* options set the key ranking term; pass --key-ranking"
            )
        return None
    if not keys or key_warm_up:
        raise typer.BadParameter(
            "--key-ranking follows the joint stage; pass --keys without --key-warm-up"
        )
    from mlime.train.e2e_model import KeyRankingConfig

    default = KeyRankingConfig()
    try:
        return KeyRankingConfig(
            beam=default.beam if beam is None else beam,
            negatives=default.negatives if negatives is None else negatives,
            other_lengths=default.other_lengths if other_lengths is None else other_lengths,
            weight=default.weight if weight is None else weight,
            beta=default.beta if beta is None else beta,
            gamma=default.gamma if gamma is None else gamma,
            objective=default.objective if objective is None else objective,
            teacher_weight=default.teacher_weight if teacher_weight is None else teacher_weight,
            teacher_scale=default.teacher_scale if teacher_scale is None else teacher_scale,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


def context_settings(
    tower: str | None,
    revision: str | None,
    lora_rank: int,
    lora_alpha: float,
    layers: int | None,
) -> QwenContextConfig | None:
    """The Qwen context tower's settings from ``--context-*``; None keeps MacBERT's."""
    from mlime.train.qwen_tower import QWEN_REVISION, LoraConfig, QwenContextConfig

    if tower is None:
        if revision is not None or lora_rank or layers is not None:
            raise typer.BadParameter(
                "--context-revision, --context-lora-rank and --context-layers set the Qwen "
                "tower; pass --context-tower"
            )
        return None
    return QwenContextConfig(
        model=tower,
        revision=QWEN_REVISION if revision is None else revision,
        lora=LoraConfig(rank=lora_rank, alpha=lora_alpha) if lora_rank else None,
        layers=layers,
    )


def key_settings(
    keys: bool,
    layers: int | None,
    distill_weight: float | None,
    frame_weight: float | None,
    transition_weight: float | None,
    correct_syllables: bool,
    key_warm_up: bool,
    decoder_prelude: bool = False,
    score_eos: bool = False,
) -> KeyFrontConfig | None:
    """The key front's settings from ``--keys`` and its knobs; None is the span model.

    Each loss weight belongs to one stage: ``--distill-weight`` and
    ``--frame-weight`` to the warm-up (``--key-warm-up``, S1),
    ``--transition-weight`` to the joint stage (S2); the other stage refuses
    them rather than leave them unread.
    """
    if not keys:
        knobs = (layers, distill_weight, frame_weight, transition_weight)
        if (
            any(knob is not None for knob in knobs)
            or not correct_syllables
            or decoder_prelude
            or score_eos
        ):
            raise typer.BadParameter(
                "--key-front-layers, --distill-weight, --frame-weight, --transition-weight, "
                "--decoder-prelude, --score-eos and --no-correct-syllables set the key front; "
                "pass --keys"
            )
        return None
    if key_warm_up and (transition_weight is not None or decoder_prelude or score_eos):
        raise typer.BadParameter(
            "--transition-weight, --decoder-prelude and --score-eos configure the joint stage's "
            "transition; the warm-up (--key-warm-up) trains no transition"
        )
    if not key_warm_up and (distill_weight is not None or frame_weight is not None):
        raise typer.BadParameter(
            "--distill-weight and --frame-weight weigh the warm-up's terms; pass --key-warm-up, "
            "or leave them out of the joint stage"
        )
    from mlime.train.keys import KeyFrontConfig

    default = KeyFrontConfig()
    return KeyFrontConfig(
        layers=default.layers if layers is None else layers,
        distill_weight=default.distill_weight if distill_weight is None else distill_weight,
        frame_weight=default.frame_weight if frame_weight is None else frame_weight,
        transition_weight=default.transition_weight
        if transition_weight is None
        else transition_weight,
        correct_syllables=correct_syllables,
        decoder_prelude=decoder_prelude,
        score_eos=score_eos,
    )


def check_units(unit_initials: float, unit_lexicon: object | None) -> None:
    """Refuse ``--unit-initials`` and ``--unit-lexicon`` unless they come together."""
    if unit_initials > 0.0 and unit_lexicon is None:
        raise typer.BadParameter("--unit-initials types the lexicon's units; pass --unit-lexicon")
    if unit_initials == 0.0 and unit_lexicon is not None:
        raise typer.BadParameter(
            "--unit-lexicon is read only by --unit-initials; pass a probability above 0"
        )


def fill_tower_settings(tower: bool, cross_attention: bool) -> FillTowerTraining | None:
    """What of the fill path S1 trains, from ``--train-fill-tower`` and its knob; None is none."""
    if not tower:
        if cross_attention:
            raise typer.BadParameter(
                "--train-cross-attention trains the fill tower's context blocks; pass "
                "--train-fill-tower"
            )
        return None
    from mlime.train.keys import FillTowerTraining

    return FillTowerTraining(cross_attention=cross_attention)


def route_a_slices(
    data_dir: Path, train_shard: list[str], held_out_shard: list[str], max_held_out: int = 4096
) -> Slices:
    """Which shards are trained on and which are withheld, named or derived."""
    from mlime.train.run import Slices

    if train_shard:
        return Slices(
            train=tuple(train_shard),
            held_out=tuple(held_out_shard or ()),
            max_held_out_examples=max_held_out,
        )
    return Slices.all_but(DataLayout(data_dir).samples, held_out_shard or (), max_held_out)


@train_app.command("route-a")
def train_route_a(
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    out: Path = typer.Option(Path("runs/route-a"), help="Where checkpoints and metrics go"),
    char_table: Path = CHAR_TABLE,
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    max_steps: int = typer.Option(1000, help="Optimiser steps to run"),
    token_budget: int = TOKEN_BUDGET,
    base_lr: float = typer.Option(3e-5, help="Learning rate for the pretrained weights"),
    new_lr: float = typer.Option(1e-4, help="Learning rate for the tables route A adds"),
    seed: int = SEED,
    fp16: bool = typer.Option(True, help="Train in fp16 with loss scaling"),
    checkpoint_every: int = typer.Option(500, help="Steps between checkpoints"),
    keep_checkpoints: int = typer.Option(2, help="Numbered checkpoints to keep on disk"),
    wall_budget_seconds: float = typer.Option(
        None,
        help="Pause and checkpoint after this many seconds, for a session that gets killed",
    ),
    resume: Path = typer.Option(
        None,
        help="Continue the run that wrote this checkpoint; every other option must match it",
    ),
    max_held_out: int = typer.Option(4096, help="Held-out examples to score"),
    verbose: bool = VERBOSE,
) -> None:
    """Train route A on the given shards and score the held-out ones, context on and off."""
    configure(verbose)
    from mlime.train.loop import TrainingConfig
    from mlime.train.run import describe_device, route_a

    typer.echo(f"device: {describe_device()}")
    result = route_a(
        route_a_paths(data_dir, labels, char_table, out),
        route_a_slices(data_dir, train_shard, held_out_shard, max_held_out),
        TrainingConfig(
            max_steps=max_steps,
            base_lr=base_lr,
            new_lr=new_lr,
            token_budget=token_budget,
            seed=seed,
            fp16=fp16,
            checkpoint_every=checkpoint_every,
            keep_checkpoints=keep_checkpoints,
            wall_budget_seconds=wall_budget_seconds,
        ),
        resume=resume,
    )
    typer.echo(f"loss {result.first_loss:.4f} -> {result.last_loss:.4f} over {result.steps} steps")
    if not result.finished:
        typer.echo(
            f"paused at step {result.step} of {max_steps}; the next kernel continues it with "
            f"--resume {out / 'checkpoint-paused.pt'}"
        )
        return
    with_context, without_context = result.scored
    typer.echo(
        f"held-out character accuracy: context on {with_context.rate:.4f}, "
        f"off {without_context.rate:.4f} "
        f"({with_context.scored} characters)"
    )


@train_app.command("e2e")
def train_e2e(
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    out: Path = typer.Option(Path("runs/e2e"), help="Where checkpoints and metrics go"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    init_encoder: Path = typer.Option(
        None,
        help="A route A checkpoint (model weights and its route_a record); a new run starts here",
    ),
    init_decoder: Path = typer.Option(
        None, help="The transformer reader's char-lm checkpoint; a new run starts here"
    ),
    aux_weight: float = typer.Option(
        0.3, help="Weight of the encoder head's loss inside the total"
    ),
    init_e2e: Path = typer.Option(
        None,
        help="A finished e2e checkpoint; a new run starts from its weights, "
        "with a fresh optimiser and schedule",
    ),
    ranking: bool = RANKING,
    segmenter: Path = SEGMENTER,
    rank_segmentations: int = RANK_SEGMENTATIONS,
    rank_beam: int = RANK_BEAM,
    rank_negatives: int = RANK_NEGATIVES,
    rank_weight: float = RANK_WEIGHT,
    whole_alphabet: bool = typer.Option(
        False,
        "--whole-alphabet/--candidates-only",
        help="Normalise the decoder's per-position loss over every emittable character "
        "rather than the position's candidates",
    ),
    search_graphs: int | None = typer.Option(
        None,
        "--search-graphs",
        help="Replay the ranking loss's beam search from captured CUDA graphs, at most this "
        "many alive at once (each holds about 100 MB of driver memory on an A100, #304)",
    ),
    typos: bool = typer.Option(
        False,
        "--typos/--no-typos",
        help="Corrupt the typed keystrokes with the shared noise model, per its authored rate",
    ),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: Path | None = UNIT_LEXICON,
    context_tower: str | None = CONTEXT_TOWER,
    context_revision: str | None = CONTEXT_REVISION,
    context_lora_rank: int = CONTEXT_LORA_RANK,
    context_lora_alpha: float = CONTEXT_LORA_ALPHA,
    context_layers: int | None = CONTEXT_LAYERS,
    context_warm_up: bool = CONTEXT_WARM_UP,
    tower_graphs: bool = typer.Option(
        False,
        "--tower-graphs/--no-tower-graphs",
        help="Replay a frozen Qwen context tower's forward from captured CUDA graphs",
    ),
    keys: bool = KEYS,
    key_front_layers: int | None = KEY_FRONT_LAYERS,
    distill_weight: float | None = DISTILL_WEIGHT,
    frame_weight: float | None = FRAME_WEIGHT,
    transition_weight: float | None = TRANSITION_WEIGHT,
    correct_syllables: bool = CORRECT_SYLLABLES,
    decoder_prelude: bool = DECODER_PRELUDE,
    score_eos: bool = SCORE_EOS,
    key_warm_up: bool = KEY_WARM_UP,
    train_fill_tower: bool = TRAIN_FILL_TOWER,
    train_cross_attention: bool = TRAIN_CROSS_ATTENTION,
    key_ranking: bool = KEY_RANKING,
    key_rank_beam: int | None = KEY_RANK_BEAM,
    key_rank_negatives: int | None = KEY_RANK_NEGATIVES,
    key_rank_other_lengths: int | None = KEY_RANK_OTHER_LENGTHS,
    key_rank_weight: float | None = KEY_RANK_WEIGHT,
    key_rank_beta: float | None = KEY_RANK_BETA,
    key_rank_gamma: float | None = KEY_RANK_GAMMA,
    key_rank_objective: str | None = KEY_RANK_OBJECTIVE,
    key_rank_teacher_weight: float | None = KEY_RANK_TEACHER_WEIGHT,
    key_rank_teacher_scale: float | None = KEY_RANK_TEACHER_SCALE,
    key_rank_teacher: Path | None = typer.Option(
        None,
        "--key-rank-teacher",
        help="The character LM checkpoint (charlm.pt) that scores the ranking list; "
        "required with a positive --key-rank-teacher-weight, refused without (S5, #298)",
    ),
    max_steps: int = typer.Option(1000, help="Optimiser steps to run"),
    token_budget: int = TOKEN_BUDGET,
    base_lr: float = typer.Option(3e-5, help="Learning rate for the pretrained weights"),
    new_lr: float = typer.Option(1e-4, help="Learning rate for the tables e2e adds"),
    seed: int = SEED,
    fp16: bool = typer.Option(True, help="Train in fp16 with loss scaling"),
    checkpoint_every: int = typer.Option(500, help="Steps between checkpoints"),
    keep_checkpoints: int = typer.Option(2, help="Numbered checkpoints to keep on disk"),
    wall_budget_seconds: float = typer.Option(
        None,
        help="Pause and checkpoint after this many seconds, for a session that gets killed",
    ),
    segment_steps: int = typer.Option(
        None,
        "--segment-steps",
        help="Pause and checkpoint after this many steps of the segment; --max-steps is unchanged",
    ),
    resume: Path = typer.Option(
        None,
        help="Continue the run that wrote this checkpoint; every other option must match it",
    ),
    max_held_out: int = typer.Option(4096, help="Held-out examples to score"),
    activation_checkpointing: bool = typer.Option(
        False,
        "--activation-checkpointing",
        help="Recompute encoder layers in backward; slower, much smaller footprint",
    ),
    accumulate: int = typer.Option(1, "--accumulate", help="Micro-batches per optimiser step"),
    prefetch: bool = typer.Option(
        False,
        "--prefetch/--no-prefetch",
        help="Collate each lane's next batches in a producer process while the step runs",
    ),
    profile_steps: int = typer.Option(
        0,
        "--profile-steps",
        help="Steps after warm-up to time per phase; written to stdout and metrics",
    ),
    profile_start: int = typer.Option(
        0,
        "--profile-start",
        help="The run's step the profiled window opens at, at the earliest (after warm-up)",
    ),
    trace_steps: int = typer.Option(
        0,
        "--trace-steps",
        help="Of the profiled steps, how many to record as a Chrome trace per rank in --out",
    ),
    compile: bool = typer.Option(
        False,
        "--compile/--no-compile",
        help="torch.compile the towers and the decoder stack (dynamic shapes)",
    ),
    compile_mode: str = typer.Option(
        "default",
        "--compile-mode",
        help="torch.compile mode; try max-autotune-no-cudagraphs if default underfeeds the card",
    ),
    agree_every: int = typer.Option(
        64, "--agree-every", help="Steps between the ranks' wall-budget verdicts"
    ),
    virtual_ranks: int = typer.Option(
        1,
        "--virtual-ranks",
        help="Ranks this process runs as, when the run's world outnumbers its devices",
    ),
    checkpoint_minutes: float = typer.Option(
        None,
        "--checkpoint-minutes",
        help="Also write the paused trio atomically every this many minutes",
    ),
    run_config: Path = typer.Option(
        None,
        "--run-config",
        help="The run's own config file, copied verbatim into each interval trio",
    ),
    log_every: int = typer.Option(10, "--log-every", help="Steps between metric records"),
    verbose: bool = VERBOSE,
) -> None:
    """Train the end-to-end model: route A's encoder, the reader's decoder."""
    configure(verbose)
    import os

    import torch

    from mlime.train.e2e import e2e
    from mlime.train.loop import TrainingConfig
    from mlime.train.run import describe_device
    from mlime.train.samples import Augmentation

    ranking_config = ranking_settings(
        ranking, rank_segmentations, rank_beam, rank_negatives, rank_weight
    )
    check_units(unit_initials, unit_lexicon)
    typer.echo(f"device: {describe_device()}")
    try:
        result = e2e(
            route_a_paths(data_dir, labels, char_table, out, unit_lexicon),
            route_a_slices(data_dir, train_shard, held_out_shard, max_held_out),
            TrainingConfig(
                max_steps=max_steps,
                base_lr=base_lr,
                new_lr=new_lr,
                token_budget=token_budget,
                seed=seed,
                fp16=fp16,
                checkpoint_every=checkpoint_every,
                keep_checkpoints=keep_checkpoints,
                wall_budget_seconds=wall_budget_seconds,
                segment_steps=segment_steps,
                accumulate=accumulate,
                prefetch=prefetch,
                profile_steps=profile_steps,
                profile_start=profile_start,
                trace_steps=trace_steps,
                compile=compile,
                compile_mode=compile_mode,
                agree_every=agree_every,
                virtual_ranks=virtual_ranks,
                checkpoint_minutes=checkpoint_minutes,
                log_every=log_every,
            ),
            init_encoder=init_encoder,
            init_decoder=init_decoder,
            aux_weight=aux_weight,
            augmentation=Augmentation(typos=typos, unit_initials=unit_initials),
            resume=resume,
            activation_checkpointing=activation_checkpointing,
            run_config=run_config,
            init_e2e=init_e2e,
            ranking=ranking_config,
            segmenter=segmenter,
            whole_alphabet=whole_alphabet,
            search_graphs=search_graphs,
            context=context_settings(
                context_tower,
                context_revision,
                context_lora_rank,
                context_lora_alpha,
                context_layers,
            ),
            context_warm_up=context_warm_up,
            tower_graphs=tower_graphs,
            keys=key_settings(
                keys,
                key_front_layers,
                distill_weight,
                frame_weight,
                transition_weight,
                correct_syllables,
                key_warm_up,
                decoder_prelude,
                score_eos,
            ),
            key_warm_up=key_warm_up,
            train_fill_tower=fill_tower_settings(train_fill_tower, train_cross_attention),
            key_ranking=key_ranking_settings(
                key_ranking,
                keys,
                key_warm_up,
                key_rank_beam,
                key_rank_negatives,
                key_rank_other_lengths,
                key_rank_weight,
                key_rank_beta,
                key_rank_gamma,
                key_rank_objective,
                key_rank_teacher_weight,
                key_rank_teacher_scale,
            ),
            key_teacher=key_rank_teacher,
            emittable=emittable,
        )
    except torch.cuda.OutOfMemoryError as error:
        # The peak is recorded even at the crash, and the cache freed before
        # the process exits so a shared card is clean.
        torch.cuda.empty_cache()
        typer.echo(f"out of memory: {error}")
        raise typer.Exit(3) from error
    finally:
        if torch.cuda.is_available():
            typer.echo(
                json.dumps(
                    {
                        "event": "peak-memory",
                        "rank": int(os.environ.get("RANK", "0")),
                        "bytes": torch.cuda.max_memory_allocated(),
                    }
                )
            )
    typer.echo(f"loss {result.first_loss:.4f} -> {result.last_loss:.4f} over {result.steps} steps")
    if not result.finished:
        typer.echo(
            f"paused at step {result.step} of {max_steps}; the next kernel continues it with "
            f"--resume {out / 'checkpoint-paused.pt'}"
        )
        return
    with_context, without_context = result.scored
    typer.echo(
        f"held-out character accuracy: context on {with_context.rate:.4f}, "
        f"off {without_context.rate:.4f} "
        f"({with_context.scored} characters)"
    )


@train_app.command("measure")
def train_measure(
    run_dir: Path = typer.Argument(..., help="A run directory: its metrics.jsonl"),
    gpu: Path | None = typer.Option(None, "--gpu", help="The kernel's gpu.csv"),
    host: Path | None = typer.Option(None, "--host", help="The kernel's host.jsonl"),
    trace: Path | None = typer.Option(None, "--trace", help="A trace-rank<r>.json of the run"),
    from_step: int = typer.Option(
        0, "--from-step", help="Start the span here at the earliest, past costs the records miss"
    ),
) -> None:
    """The run's steady state: its rate, its GPUs and its host over the same steps."""
    from mlime.train.measure import measure

    typer.echo(json.dumps(measure(run_dir, gpu, host, trace, from_step), indent=2))


@train_app.command("count-batches")
def train_count_batches(
    out: Path = typer.Option(..., "--out", help="Where the JSON census goes"),
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    token_budget: int = TOKEN_BUDGET,
    seed: int = SEED,
    base_model: str = typer.Option("hfl/chinese-macbert-base", help="The base checkpoint"),
    world_size: int = typer.Option(1, help="Ranks the run will be sharded across"),
    epochs: int = typer.Option(1, help="Epochs to count"),
    accumulate: int = typer.Option(
        1, "--accumulate", help="Micro-batches per optimiser step the run will use"
    ),
    reuse_census: Path | None = typer.Option(
        None,
        "--reuse-census",
        help="A stored batch-counts.json to use when every configuration field "
        "and the shard list equal this run's; refused with the differing "
        "fields logged otherwise",
    ),
    ranking: bool = RANKING,
    segmenter: Path = SEGMENTER,
    rank_segmentations: int = RANK_SEGMENTATIONS,
    rank_beam: int = RANK_BEAM,
    rank_negatives: int = RANK_NEGATIVES,
    rank_weight: float = RANK_WEIGHT,
    typos: bool = typer.Option(
        False,
        "--typos/--no-typos",
        help="Count the run that corrupts its keystrokes with the shared noise model",
    ),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: Path | None = UNIT_LEXICON,
    keys: bool = KEYS,
    correct_syllables: bool = CORRECT_SYLLABLES,
    key_ranking: bool = KEY_RANKING,
    key_rank_beam: int | None = KEY_RANK_BEAM,
    key_rank_negatives: int | None = KEY_RANK_NEGATIVES,
    key_rank_other_lengths: int | None = KEY_RANK_OTHER_LENGTHS,
    key_rank_weight: float | None = KEY_RANK_WEIGHT,
    key_rank_beta: float | None = KEY_RANK_BETA,
    key_rank_gamma: float | None = KEY_RANK_GAMMA,
    key_rank_objective: str | None = KEY_RANK_OBJECTIVE,
    key_rank_teacher_weight: float | None = KEY_RANK_TEACHER_WEIGHT,
    key_rank_teacher_scale: float | None = KEY_RANK_TEACHER_SCALE,
    workers: int | None = typer.Option(
        None,
        "--workers",
        help="Processes that build the examples; every core this process may use "
        "when omitted. The census does not depend on it",
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Count the steps *epochs* of the training shards come to, for --max-steps.

    The cosine schedule ends exactly at ``--max-steps``, so the number has to be
    the one the loop will actually reach. This replays the loop's own grouping
    over the same shards at the same epochs and counts the batches; it builds no
    model and collates nothing. A ranking run weighs each example by every
    row it costs, so its count reads the segmenter the run will read. A
    typo run's corruption decides which examples survive, and a key-level
    run's legality and key widths do, so both are counted as they train.
    """
    configure(verbose)
    from mlime.train.count import count_batches
    from mlime.train.run import Vocabularies
    from mlime.train.samples import Augmentation

    if workers is None:
        workers = os.cpu_count()
        if workers is None:
            raise typer.BadParameter("the cores are not countable here; pass --workers")
    check_units(unit_initials, unit_lexicon)
    paths = route_a_paths(data_dir, labels, char_table, out.parent, unit_lexicon)
    # The batches are packed by characters, so the context tower's tokenizer
    # does not enter the count: the base model's own stands for every tower.
    census = count_batches(
        Vocabularies.load(paths.char_table, base_model, None, emittable=emittable),
        paths,
        route_a_slices(data_dir, train_shard, held_out_shard),
        token_budget=token_budget,
        seed=seed,
        world_size=world_size,
        epochs=epochs,
        accumulate=accumulate,
        reuse_census=reuse_census,
        ranking=ranking_settings(
            ranking, rank_segmentations, rank_beam, rank_negatives, rank_weight
        ),
        segmenter=segmenter,
        workers=workers,
        augmentation=Augmentation(typos=typos, unit_initials=unit_initials),
        # The count reads only the sampling fields, which no stage's weights touch.
        keys=key_settings(keys, None, None, None, None, correct_syllables, key_warm_up=False),
        key_ranking=key_ranking_settings(
            key_ranking,
            keys,
            False,
            key_rank_beam,
            key_rank_negatives,
            key_rank_other_lengths,
            key_rank_weight,
            key_rank_beta,
            key_rank_gamma,
            key_rank_objective,
            key_rank_teacher_weight,
            key_rank_teacher_scale,
        ),
    )
    census.write(out)
    typer.echo(
        f"{census.steps_for_epochs} steps for {epochs} epoch(s) over "
        f"{len(census.shards)} shards on {world_size} rank(s); "
        f"per rank {[rank.total for rank in census.ranks]}"
    )


@train_app.command("enrich")
def train_enrich(
    out: Path = typer.Option(..., help="The directory to create: samples/, labels/, census.json"),
    unit_lexicon: Path = typer.Option(
        ..., "--unit-lexicon", help="The knowledge lexicon whose idiom and internet entries lift"
    ),
    emittable: Path = typer.Option(
        ...,
        help="The emittable set the run trains over; units holding another character are blocked",
    ),
    data_dir: Path = DATA_DIR,
    labels: list[Path] = typer.Option(
        None,
        "--labels",
        help="A directory of label shards, whose sharding need not follow the samples'; "
        "repeatable. Defaults to <data-dir>/labels",
    ),
    floor: int = typer.Option(20, help="Occurrences every present unit is lifted to"),
    max_repeats: int = typer.Option(8, help="Most copies of one sentence"),
    rows_per_shard: int = typer.Option(100_000, help="Rows per output shard"),
    workers: int | None = typer.Option(
        None,
        "--workers",
        help="Processes that scan the shards; every core this process may use when omitted. "
        "The output does not depend on it",
    ),
    extra: list[Path] = typer.Option(
        None,
        "--extra",
        help="A sample shard of sentences judged elsewhere, passed through; repeatable",
    ),
    extra_labels: Path | None = typer.Option(
        None, "--extra-labels", help="Label shards of the same names as the --extra shards"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Write the enrichment shards: rare units lifted to a floor, and extra shards passed through.

    Each idiom and internet entry of the lexicon that is not blocked and occurs
    fewer than --floor times in the trainable sentences of the corpus has its
    own sentences repeated, at most --max-repeats times each, as separate rows
    whose labels are copied from the originals. The census beside them records
    what was lifted and what stays under the floor.
    """
    configure(verbose)
    from mlime.train.enrich import enrich
    from mlime.train.lexicon import read_emittable
    from mlime.train.units import UnitMatcher

    census = enrich(
        DataLayout(data_dir).samples,
        labels or [data_dir / "labels"],
        UnitMatcher.load(unit_lexicon),
        frozenset(read_emittable(emittable)),
        out,
        floor=floor,
        max_repeats=max_repeats,
        rows_per_shard=rows_per_shard,
        workers=workers,
        extras=extra or (),
        extra_labels=extra_labels,
    )
    typer.echo(json.dumps(census, ensure_ascii=False, indent=2))


@train_app.command("emittable")
def train_emittable(
    out: Path = typer.Option(..., help="Where the one-character-per-line set goes"),
    char_table: Path = typer.Option(None, help="ime-pinyin's char_pinyin.tsv"),
    base_model: str = typer.Option("hfl/chinese-macbert-base", help="The base checkpoint"),
    data_dir: Path | None = typer.Option(
        None,
        "--data-dir",
        help="Sample corpus root to widen the emittable set from (#214); omitted writes the "
        "base tokenizer intersection only",
    ),
    min_count: int = typer.Option(
        10,
        "--min-count",
        help="Minimum corpus occurrences in --data-dir to include a lexicon character outside "
        "the base tokenizer (#214)",
    ),
    train_shard: list[str] = TRAIN_SHARD,
    verbose: bool = VERBOSE,
) -> None:
    """Write the characters a model over *base_model* can emit (optionally widened, #214)."""
    configure(verbose)
    from mlime.data.corpus import default_char_table
    from mlime.train.lexicon import build_widened_emittable, write_emittable
    from mlime.train.run import build_lexicon_for, load_tokenizer, vocabulary_of
    from mlime.train.spans import SpanVocab

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    tokenizer = load_tokenizer(base_model)
    widened = (
        build_widened_emittable(
            DataLayout(data_dir).samples,
            table,
            vocabulary_of(tokenizer),
            min_count=min_count,
            shards=train_shard or None,
        )
        if data_dir is not None
        else None
    )
    lexicon = build_lexicon_for(table, tokenizer, SpanVocab.load(), emittable=widened)
    written = write_emittable(out, lexicon)
    typer.echo(f"{written} emittable characters")


@train_app.command("emit")
def train_emit(
    checkpoint: Path = typer.Option(..., help="A checkpoint written by `train route-a`"),
    lattice: Path = typer.Option(..., help="A lattice written by `ime-cli emit-lattice`"),
    out: Path = typer.Option(..., help="Where the JSON Lines scores go"),
    char_table: Path = typer.Option(None, help="ime-pinyin's char_pinyin.tsv"),
    context: bool = typer.Option(True, help="Let the model read each record's context"),
    token_budget: int = typer.Option(
        8192, help="Padded positions per forward, both towers together"
    ),
    records_per_chunk: int = typer.Option(256, help="Records held in memory before writing"),
    verbose: bool = VERBOSE,
) -> None:
    """Score a decoder's lattice with a trained route A model."""
    configure(verbose)
    from mlime.data.corpus import default_char_table
    from mlime.train.emit import emit
    from mlime.train.run import build_lexicon_for, load_tokenizer
    from mlime.train.spans import SpanVocab

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    spans = SpanVocab.load()
    tokenizer = load_tokenizer(_base_model(checkpoint))
    written = emit(
        checkpoint=checkpoint,
        lattice=lattice,
        out=out,
        tokenizer=tokenizer,
        lexicon=build_lexicon_for(table, tokenizer, spans),
        spans=spans,
        with_context=context,
        token_budget=token_budget,
        records_per_chunk=records_per_chunk,
    )
    typer.echo(f"scores written to {written}")


def _base_model(checkpoint: Path) -> str:
    """The base checkpoint a trained model was built on, read out of its own file."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return str(state["route_a"]["base_model"])


def _requested(source: list[str] | None) -> tuple[str, ...]:
    """Validate the requested source names, defaulting to every source."""
    from mlime.data.corpus import SOURCES

    if not source:
        return tuple(SOURCES)
    unknown = set(source) - set(SOURCES)
    if unknown:
        raise typer.BadParameter(f"unknown source(s) {sorted(unknown)}; have {sorted(SOURCES)}")
    return tuple(source)


@train_app.command("char-lm")
def train_char_lm(
    data_dir: Path = DATA_DIR,
    out: Path = typer.Option(Path("runs/char-lm"), help="Where checkpoints and metrics go"),
    char_table: Path = CHAR_TABLE,
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    max_held_out: int = typer.Option(4096, help="Held-out rows scored per evaluation"),
    max_steps: int = typer.Option(1000, help="Optimiser steps to run"),
    max_tokens: int = typer.Option(16384, help="Padded positions per step"),
    lr: float = typer.Option(1e-3, help="Peak learning rate"),
    arch: str = typer.Option("lstm", help="lstm or transformer"),
    embedding: int = typer.Option(384, help="Embedding width"),
    hidden: int = typer.Option(1024, help="LSTM width, or the transformer's model width"),
    layers: int = typer.Option(2, help="LSTM or transformer layers"),
    heads: int = typer.Option(8, help="Attention heads (transformer)"),
    feedforward: int = typer.Option(2048, help="Feed-forward width (transformer)"),
    max_positions: int = typer.Option(512, help="Longest sequence, prelude included"),
    resume: Path = typer.Option(None, help="Checkpoint of this run's previous session"),
    seed: int = SEED,
    fp16: bool = typer.Option(True, help="Train in fp16 with loss scaling"),
    checkpoint_every: int = typer.Option(2000, help="Steps between checkpoints"),
    wall_budget_seconds: float = typer.Option(
        None, help="Stop and write the final checkpoint after this many seconds"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Train the character language model the decoder's transition runs on."""
    configure(verbose)
    from typing import cast

    from mlime.data.corpus import default_char_table
    from mlime.train.charlm import CharLmConfig, CharLmTraining, train
    from mlime.train.charlm_model import Arch
    from mlime.train.loop import Distributed

    table = char_table or default_char_table()
    if table is None:
        raise FileNotFoundError("no character table found upwards; pass --char-table")
    if arch not in ("lstm", "transformer"):
        raise ValueError(f"--arch is lstm or transformer, not {arch!r}")
    final = train(
        DataLayout(data_dir).samples,
        route_a_slices(data_dir, train_shard, held_out_shard, max_held_out),
        table,
        out,
        CharLmConfig(
            arch=cast(Arch, arch),
            embedding=embedding,
            hidden=hidden,
            layers=layers,
            heads=heads,
            feedforward=feedforward,
            max_positions=max_positions,
        ),
        CharLmTraining(
            max_steps=max_steps,
            lr=lr,
            max_tokens=max_tokens,
            seed=seed,
            checkpoint_every=checkpoint_every,
            held_out_every=checkpoint_every,
            fp16=fp16,
            wall_budget_seconds=wall_budget_seconds,
        ),
        Distributed.from_environment(),
        resume=resume,
    )
    typer.echo(str(final))


@export_app.command("char-lm")
def export_char_lm(
    checkpoint: Path = typer.Argument(..., help="A char-lm checkpoint (charlm-final.pt)"),
    out: Path = typer.Option(
        Path("data/char-lm"), help="Where charlm.onnx, prefill.onnx and charlm.json go"
    ),
    restrict: Path = typer.Option(
        None, help="Normalise over these characters (one per line, e.g. emittable.txt) plus <eos>"
    ),
    quantize: Literal["int8", "fp16"] | None = typer.Option(
        None,
        help="Quantize: 'int8' weight-only int8 (batch-independent), 'fp16' halved",
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Export the step graph and manifest the Rust decoder loads."""
    configure(verbose)
    from mlime.train.charlm import export_onnx

    graph, manifest = export_onnx(checkpoint, out, restrict, quantize)
    typer.echo(f"{graph}\n{manifest}")


@export_app.command("route-a")
def export_route_a(
    checkpoint: Path = typer.Argument(..., help="A route A checkpoint (checkpoint-final.pt)"),
    out: Path = typer.Option(
        Path("data/route-a"), help="Where context.onnx, fill.onnx and route-a.json go"
    ),
    char_table: Path = typer.Option(None, help="ime-pinyin's char_pinyin.tsv"),
    quantize: Literal["int8"] | None = typer.Option(
        None, help="Quantize the MatMul weights to int8 (dynamic, per channel)"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Export the context and fill towers as the ONNX graphs `ime-neural` loads."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.train.emit import load_model
    from mlime.train.routea import export_onnx
    from mlime.train.run import build_lexicon_for, load_tokenizer
    from mlime.train.spans import SpanVocab

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    spans = SpanVocab.load()
    tokenizer = load_tokenizer(_base_model(checkpoint))
    lexicon = build_lexicon_for(table, tokenizer, spans)
    model, _, step = load_model(checkpoint, lexicon, torch.device("cpu"))
    graph, manifest = export_onnx(model, step, lexicon, spans, tokenizer, out, quantize)
    typer.echo(f"{graph}\n{manifest}")


@export_app.command("keys")
def export_keys(
    checkpoint: Path = typer.Argument(..., help="A joint-stage key-level checkpoint (S2, #257)"),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Where weights.safetensors, key-model.json, tokenizer.json and reference.npz go",
    ),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    verbose: bool = VERBOSE,
) -> None:
    """Write the key-level model's bundle for the Core ML conversion to read."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.train.e2e import load_key_model, recorded_characters, recorded_config
    from mlime.train.key_bundle import write_key_bundle
    from mlime.train.run import Vocabularies

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    recorded = recorded_config(checkpoint)
    if recorded.context is not None:
        raise typer.BadParameter(
            f"{checkpoint} reads context through a Qwen tower; the key bundle is MacBERT's "
            "context tower only"
        )
    effective_emittable = emittable if emittable is not None else recorded_characters(checkpoint)
    vocabularies = Vocabularies.load(
        table, recorded.base_model, None, emittable=effective_emittable
    )
    model, step = load_key_model(checkpoint, vocabularies.lexicon, torch.device("cpu"))
    manifest = write_key_bundle(
        model,
        step,
        vocabularies.lexicon,
        vocabularies.legality(),
        vocabularies.tokenizer,
        out,
    )
    typer.echo(str(manifest))


@e2e_app.command("stamp")
def e2e_stamp(
    run: str = typer.Argument(..., help="The run's name, such as mlime-e2e-v2-a100"),
    out: Path = typer.Option(..., "--out", help="The kernel directory to write"),
    profile_steps: int = typer.Option(
        30, help="Steps after the warm-up the loop times (PROFILE_STEPS)"
    ),
    profile_start: int = typer.Option(
        0,
        help="The run's step the timed window opens at, at the earliest (PROFILE_START)",
    ),
    trace_steps: int = typer.Option(
        3, help="Of those, how many it records as a torch.profiler trace (TRACE_STEPS)"
    ),
    train_shard: list[str] = typer.Option(
        None,
        "--train-shard",
        help="Train on this shard only; repeatable. Omitted, every shard but the held-out",
    ),
    template: Path | None = typer.Option(
        None, help="The e2e kernel directory to stamp from; kaggle/e2e by default"
    ),
    init_from: str | None = typer.Option(
        None,
        help="Make the run a stage of this finished v2 run, such as mlime-e2e-v2-g4 (INIT_FROM)",
    ),
    ranking: bool = RANKING,
    rank_segmentations: int = RANK_SEGMENTATIONS,
    rank_beam: int = RANK_BEAM,
    rank_negatives: int = RANK_NEGATIVES,
    rank_weight: float = RANK_WEIGHT,
    base_lr: float | None = typer.Option(
        None, help="A stage's rate for the pretrained weights; with --new-lr (LEARNING_RATES)"
    ),
    new_lr: float | None = typer.Option(
        None, help="A stage's rate for the weights e2e adds; with --base-lr (LEARNING_RATES)"
    ),
    token_budget: int | None = typer.Option(
        None, help="A stage's padded positions per micro-batch per rank; v1's by default"
    ),
    accumulate: int | None = typer.Option(
        None, help="A stage's micro-batches per optimiser step; v1's by default"
    ),
    search_graphs: int | None = typer.Option(
        None,
        "--search-graphs",
        help="Replay a ranking stage's search from captured CUDA graphs, at most this many "
        "alive at once (SEARCH_GRAPHS)",
    ),
    context_tower: str | None = CONTEXT_TOWER,
    context_revision: str | None = CONTEXT_REVISION,
    context_lora_rank: int = CONTEXT_LORA_RANK,
    context_lora_alpha: float = CONTEXT_LORA_ALPHA,
    context_layers: int | None = CONTEXT_LAYERS,
    context_warm_up: bool = CONTEXT_WARM_UP,
    tower_graphs: bool = typer.Option(
        False,
        "--tower-graphs/--no-tower-graphs",
        help="Replay a frozen Qwen context tower from captured CUDA graphs (TOWER_GRAPHS)",
    ),
    keys: bool = KEYS,
    key_front_layers: int | None = KEY_FRONT_LAYERS,
    distill_weight: float | None = DISTILL_WEIGHT,
    frame_weight: float | None = FRAME_WEIGHT,
    transition_weight: float | None = TRANSITION_WEIGHT,
    correct_syllables: bool = CORRECT_SYLLABLES,
    decoder_prelude: bool = DECODER_PRELUDE,
    score_eos: bool = SCORE_EOS,
    key_warm_up: bool = KEY_WARM_UP,
    train_fill_tower: bool = TRAIN_FILL_TOWER,
    train_cross_attention: bool = TRAIN_CROSS_ATTENTION,
    key_ranking: bool = KEY_RANKING,
    key_rank_beam: int | None = KEY_RANK_BEAM,
    key_rank_negatives: int | None = KEY_RANK_NEGATIVES,
    key_rank_other_lengths: int | None = KEY_RANK_OTHER_LENGTHS,
    key_rank_weight: float | None = KEY_RANK_WEIGHT,
    key_rank_beta: float | None = KEY_RANK_BETA,
    key_rank_gamma: float | None = KEY_RANK_GAMMA,
    key_rank_objective: str | None = KEY_RANK_OBJECTIVE,
    key_rank_teacher_weight: float | None = KEY_RANK_TEACHER_WEIGHT,
    key_rank_teacher_scale: float | None = KEY_RANK_TEACHER_SCALE,
    typos: bool = typer.Option(
        False,
        "--typos/--no-typos",
        help="Corrupt the typed keystrokes with the shared noise model (TYPOS)",
    ),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: str | None = typer.Option(
        None,
        "--unit-lexicon",
        help="The file of the assets mount holding the knowledge lexicon whose idioms and "
        "internet phrases are the units (UNIT_LEXICON); needs --unit-initials",
    ),
    key_arcs: str | None = typer.Option(
        None,
        "--key-arcs",
        help="The file of the assets mount whose entries the key evaluation proposes as word "
        "arcs (KEY_ARCS, #282); needs --keys",
    ),
) -> None:
    """Write a v2 run's kernel directory: v1's recipe, the run's slug, the v2 sources.

    `colab/e2e.sh <out> start` runs it; every leg carries the one slug and the
    stager stamps each leg's segment, commit and session into its copy. With
    `--init-from` the run is a stage of that finished v2 run, and the stage's
    options -- the ranking loss, the learning rates, the token budget and the
    accumulation, the Qwen context tower and its warm-up -- are the only
    fields of v1's recipe it changes; without it they are refused, since a
    plain v2 run is v1's recipe exactly. `--keys` with `--key-warm-up` makes the
    stage S1 of the key-level model (#223), named mlime-e2e-keys-*;
    `--train-fill-tower` trains the fill tower in it, and with
    `--train-cross-attention` its gated context blocks (#241). `--keys`
    without `--key-warm-up`, over a finished S1 run, is the joint stage S2
    (#257), weighed by `--transition-weight`; `--key-ranking` adds the
    sequence-level term over its own constrained search (S4, #278). `--typos` turns the typo
    augmentation on, and `--unit-initials` with `--unit-lexicon` types the
    idioms and internet phrases of a sentence as initials whole, the lexicon
    being a file of the assets mount.
    """
    from dataclasses import asdict

    from mlime.locate import find_upwards
    from mlime.stamp import E2E_V2_SOURCES, E2EV2Run, E2EV2Stage, stamp_e2e_v2

    source = template or find_upwards(Path("kaggle") / "e2e")
    if source is None:
        raise typer.BadParameter("no kaggle/e2e above the working directory; pass --template")
    ranking_config = ranking_settings(
        ranking, rank_segmentations, rank_beam, rank_negatives, rank_weight
    )
    recipe_options = {
        "--ranking": ranking_config,
        "--base-lr": base_lr,
        "--new-lr": new_lr,
        "--token-budget": token_budget,
        "--accumulate": accumulate,
        "--context-tower": context_tower,
        "--context-warm-up": context_warm_up or None,
        "--keys": keys or None,
        "--key-warm-up": key_warm_up or None,
        "--train-fill-tower": train_fill_tower or None,
        "--key-ranking": key_ranking or None,
        "--typos": typos or None,
        "--unit-initials": unit_initials or None,
        "--unit-lexicon": unit_lexicon,
        "--decoder-prelude": decoder_prelude or None,
        "--score-eos": score_eos or None,
    }
    check_units(unit_initials, unit_lexicon)
    if key_arcs is not None and not keys:
        raise typer.BadParameter("--key-arcs is read by the key evaluation; pass --keys")
    tower = context_settings(
        context_tower, context_revision, context_lora_rank, context_lora_alpha, context_layers
    )
    front = key_settings(
        keys,
        key_front_layers,
        distill_weight,
        frame_weight,
        transition_weight,
        correct_syllables,
        key_warm_up,
        decoder_prelude,
        score_eos,
    )
    fill_tower = fill_tower_settings(train_fill_tower, train_cross_attention)
    key_ranking_config = key_ranking_settings(
        key_ranking,
        keys,
        key_warm_up,
        key_rank_beam,
        key_rank_negatives,
        key_rank_other_lengths,
        key_rank_weight,
        key_rank_beta,
        key_rank_gamma,
        key_rank_objective,
        key_rank_teacher_weight,
        key_rank_teacher_scale,
    )
    stage = None
    if init_from is None:
        given = [option for option, value in recipe_options.items() if value is not None]
        if given:
            raise typer.BadParameter(
                f"{', '.join(given)} set a stage's recipe, and a stage starts from a finished "
                "run; pass --init-from"
            )
    else:
        if (base_lr is None) != (new_lr is None):
            raise typer.BadParameter(
                "a stage's learning rates are a pair; pass --base-lr and --new-lr"
            )
        overrides = {
            name: value
            for name, value in (("token_budget", token_budget), ("accumulate", accumulate))
            if value is not None
        }
        stage = E2EV2Stage(
            init_from=init_from,
            ranking=ranking_config,
            learning_rates=None if base_lr is None or new_lr is None else (base_lr, new_lr),
            context_tower=None
            if tower is None
            else {
                "tower": tower.model,
                "revision": tower.revision,
                "lora_rank": context_lora_rank,
                "lora_alpha": context_lora_alpha,
                "layers": context_layers,
            },
            context_warm_up=context_warm_up,
            keys=None
            if front is None
            else {
                "layers": front.layers,
                **(
                    {"distill_weight": front.distill_weight, "frame_weight": front.frame_weight}
                    if key_warm_up
                    else {
                        "transition_weight": front.transition_weight,
                        **({"decoder_prelude": True} if front.decoder_prelude else {}),
                        **({"score_eos": True} if front.score_eos else {}),
                    }
                ),
                "correct_syllables": front.correct_syllables,
            },
            key_warm_up=key_warm_up,
            train_fill_tower=None
            if fill_tower is None
            else {"cross_attention": fill_tower.cross_attention},
            key_ranking=None if key_ranking_config is None else asdict(key_ranking_config),
            typos=typos,
            unit_initials=unit_initials,
            unit_lexicon=unit_lexicon,
            **overrides,
        )
    spec = E2EV2Run(
        run=run,
        profile_steps=profile_steps,
        profile_start=profile_start,
        trace_steps=trace_steps,
        train_shards=tuple(train_shard) if train_shard else None,
        stage=stage,
        search_graphs=search_graphs,
        tower_graphs=tower_graphs,
        key_arcs=key_arcs,
    )
    recipe = stamp_e2e_v2(source, out, spec)
    typer.echo(f"{out}: {spec.slug}, stamped from {source}")
    if stage is None:
        typer.echo("v1's recipe, as the template commits it:")
    else:
        typer.echo(f"a stage of {stage.init_from}; v1's recipe with its fields over it:")
    for name, value in recipe.items():
        typer.echo(f"  {name} = {value!r}")
    typer.echo("this run's fields:")
    for name, value in spec.fields().items():
        typer.echo(f"  {name} = {value!r}")
    typer.echo("sources: " + ", ".join(E2E_V2_SOURCES))


@eval_app.command("rescore")
def eval_rescore(
    dump: Path = typer.Option(..., help="fused-eval --dump file of the slice to rerank"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    picks: Path = typer.Option(..., help="JSONL of answers so far; appended to, and resumed from"),
    concurrency: int = typer.Option(8, help="Requests in flight at once"),
    effort: str = typer.Option("high", help="Reasoning effort; Chinese needs high"),
    out: Path = typer.Option(None, help="Where to write the report, with every pick, as JSON"),
    verbose: bool = VERBOSE,
) -> None:
    """Rerank the beam's hypotheses with the MLIME_LLM_* endpoint and report the slice."""
    configure(verbose)
    from typing import cast

    from openai.types.shared import ReasoningEffort

    from mlime.endpoint import UnfinishedError
    from mlime.rescore import rescore

    try:
        report = rescore(dump, eval_set, picks, concurrency, cast(ReasoningEffort, effort))
    except UnfinishedError as error:
        # No summary for a slice with unanswered records: it would count
        # the endpoint's failures as the model's wrong answers.
        typer.echo(f"unfinished: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(report.render())
    if out is not None:
        out.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")


@eval_app.command("generate")
def eval_generate(
    dump: Path = typer.Option(..., help="fused-eval --dump file of the slice to generate for"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    answers: Path = typer.Option(..., help="JSONL of sentences so far; appended to, resumed from"),
    concurrency: int = typer.Option(8, help="Requests in flight at once"),
    effort: str = typer.Option("high", help="Reasoning effort; Chinese needs high"),
    with_hypotheses: bool = typer.Option(
        False, "--with-hypotheses", help="Show the beam's hypotheses in the prompt as hints"
    ),
    out: Path = typer.Option(None, help="Where to write the report, with every sentence, as JSON"),
    verbose: bool = VERBOSE,
) -> None:
    """Write each record's sentence with the MLIME_LLM_* endpoint and report the slice."""
    configure(verbose)
    from typing import cast

    from openai.types.shared import ReasoningEffort

    from mlime.endpoint import UnfinishedError
    from mlime.generate import generate

    try:
        report = generate(
            dump, eval_set, answers, concurrency, cast(ReasoningEffort, effort), with_hypotheses
        )
    except UnfinishedError as error:
        # No summary for a slice with unanswered records: it would count
        # the endpoint's failures as the model's wrong answers.
        typer.echo(f"unfinished: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(report.render())
    if out is not None:
        out.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")


@eval_app.command("dump-answers")
def eval_dump_answers(
    dump: Path = typer.Option(..., help="The dump `eval generate` was run on"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    answers: Path = typer.Option(..., help="The answers file `eval generate` wrote"),
    out: Path = typer.Option(..., help="The dump file to write"),
) -> None:
    """Write the generator's answers as a dump the slices read."""
    from mlime.dumps import answer_rows, write_dump

    typer.echo(f"{out}: {write_dump(answer_rows(dump, eval_set, answers), out)} records")


@eval_app.command("dump-gui")
def eval_dump_gui(
    results: Path = typer.Option(..., help="The journal ime-drive wrote"),
    eval_set: Path = typer.Option(..., help="The eval set the journal was typed from"),
    slice_: str = typer.Option("test", "--slice", help="Which records to keep: all, dev or test"),
    out: Path = typer.Option(..., help="The dump file to write"),
) -> None:
    """Write a GUI engine's committed sentences as a dump the slices read."""
    from mlime.dumps import journal_rows, write_dump

    typer.echo(f"{out}: {write_dump(journal_rows(results, eval_set, slice_), out)} records")


@eval_app.command("dump-rime")
def eval_dump_rime(
    report: Path = typer.Option(..., help="The report `eval rime --out` wrote"),
    eval_set: Path = typer.Option(..., help="The eval set RIME was typed from"),
    out: Path = typer.Option(..., help="The dump file to write"),
) -> None:
    """Write RIME's committed sentences as a dump the slices read."""
    from mlime.dumps import report_rows, write_dump

    typer.echo(f"{out}: {write_dump(report_rows(report, eval_set), out)} records")


@eval_app.command("rime")
def eval_rime(
    dump: Path = typer.Option(..., help="fused-eval --dump file naming the slice's records"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    library: Path = typer.Option(..., help="librime's dynamic library, e.g. librime.dylib"),
    data_dir: Path = typer.Option(..., help="Deployed RIME data directory (rime_deployer --build)"),
    schema: str = typer.Option("luna_pinyin_simp", help="Schema id to type with"),
    out: Path = typer.Option(None, help="Where to write the report, with every sentence, as JSON"),
    verbose: bool = VERBOSE,
) -> None:
    """Type each record's keystrokes into RIME, accept its defaults, and report the slice."""
    configure(verbose)
    from mlime.rescore import read_dump
    from mlime.rime import measure, write_report

    report = measure(read_dump(dump, eval_set), library, data_dir, schema)
    typer.echo(report.render())
    if out is not None:
        write_report(report, out)


@eval_app.command("drift")
def eval_drift(
    dump: Path = typer.Option(..., help="A --dump file: fused-eval's or `eval e2e`'s"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    samples: Path = typer.Option(
        Path("data/run3_pool/samples"), help="Directory of the sample shards rarity is read off"
    ),
    slice_: str = typer.Option("test", "--slice", help="test (default), dev or all"),
    dev_share: float = typer.Option(0.0905, help="Share of the set that is development data"),
    verbose: bool = VERBOSE,
) -> None:
    """Count the top-1 answers by kind and how rare the substituted characters are."""
    configure(verbose)
    from mlime.drift import FrequencyRanks, measure
    from mlime.rescore import read_dump

    if slice_ not in ("dev", "test", "all"):
        raise typer.BadParameter("--slice must be dev, test or all")
    ranks = FrequencyRanks.from_shards(list(samples.glob("*.parquet")))
    typer.echo(f"sample: {samples}, {ranks.characters:,} characters, {len(ranks.ranks):,} distinct")
    drift = measure(read_dump(dump, eval_set), eval_set, ranks, slice_, dev_share)
    typer.echo(f"slice: {slice_}\n{drift.render()}")


@eval_app.command("e2e")
def eval_e2e(
    checkpoint: Path = typer.Option(..., help="An e2e checkpoint written by `train e2e`"),
    lattice: Path = typer.Option(..., help="A lattice written by `ime-cli emit-lattice`"),
    eval_set: Path = typer.Option(..., help="The eval set the lattice was decoded from"),
    char_table: Path = CHAR_TABLE,
    slice_: str = typer.Option(
        "test", "--slice", help="test (default), dev or all -- the keyed split"
    ),
    dev_share: float = typer.Option(0.0905, help="Share of the set that is development data"),
    beam_width: int = typer.Option(16, help="Beams per lattice path"),
    top_k: int = typer.Option(8, help="Hypotheses kept per record"),
    context: bool = typer.Option(True, help="Let the encoder read each record's context"),
    token_budget: int = typer.Option(8192, help="Padded positions per encoder forward"),
    dump: Path = typer.Option(
        ...,
        help="Where each record's hypotheses go, as fused-eval --dump JSON Lines; "
        "a run started again on the same dump continues where it stopped",
    ),
    records_per_chunk: int = typer.Option(
        256, help="Records decoded between two writes of the dump"
    ),
    row_positions: int = typer.Option(
        16384, help="Beam rows times positions one decode batch may hold"
    ),
    ambiguity: Path = typer.Option(
        None,
        help="The ime-ambiguity binary (cargo build -p ime-eval --features cli); "
        "given, each slice's report adds the ambiguity slice of the dump (#150)",
    ),
    out: Path = typer.Option(None, help="Where the report text goes"),
    verbose: bool = VERBOSE,
) -> None:
    """Beam-search a lattice with an e2e checkpoint and report as `ime-eval` does."""
    configure(verbose)
    from mlime.data.corpus import default_char_table
    from mlime.train.e2e_eval import ambiguity_report, evaluate
    from mlime.train.qwen_tower import load_context_tokenizer
    from mlime.train.run import build_lexicon_for, load_tokenizer
    from mlime.train.spans import SpanVocab

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    if slice_ not in ("dev", "test", "all"):
        raise typer.BadParameter("--slice must be dev, test or all")
    spans = SpanVocab.load()
    recorded = _e2e_config(checkpoint)
    tokenizer = load_tokenizer(recorded.base_model)
    reports = evaluate(
        checkpoint=checkpoint,
        lattice=lattice,
        eval_set=eval_set,
        tokenizer=tokenizer,
        context_tokenizer=tokenizer
        if recorded.context is None
        else load_context_tokenizer(recorded.context),
        lexicon=build_lexicon_for(table, tokenizer, spans),
        spans=spans,
        slice_=slice_,
        dev_share=dev_share,
        beam_width=beam_width,
        top_k=top_k,
        with_context=context,
        token_budget=token_budget,
        dump=dump,
        records_per_chunk=records_per_chunk,
        row_positions=row_positions,
    )
    sections = []
    for name, report in reports:
        section = f"slice: {name}\n{report.render()}"
        if ambiguity is not None:
            slice_report = ambiguity_report(ambiguity, eval_set, dump, name, dev_share)
            section += "\n\n" + slice_report.rstrip("\n")
        sections.append(section)
    rendered = "\n\n".join(sections)
    typer.echo(rendered)
    if out is not None:
        out.write_text(rendered + "\n", encoding="utf-8")


@eval_app.command("keys")
def eval_keys(
    checkpoint: Path = typer.Option(
        None, help="A joint-stage key-level checkpoint (S2, #257), decoded by PyTorch"
    ),
    coreml: Path = typer.Option(
        None,
        "--coreml",
        help="The converted Core ML model instead of a checkpoint (macOS): the directory "
        "`mlime-coreml convert` leaves, with key-model.json beside the models (#266)",
    ),
    replay: bool = typer.Option(
        False,
        "--replay",
        help="With --coreml, decode each record as its key prefixes typed in order, each "
        "keystroke speculating on the last one's queries; the last keystroke is the result",
    ),
    eval_set: Path = typer.Option(..., help="The eval set: each record's pinyin is its keys"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(
        None, help="ime-pinyin's typo.json, which the verifier reads; found upwards when omitted"
    ),
    syllables: Path = typer.Option(
        None, help="ime-pinyin's syllables.txt, which the verifier reads; found upwards"
    ),
    slice_: str = typer.Option(
        None,
        "--slice",
        help="dev, test or all at one fixed weight point; replaced by --select-on-dev",
    ),
    select_on_dev: bool = typer.Option(
        False,
        "--select-on-dev",
        help="Sweep the --beta x --gamma x --arc-prior x combination grid on the dev slice, "
        "choose by dev "
        "top-1 (ties: top-8, then the smaller beta, then the first given), then decode test "
        "at the choice",
    ),
    selection_only: bool = typer.Option(
        False, help="With --select-on-dev, stop after the choice: test is not decoded"
    ),
    beta: list[float] = typer.Option([1.0], help="The transition's weight; repeat to sweep"),
    gamma: list[float] = typer.Option([1.0], help="The correction cost's weight; repeat to sweep"),
    viterbi: bool = typer.Option(
        None,
        "--viterbi/--sum",
        help="Combine a prefix's covers by max or by log-sum-exp; with --select-on-dev and "
        "neither given, both are swept; at a fixed point the default is --sum",
    ),
    dev_share: float = typer.Option(0.0905, help="Share of the set that is development data"),
    beam: int = typer.Option(8, help="Prefixes the search keeps after each key"),
    top_k: int = typer.Option(8, help="Hypotheses kept per record"),
    arcs: Path = typer.Option(
        None,
        "--arcs",
        help="The word arcs' lexicon (`word<TAB>category` rows, e.g. data/lexicon/knowledge.tsv): "
        "its entries are proposed whole where the keys type them, with a prior (#282)",
    ),
    arc_category: list[str] = typer.Option(
        ["idiom"], "--arc-category", help="A category of --arcs to propose; repeat for several"
    ),
    arc_width: int = typer.Option(8, "--arc-width", help="Arcs landing per record and key offset"),
    arc_prior: list[float] = typer.Option(
        [0.0],
        "--arc-prior",
        help="What each arc a cover contains adds to it; repeat to sweep with --select-on-dev. "
        "0 is the search without arcs; above 0 needs --arcs",
    ),
    context: bool = typer.Option(True, help="Let the model read each record's context"),
    token_budget: int = typer.Option(8192, help="Padded positions per encoder forward"),
    records: int = typer.Option(
        None, help="Decode only the first N records of each slice; the whole slice when omitted"
    ),
    dump_dir: Path = typer.Option(
        ...,
        help="Where each slice and weight point's dump goes, and the selection; "
        "a run started again on the same directory continues where it stopped",
    ),
    records_per_chunk: int = typer.Option(
        256, help="Records decoded between two writes of the dumps"
    ),
    ambiguity: Path = typer.Option(
        None,
        help="The ime-ambiguity binary (cargo build -p ime-eval --features cli); "
        "given, each reported section adds the ambiguity slice of its dump (#150)",
    ),
    out: Path = typer.Option(None, help="Where the report text goes"),
    verbose: bool = VERBOSE,
) -> None:
    """Decode a key-level checkpoint from each record's keys and report as `ime-eval` does."""
    configure(verbose)
    from mlime.data.corpus import default_char_table
    from mlime.locate import find_upwards
    from mlime.train.e2e_eval import ambiguity_report
    from mlime.train.key_eval import load_key_run, report_keys, weight_grid
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    if records is not None and records < 1:
        raise typer.BadParameter("--records must be positive")
    if (checkpoint is None) == (coreml is None):
        raise typer.BadParameter("name exactly one of --checkpoint and --coreml")
    if replay and coreml is None:
        raise typer.BadParameter("--replay replays keystrokes through the Core ML model")
    if coreml is not None and sys.platform != "darwin":
        raise typer.BadParameter(
            f"--coreml runs the converted model through Core ML, which needs macOS, not "
            f"{sys.platform}"
        )

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found above the working directory; pass it")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found above the working directory; pass it")
    if select_on_dev == (slice_ is not None):
        raise typer.BadParameter("name exactly one of --slice and --select-on-dev")
    if slice_ is not None and slice_ not in ("dev", "test", "all"):
        raise typer.BadParameter("--slice must be dev, test or all")
    if selection_only and not select_on_dev:
        raise typer.BadParameter("--selection-only stops a --select-on-dev sweep")
    combinations = ([False, True] if select_on_dev else [False]) if viterbi is None else [viterbi]
    if arcs is None and any(prior > 0 for prior in arc_prior):
        raise typer.BadParameter("an --arc-prior above 0 proposes the entries of --arcs; pass it")
    if arcs is not None and coreml is not None:
        raise typer.BadParameter("--arcs runs in the PyTorch decode; the Core ML one has none")
    if emittable is not None and coreml is not None:
        raise typer.BadParameter(
            "--coreml reads its emittable characters from key-model.json; omit --emittable"
        )
    if arc_width < 1:
        raise typer.BadParameter("--arc-width must be positive")
    grid = weight_grid(beta, gamma, combinations, arc_prior)
    if not select_on_dev and len(grid) != 1:
        raise typer.BadParameter(
            "a fixed --slice decodes one --beta, one --gamma and one --arc-prior"
        )
    statistics = None
    if coreml is not None:
        try:
            from mlime.train.key_coreml import load_coreml_key_run
        except ModuleNotFoundError as error:
            raise typer.BadParameter(
                f"--coreml needs coremltools ({error}), which is installed on macOS under "
                "Python 3.12 and 3.13"
            ) from error

        run, coreml_decoder, step = load_coreml_key_run(
            coreml,
            eval_set,
            char_table=table,
            typo_table=typo,
            syllables=inventory,
            with_context=context,
            dev_share=dev_share,
            replay=replay,
            beam=beam,
            top_k=top_k,
            records_per_chunk=records_per_chunk,
            limit=records,
        )
        statistics = coreml_decoder.statistics
        source = f"core ml: {coreml}{' (replayed keystrokes)' if replay else ''}"
    else:
        assert checkpoint is not None
        run, step = load_key_run(
            checkpoint,
            eval_set,
            char_table=table,
            typo_table=typo,
            syllables=inventory,
            with_context=context,
            token_budget=token_budget,
            dev_share=dev_share,
            beam=beam,
            top_k=top_k,
            records_per_chunk=records_per_chunk,
            limit=records,
            arcs=arcs,
            arc_categories=arc_category,
            arc_width=arc_width,
            emittable=emittable,
        )
        source = f"checkpoint: {checkpoint}"
    report = report_keys(
        run,
        dump_dir,
        grid,
        slice_=slice_,
        selection_only=selection_only,
        ambiguity=None
        if ambiguity is None
        else lambda dump, name: ambiguity_report(ambiguity, eval_set, dump, name, dev_share),
    )
    heading = f"{source} (step {step}), context {'on' if context else 'off'}"
    rendered = f"{heading}\n\n{report}"
    if statistics is not None:
        rendered += f"\n\n{statistics.render()}"
    typer.echo(rendered)
    if out is not None:
        out.write_text(rendered + "\n", encoding="utf-8")


@eval_app.command("rerank-keys")
def eval_rerank_keys(
    checkpoint: Path = typer.Option(..., help="The key-level checkpoint that scores the sentences"),
    dump: Path = typer.Option(..., help="An `eval keys` dump of one slice at one weight point"),
    eval_set: Path = typer.Option(..., help="The eval set the dump was decoded from"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(
        None, help="ime-pinyin's typo.json; found upwards when omitted"
    ),
    syllables: Path = typer.Option(None, help="ime-pinyin's syllables.txt; found upwards"),
    beta: float = typer.Option(
        None, help="The transition's weight in S; the checkpoint's key ranking stage's when omitted"
    ),
    gamma: float = typer.Option(
        None, help="The correction cost's weight in S; the checkpoint's when omitted"
    ),
    dev_share: float = typer.Option(0.0905, help="Share of the set that is development data"),
    context: bool = typer.Option(True, help="Let the model read each record's context"),
    token_budget: int = typer.Option(8192, help="Padded positions per encoder forward"),
    out: Path = typer.Option(None, help="Where the report text goes"),
    verbose: bool = VERBOSE,
) -> None:
    """Score a key decode's dumped hypotheses and the gold by the stage's training score (S4)."""
    configure(verbose)
    from dataclasses import asdict

    from mlime.data.corpus import default_char_table
    from mlime.locate import find_upwards
    from mlime.train.e2e import recorded_config
    from mlime.train.e2e_model import KeyRankingConfig
    from mlime.train.key_eval import KeyDecoder, eval_key_records, load_key_run
    from mlime.train.key_rerank import rerank_dump
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found above the working directory")
    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found above the working directory; pass it")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found above the working directory; pass it")
    recorded = recorded_config(checkpoint).key_ranking
    if recorded is None and (beta is None or gamma is None):
        raise typer.BadParameter("the checkpoint has no key ranking stage; give --beta and --gamma")
    base = recorded or KeyRankingConfig()
    ranking = KeyRankingConfig(
        **{
            **asdict(base),
            **({"beta": beta} if beta is not None else {}),
            **({"gamma": gamma} if gamma is not None else {}),
        }
    )
    run, step = load_key_run(
        checkpoint,
        eval_set,
        char_table=table,
        typo_table=typo,
        syllables=inventory,
        with_context=context,
        token_budget=token_budget,
        dev_share=dev_share,
        emittable=emittable,
    )
    decoder = run.decoder
    if not isinstance(decoder, KeyDecoder):
        raise TypeError(f"expected the PyTorch key decoder, got {type(decoder).__name__}")
    decoder.model.eval()
    report = rerank_dump(decoder, eval_key_records(run.eval_rows), dump, ranking)
    rendered = (
        f"checkpoint: {checkpoint} (step {step}), beta {ranking.beta}, gamma {ranking.gamma}, "
        f"context {'on' if context else 'off'}\n\n{report.render()}"
    )
    typer.echo(rendered)
    if out is not None:
        out.write_text(rendered + "\n", encoding="utf-8")


def _e2e_config(checkpoint: Path) -> E2EConfig:
    """The config an e2e model was built under, read out of its own file."""
    import torch

    from mlime.train.e2e_model import E2EConfig

    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    record = state.get("e2e")
    if not isinstance(record, dict):
        raise typer.BadParameter(f"{checkpoint} holds no e2e record; it is not an e2e checkpoint")
    return E2EConfig.from_record(record)


@eval_app.command("typo-twin")
def eval_typo_twin(
    eval_set: Path = typer.Option(
        ...,
        "--eval-set",
        help="The JSON Lines eval set to corrupt, e.g. data/run3_pool/eval3.jsonl",
    ),
    out: Path = typer.Option(..., "--out", help="Where the twin's JSON Lines go"),
    seed: int = typer.Option(0, "--seed", help="The set's seed; each record's draw is keyed on it"),
    typo_table: Path = typer.Option(
        None, "--typo-table", help="ime-pinyin's typo.json; found upwards when omitted"
    ),
    syllables: Path = typer.Option(
        None, "--syllables", help="ime-pinyin's syllables.txt; found upwards when omitted"
    ),
    lattice: Path = typer.Option(
        ...,
        "--lattice",
        help="The set's emit-lattice output; its character-aligned path is the true spelling",
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Write the typo twin of an evaluation set: same records, corrupted keystrokes.

    Every record is corrupted at least once and keeps its identity through the
    `clean` field, so the twin's dev and test slices are the parent's.
    """
    configure(verbose)
    from mlime.locate import find_upwards
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table, typo_twin

    table = typo_table or default_typo_table()
    if table is None:
        raise typer.BadParameter(
            "no typo.json found above the working directory; pass --typo-table"
        )
    syllable_path = syllables or find_upwards(SYLLABLES_RELATIVE)
    if syllable_path is None:
        raise typer.BadParameter(
            "no syllables.txt found above the working directory; pass --syllables"
        )
    typer.echo(typo_twin(eval_set, out, seed, table, syllable_path, lattice))


@eval_app.command("idiom-draw")
def eval_idiom_draw(
    samples: Path = typer.Option(..., "--samples", help="The ingested corpus's samples directory"),
    sources: list[str] = typer.Option(
        ..., "--source", help="A source whose samples shards make the pool; repeatable"
    ),
    entries: Path = typer.Option(..., "--entries", help="#215's entry table (entries-215.tsv)"),
    knowledge_path: Path = typer.Option(
        ..., "--knowledge", help="The knowledge lexicon (knowledge.tsv)"
    ),
    emittable: Path = typer.Option(..., "--emittable", help="The emittable characters"),
    ordinary_cache: Path = typer.Option(
        ..., "--ordinary-cache", help="Where jieba's pinned dictionary is kept"
    ),
    eval3: Path = typer.Option(..., "--eval3", help="eval3, whose idioms set the frequencies"),
    against: list[Path] = typer.Option(
        ...,
        "--against",
        help="An evaluation or held-out file the draw must not overlap; repeatable",
    ),
    strata: int = typer.Option(10, "--strata", help="Strata of eval3's idiom frequencies"),
    size: int = typer.Option(..., "--size", help="Idioms to draw, one sentence each"),
    seed: int = typer.Option(..., "--seed", help="Seed of the idiom and sentence orders"),
    out: Path = typer.Option(..., "--out", help="A fresh root for the candidate set"),
    verbose: bool = VERBOSE,
) -> None:
    """Draw #243's idioms at eval3's run3 frequencies, one sentence each, for the judge.

    Then `mlime corpus judge --input candidates --data-dir <out>` judges them.
    """
    configure(verbose)
    from mlime.data import idiom_set

    inputs = idiom_draw_inputs(entries, knowledge_path, emittable, ordinary_cache, eval3, against)
    pool = idiom_set.read_pool(samples, sources)
    frame, census = idiom_set.draw(pool, inputs, strata, size, seed)
    idiom_set.write_draw(out, frame, census)
    typer.echo(json.dumps(census.as_dict(), ensure_ascii=False, indent=2))


def idiom_draw_inputs(
    entries: Path,
    knowledge_path: Path,
    emittable: Path,
    ordinary_cache: Path,
    eval3: Path,
    against: list[Path],
) -> idiom_set.Inputs:
    """What `idiom-draw` and `idiom-topup` read besides the pool."""
    from mlime.data import idiom_set, judge, knowledge

    ordinary = knowledge.read_ordinary_vocabulary(
        knowledge.fetch_ordinary_vocabulary(ordinary_cache)
    )
    return idiom_set.Inputs(
        table=idiom_set.read_table(entries),
        knowledge_idioms=idiom_set.read_knowledge_idioms(knowledge_path),
        emittable=frozenset(emittable.read_text(encoding="utf-8").split()),
        eval_texts=[record.text for record in idiom_set.read_records(eval3)],
        collisions=idiom_set.collisions_of(against),
        lexicon=judge.BoundaryLexicon.load(entries, ordinary),
    )


@eval_app.command("idiom-topup")
def eval_idiom_topup(
    samples: Path = typer.Option(..., "--samples", help="The ingested corpus's samples directory"),
    sources: list[str] = typer.Option(
        ..., "--source", help="A source whose samples shards make the pool; repeatable"
    ),
    entries: Path = typer.Option(..., "--entries", help="#215's entry table (entries-215.tsv)"),
    knowledge_path: Path = typer.Option(
        ..., "--knowledge", help="The knowledge lexicon (knowledge.tsv)"
    ),
    emittable: Path = typer.Option(..., "--emittable", help="The emittable characters"),
    ordinary_cache: Path = typer.Option(
        ..., "--ordinary-cache", help="Where jieba's pinned dictionary is kept"
    ),
    eval3: Path = typer.Option(..., "--eval3", help="eval3, whose idioms set the frequencies"),
    against: list[Path] = typer.Option(
        ...,
        "--against",
        help="An evaluation or held-out file the draw must not overlap; repeatable",
    ),
    strata: int = typer.Option(10, "--strata", help="Strata of eval3's idiom frequencies"),
    pool_root: Path = typer.Option(
        ..., "--pool", help="The draw's root, its first round wholly judged"
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Top up #243's draw for the strata the judge left short of eval3's proportions.

    Takes the draw's own inputs; the seed and size come from its census. Then
    `mlime corpus judge --input candidates --data-dir <pool>` judges the new files
    only, and `mlime eval idiom-set` builds from both rounds.
    """
    configure(verbose)
    from mlime.data import idiom_set

    first = idiom_set.round_one(pool_root)
    inputs = idiom_draw_inputs(entries, knowledge_path, emittable, ordinary_cache, eval3, against)
    prepared = idiom_set.prepare(idiom_set.read_pool(samples, sources), inputs, strata, first.seed)
    frame, census = idiom_set.top_up(prepared, first.size, first.judged)
    idiom_set.write_top_up(pool_root, frame, census)
    typer.echo(json.dumps(census.as_dict(), ensure_ascii=False, indent=2))


@eval_app.command("idiom-set")
def eval_idiom_set(
    judged: Path = typer.Option(
        ..., "--judged", help="The root the judge read, every file of it judged"
    ),
    layout: Literal["mined", "candidates"] = typer.Option(
        "candidates", "--input", help="How the judge read it, as `mlime corpus judge --input`"
    ),
    entries: Path = typer.Option(..., "--entries", help="#215's entry table (entries-215.tsv)"),
    against: list[Path] = typer.Option(
        ...,
        "--against",
        help="An evaluation set or pool the selection must not overlap; repeatable",
    ),
    out: Path = typer.Option(..., "--out", help="A fresh data root for the selection"),
    match_strata: bool = typer.Option(
        False,
        "--match-strata",
        help="Trim to the largest size in the draw's strata proportions, by the draw's seed",
    ),
    verbose: bool = VERBOSE,
) -> None:
    """Build #243's idiom selection from what the judge kept, as samples to annotate.

    Then `ime-cli g2p annotate --data-dir <out>` and `ime-cli export eval-set
    --data-dir <out> --typing abbreviated` make it an evaluation set, the way
    eval3's abbreviated twin was made.
    """
    configure(verbose)
    from mlime.data import judge
    from mlime.data.idiom_set import Proportions, build

    candidates: judge.Candidates = (
        judge.MinedLayout(judged) if layout == "mined" else judge.CandidateSet(judged)
    )
    proportions = Proportions.of_draw(judged) if match_strata else None
    census = build(candidates, entries, against, out, proportions)
    typer.echo(json.dumps(census.as_dict(), ensure_ascii=False, indent=2))


@eval_app.command("idiom-trim")
def eval_idiom_trim(
    records: Path = typer.Option(..., "--eval", help="The evaluation set exported from the set"),
    set_root: Path = typer.Option(..., "--set", help="The set's root, as `idiom-set` wrote it"),
    draw: Path = typer.Option(..., "--draw", help="The draw's root, whose census holds the strata"),
    entries: Path = typer.Option(..., "--entries", help="#215's entry table (entries-215.tsv)"),
    out: Path = typer.Option(..., "--out", help="Where the trimmed evaluation set goes"),
    verbose: bool = VERBOSE,
) -> None:
    """Trim an exported idiom evaluation set to the draw's strata proportions, by its seed.

    The export keeps only the sentences both annotators read alike, which
    leaves the strata uneven again.
    """
    configure(verbose)
    from mlime.data.idiom_set import Proportions, trim_eval_set

    census = trim_eval_set(records, set_root, entries, Proportions.of_draw(draw), out)
    typer.echo(json.dumps(census.as_dict(), ensure_ascii=False, indent=2))


@eval_app.command("gui")
def eval_gui(
    engine: str = typer.Option(..., help="apple, sogou or baidu -- the engine ime-drive ran"),
    results: Path = typer.Option(..., help="ime-drive's per-record JSONL output"),
    eval_set: Path = typer.Option(..., help="The eval set the run typed"),
    slice_: str = typer.Option(
        "test", "--slice", help="test (default), dev or all -- the keyed split"
    ),
    dev_share: float = typer.Option(0.0905, help="Share of the set that is development data"),
    out: Path = typer.Option(None, help="Where to write the report, with every sentence, as JSON"),
    verbose: bool = VERBOSE,
) -> None:
    """Score an ime-drive run's committed sentences like `eval rime` scores RIME."""
    configure(verbose)
    from mlime.gui import measure, write_report

    if slice_ not in ("dev", "test", "all"):
        raise typer.BadParameter("--slice must be dev, test or all")
    report = measure(results, eval_set, engine, slice_, dev_share)
    typer.echo(report.render())
    if out is not None:
        write_report(report, out)


@train_app.command("teacher")
def train_teacher(
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    out: Path = typer.Option(..., "--out", help="Directory for teacher checkpoints and metrics"),
    model: str = typer.Option("Qwen/Qwen3.8-27B", "--model", help="Base Qwen3.5 model name"),
    revision: str = typer.Option(
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "--revision",
        help="Pinned model revision (empty for latest)",
    ),
    lora_rank: int = typer.Option(64, "--lora-rank"),
    lora_alpha: float = typer.Option(128.0, "--lora-alpha"),
    lr: float = typer.Option(1e-4, "--lr"),
    batch_size: int = typer.Option(16, "--batch-size"),
    accumulate: int = typer.Option(4, "--accumulate"),
    max_steps: int = typer.Option(3125, "--max-steps"),
    checkpoint_every: int = typer.Option(250, "--checkpoint-every"),
    log_every: int = typer.Option(10, "--log-every"),
    typos: bool = typer.Option(True, "--typos/--no-typos"),
    typo_table: Path = typer.Option(None, "--typo-table"),
    syllables: Path = typer.Option(None, "--syllables"),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: Path = UNIT_LEXICON,
    context_dropout: float = typer.Option(0.30, "--context-dropout"),
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    skip_shards: int = typer.Option(
        0,
        "--skip-shards",
        help=(
            "Skip the first N interleaved training shards in O(1), e.g. to continue past S4 (#361)"
        ),
    ),
    resume: Path = typer.Option(None, "--resume", help="Checkpoint to resume mid-schedule from"),
    init_from: Path = typer.Option(
        None, "--init-from", help="Parent stage checkpoint to initialise adapter weights from"
    ),
    shuffle_buffer: int = typer.Option(4096, "--shuffle-buffer"),
    seed: int = SEED,
    verbose: bool = VERBOSE,
) -> None:
    """Fine-tune the Phase 2/3 Qwen3.8-27B LoRA teacher (#191, #326, #361)."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.train.teacher import (
        DEFAULT_HELD_OUT_SHARDS,
        TeacherStreamState,
        TeacherTrainConfig,
        corpus_teacher_stream,
        load_student_lexicon,
        load_teacher,
        recorded_teacher_characters,
        recorded_teacher_stream_state,
        train_teacher_loop,
    )

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found; pass --char-table")
    effective_emittable: Path | Sequence[str] | None = emittable
    if effective_emittable is None and resume is not None and resume.is_file():
        effective_emittable = recorded_teacher_characters(resume)
    if effective_emittable is None and init_from is not None and init_from.is_file():
        effective_emittable = recorded_teacher_characters(init_from)
    lexicon = load_student_lexicon(table, emittable=effective_emittable)
    layout = DataLayout(data_dir)
    rev = revision or None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher, tokenizer = load_teacher(
        lexicon.characters,
        model_name=model,
        revision=rev,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        dtype=dtype,
        device=device,
        gradient_checkpointing=device.type == "cuda",
    )
    skip = 0
    start_cursor: TeacherStreamState | None = None
    if resume is not None and resume.is_file():
        start_cursor = recorded_teacher_stream_state(resume)
        if start_cursor is None:
            ckpt = torch.load(resume, map_location="cpu", weights_only=False)
            skip = int(ckpt.get("step", 0)) * batch_size * accumulate
    live_state = TeacherStreamState()
    effective_held_out: Sequence[str] | None = (
        tuple(held_out_shard)
        if held_out_shard
        else (None if train_shard else DEFAULT_HELD_OUT_SHARDS)
    )
    stream = corpus_teacher_stream(
        layout.samples,
        labels or data_dir / "labels",
        table,
        shards=train_shard or None,
        held_out=effective_held_out,
        typos=typos,
        typo_table=typo_table,
        syllables=syllables,
        unit_initials=unit_initials,
        unit_lexicon=unit_lexicon,
        emittable=lexicon.characters,
        context_dropout=context_dropout,
        seed=seed,
        skip_examples=skip,
        skip_shards=skip_shards,
        start_cursor=start_cursor,
        state_out=live_state,
        shuffle_buffer=shuffle_buffer,
    )
    cfg = TeacherTrainConfig(
        model=model,
        revision=rev,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lr=lr,
        batch_size=batch_size,
        accumulate=accumulate,
        max_steps=max_steps,
        seed=seed,
        log_every=log_every,
        checkpoint_every=checkpoint_every,
        gradient_checkpointing=device.type == "cuda",
    )
    summary = train_teacher_loop(
        teacher,
        tokenizer,
        stream,
        out,
        cfg,
        resume_path=resume,
        init_from=init_from,
        stream_state=live_state,
    )
    typer.echo(json.dumps(summary, indent=2))


@eval_app.command("teacher")
def eval_teacher(
    adapter: Path = typer.Option(..., "--adapter", help="Saved teacher checkpoint or adapter"),
    eval_set: Path = typer.Option(..., "--eval-set", help="Evaluation JSONL file"),
    model: str = typer.Option("Qwen/Qwen3.8-27B", "--model"),
    revision: str = typer.Option("37561816e66b5b9153b1b64c10968c18c1e6f4a0", "--revision"),
    lora_rank: int = typer.Option(64, "--lora-rank"),
    lora_alpha: float = typer.Option(128.0, "--lora-alpha"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(None, "--typo-table"),
    syllables: Path = typer.Option(None, "--syllables"),
    slice_: str = typer.Option("dev", "--slice", help="dev, test or all"),
    dev_share: float = typer.Option(0.0905, "--dev-share"),
    context: bool = typer.Option(True, "--context/--no-context"),
    beam: int = typer.Option(8, "--beam"),
    gamma: float = typer.Option(1.0, "--gamma"),
    batch_records: int = typer.Option(16, "--batch-records"),
    dump: Path = typer.Option(None, "--dump", help="Resumable per-record JSONL dump"),
    out: Path = typer.Option(None, "--out", help="Where to write the rendered metrics table"),
    limit: int = typer.Option(None, "--limit"),
    verbose: bool = VERBOSE,
) -> None:
    """Evaluate the Phase 2 Qwen teacher with lattice-constrained beam search (#191, #326)."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.legality import Legality
    from mlime.locate import find_upwards
    from mlime.train.teacher import (
        evaluate_teacher,
        load_student_lexicon,
        load_teacher,
        recorded_teacher_characters,
    )
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found; pass --char-table")
    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found; pass --typo-table")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found; pass --syllables")
    effective_emittable: Path | Sequence[str] | None = (
        emittable if emittable is not None else recorded_teacher_characters(adapter)
    )
    lexicon = load_student_lexicon(table, emittable=effective_emittable)
    legality = Legality.load(
        lexicon.characters, char_table=table, typo_table=typo, syllables=inventory
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher, tokenizer = load_teacher(
        lexicon.characters,
        model_name=model,
        revision=revision or None,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        adapter_path=adapter,
    )
    report, _ = evaluate_teacher(
        teacher,
        tokenizer,
        eval_set,
        legality,
        slice_=slice_,
        dev_share=dev_share,
        with_context=context,
        beam=beam,
        gamma=gamma,
        dump_path=dump,
        limit=limit,
        batch_records=batch_records,
    )
    rendered = report.render()
    typer.echo(rendered)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")


@train_app.command("generate-beams")
def train_generate_beams(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Key-level student checkpoint"),
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    out: Path = typer.Option(..., "--out", help="Output directory for Stage A Parquet shards"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(None, "--typo-table"),
    syllables: Path = typer.Option(None, "--syllables"),
    typos: bool = typer.Option(True, "--typos/--no-typos"),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: Path = UNIT_LEXICON,
    context_dropout: float = typer.Option(0.25, "--context-dropout"),
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    skip_shards: int = typer.Option(0, "--skip-shards"),
    beam: int = typer.Option(8, "--beam"),
    top_k: int = typer.Option(8, "--top-k"),
    beta: float = typer.Option(2.0, "--beta"),
    gamma: float = typer.Option(1.0, "--gamma"),
    viterbi: bool = typer.Option(False, "--viterbi/--sum"),
    token_budget: int = typer.Option(8192, "--token-budget"),
    batch_records: int = typer.Option(256, "--batch-records"),
    checkpoint_every_rows: int = typer.Option(2000, "--checkpoint-every-rows"),
    max_per_shard: int = typer.Option(None, "--max-per-shard"),
    seed: int = SEED,
    verbose: bool = VERBOSE,
) -> None:
    """Decode corpus shards with the key-level student into Stage A beam Parquet shards (#361)."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.legality import Legality
    from mlime.locate import find_upwards
    from mlime.train.beams import generate_student_beams
    from mlime.train.e2e import load_key_model, recorded_characters, recorded_config
    from mlime.train.key_eval import KeyDecoder, KeyWeights, build_key_collator
    from mlime.train.run import Vocabularies
    from mlime.train.samples import DEFAULT_CONTEXT_TOKENS
    from mlime.train.teacher import DEFAULT_HELD_OUT_SHARDS
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found; pass --char-table")
    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found; pass --typo-table")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found; pass --syllables")
    recorded = recorded_config(checkpoint)
    if recorded.keys is None:
        raise typer.BadParameter(f"{checkpoint} is not a key-level checkpoint")
    effective_emittable = emittable if emittable is not None else recorded_characters(checkpoint)
    vocabularies = Vocabularies.load(
        table, recorded.base_model, recorded.context, emittable=effective_emittable
    )
    legality = Legality.load(
        vocabularies.lexicon.characters,
        char_table=table,
        typo_table=typo,
        syllables=inventory,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_key_model(
        checkpoint, vocabularies.lexicon, device, char_table=table, allow_widen=True
    )
    collator = build_key_collator(
        vocabularies.spans,
        vocabularies.lexicon,
        vocabularies.tokenizer,
        vocabularies.context_tokenizer,
        with_context=True,
        max_context_tokens=DEFAULT_CONTEXT_TOKENS,
    )
    decoder = KeyDecoder(
        model=model,
        lexicon=vocabularies.lexicon,
        collator=collator,
        legality=legality,
        options=recorded.keys.options,
        device=device,
        token_budget=token_budget,
        beam=beam,
        top_k=top_k,
    )
    layout = DataLayout(data_dir)
    effective_held_out: Sequence[str] | None = (
        tuple(held_out_shard)
        if held_out_shard
        else (None if train_shard else DEFAULT_HELD_OUT_SHARDS)
    )
    summary = generate_student_beams(
        decoder,
        layout.samples,
        labels or data_dir / "labels",
        out,
        weights=KeyWeights(beta=beta, gamma=gamma, viterbi=viterbi),
        shards=train_shard or None,
        held_out=effective_held_out,
        skip_shards=skip_shards,
        typos=typos,
        typo_table=typo,
        unit_initials=unit_initials,
        unit_lexicon=unit_lexicon,
        context_dropout=context_dropout,
        seed=seed,
        max_per_shard=max_per_shard,
        batch_records=batch_records,
        checkpoint_every_rows=checkpoint_every_rows,
    )
    typer.echo(json.dumps(summary, indent=2))


@train_app.command("label-teacher")
def train_label_teacher(
    adapter: Path = typer.Option(..., "--adapter", help="Saved teacher checkpoint or adapter"),
    data_dir: Path = DATA_DIR,
    labels: Path = LABELS,
    candidates_dir: Path | None = typer.Option(
        None,
        "--candidates-dir",
        help="Stage A student beam Parquet shards; skips 27B beam decode (#361)",
    ),
    out: Path = typer.Option(..., "--out", help="Output directory for Parquet T1/T2/T3 shards"),
    model: str = typer.Option("Qwen/Qwen3.8-27B", "--model"),
    revision: str = typer.Option("37561816e66b5b9153b1b64c10968c18c1e6f4a0", "--revision"),
    lora_rank: int = typer.Option(64, "--lora-rank"),
    lora_alpha: float = typer.Option(128.0, "--lora-alpha"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(None, "--typo-table"),
    syllables: Path = typer.Option(None, "--syllables"),
    typos: bool = typer.Option(True, "--typos/--no-typos"),
    unit_initials: float = UNIT_INITIALS,
    unit_lexicon: Path = UNIT_LEXICON,
    context_dropout: float = typer.Option(0.25, "--context-dropout"),
    train_shard: list[str] = TRAIN_SHARD,
    held_out_shard: list[str] = HELD_OUT_SHARD,
    beam: int = typer.Option(8, "--beam"),
    gamma: float = typer.Option(1.0, "--gamma"),
    top_k_t1: int = typer.Option(32, "--top-k-t1"),
    batch_records: int = typer.Option(16, "--batch-records"),
    score_batch_size: int = typer.Option(64, "--score-batch-size"),
    checkpoint_every_rows: int = typer.Option(1000, "--checkpoint-every-rows"),
    max_per_shard: int = typer.Option(None, "--max-per-shard"),
    seed: int = SEED,
    verbose: bool = VERBOSE,
) -> None:
    """Write offline resumable T1/T2/T3 Parquet teacher labels shard by shard (S5, #191, #361)."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.legality import Legality
    from mlime.locate import find_upwards
    from mlime.train.teacher import (
        DEFAULT_HELD_OUT_SHARDS,
        label_candidates_shards,
        label_corpus_shards,
        load_student_lexicon,
        load_teacher,
        recorded_teacher_characters,
    )
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found; pass --char-table")
    effective_emittable: Path | Sequence[str] | None = (
        emittable if emittable is not None else recorded_teacher_characters(adapter)
    )
    lexicon = load_student_lexicon(table, emittable=effective_emittable)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher, tokenizer = load_teacher(
        lexicon.characters,
        model_name=model,
        revision=revision or None,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        adapter_path=adapter,
    )
    if candidates_dir is not None:
        summary = label_candidates_shards(
            teacher,
            tokenizer,
            candidates_dir,
            out,
            shards=train_shard or None,
            top_k_t1=top_k_t1,
            max_per_shard=max_per_shard,
            batch_records=batch_records,
            score_batch_size=score_batch_size,
            checkpoint_every_rows=checkpoint_every_rows,
        )
        typer.echo(json.dumps(summary, indent=2))
        return

    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found; pass --typo-table")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found; pass --syllables")
    legality = Legality.load(
        lexicon.characters, char_table=table, typo_table=typo, syllables=inventory
    )
    layout = DataLayout(data_dir)
    effective_held_out: Sequence[str] | None = (
        tuple(held_out_shard)
        if held_out_shard
        else (None if train_shard else DEFAULT_HELD_OUT_SHARDS)
    )
    summary = label_corpus_shards(
        teacher,
        tokenizer,
        layout.samples,
        labels or data_dir / "labels",
        table,
        legality,
        out,
        shards=train_shard or None,
        held_out=effective_held_out,
        typos=typos,
        typo_table=typo,
        syllables=inventory,
        unit_initials=unit_initials,
        unit_lexicon=unit_lexicon,
        emittable=lexicon.characters,
        context_dropout=context_dropout,
        seed=seed,
        beam=beam,
        gamma=gamma,
        top_k_t1=top_k_t1,
        max_per_shard=max_per_shard,
        batch_records=batch_records,
        score_batch_size=score_batch_size,
        checkpoint_every_rows=checkpoint_every_rows,
    )
    typer.echo(json.dumps(summary, indent=2))


@train_app.command("distill-keys")
def train_distill_keys(
    init_from: Path = typer.Option(
        ..., "--init-from", help="Parent key-level student checkpoint (e.g. S4/S5-prelude)"
    ),
    labels_dir: Path = typer.Option(
        ..., "--labels-dir", help="Directory of S5 offline teacher Parquet shards"
    ),
    out: Path = typer.Option(..., "--out", help="Output directory for checkpoints and metrics"),
    char_table: Path = CHAR_TABLE,
    emittable: Path | None = EMITTABLE,
    typo_table: Path = typer.Option(None, "--typo-table"),
    syllables: Path = typer.Option(None, "--syllables"),
    charlm_teacher: Path = typer.Option(
        None,
        "--charlm-teacher",
        help="Frozen Char-LM checkpoint calibrating the student's on-policy beam",
    ),
    base_lr: float = typer.Option(1e-5, "--base-lr"),
    new_lr: float = typer.Option(1e-5, "--new-lr"),
    weight_decay: float = typer.Option(0.01, "--weight-decay"),
    warmup_fraction: float = typer.Option(0.04, "--warmup-fraction"),
    batch_size: int = typer.Option(32, "--batch-size"),
    accumulate: int = typer.Option(4, "--accumulate"),
    max_steps: int = typer.Option(1562, "--max-steps"),
    log_every: int = typer.Option(20, "--log-every"),
    checkpoint_every: int = typer.Option(500, "--checkpoint-every"),
    ctc_weight: float = typer.Option(1.0, "--ctc-weight"),
    ce_weight: float = typer.Option(0.5, "--ce-weight"),
    t1_weight: float = typer.Option(0.5, "--t1-weight"),
    t1_temperature: float = typer.Option(1.9, "--t1-temperature"),
    t1_clean_only: bool = typer.Option(False, "--t1-clean-only/--no-t1-clean-only"),
    t1_gold_first: bool = typer.Option(False, "--t1-gold-first/--no-t1-gold-first"),
    t2_weight: float = typer.Option(1.0, "--t2-weight"),
    t2_scale: float = typer.Option(0.6, "--t2-scale"),
    t2_gold_first: bool = typer.Option(True, "--t2-gold-first/--no-t2-gold-first"),
    rank_t3_weight: float = typer.Option(0.0, "--rank-t3-weight"),
    rank_online_weight: float = typer.Option(0.05, "--rank-online-weight"),
    lm_weight: float = typer.Option(1.0, "--lm-weight"),
    lm_scale: float = typer.Option(0.6, "--lm-scale"),
    beam: int = typer.Option(8, "--beam"),
    negatives: int = typer.Option(8, "--negatives"),
    other_lengths: int = typer.Option(1, "--other-lengths"),
    beta: float = typer.Option(2.0, "--beta"),
    gamma: float = typer.Option(1.0, "--gamma"),
    mix_shards: int = typer.Option(16, "--mix-shards"),
    pool_batches: int = typer.Option(32, "--pool-batches"),
    prefetch_batches: int = typer.Option(8, "--prefetch-batches"),
    resume: Path = typer.Option(None, "--resume", help="Mid-schedule checkpoint to resume from"),
    seed: int = SEED,
    verbose: bool = VERBOSE,
) -> None:
    """Distil S5 offline teacher labels with on-policy beam calibration (S6, #191, #350)."""
    configure(verbose)
    import torch

    from mlime.data.corpus import default_char_table
    from mlime.legality import Legality
    from mlime.locate import find_upwards
    from mlime.train.distill import (
        DistillConfig,
        DistillTrainConfig,
        ParquetDistillSource,
        TeacherLabelShards,
        train_distill_loop,
    )
    from mlime.train.e2e import load_key_model, recorded_characters, recorded_config
    from mlime.train.run import Vocabularies
    from mlime.typo import SYLLABLES_RELATIVE, default_typo_table

    table = char_table or default_char_table()
    if table is None:
        raise typer.BadParameter("no char_pinyin.tsv found; pass --char-table")
    typo = typo_table or default_typo_table()
    if typo is None:
        raise typer.BadParameter("no typo.json found; pass --typo-table")
    inventory = syllables or find_upwards(SYLLABLES_RELATIVE)
    if inventory is None:
        raise typer.BadParameter("no syllables.txt found; pass --syllables")

    recorded = recorded_config(init_from)
    effective_emittable: Path | Sequence[str] | None = emittable
    if effective_emittable is None and resume is not None and resume.is_file():
        effective_emittable = recorded_characters(resume)
    if effective_emittable is None:
        effective_emittable = recorded_characters(init_from)
    vocabularies = Vocabularies.load(
        table, recorded.base_model, recorded.context, emittable=effective_emittable
    )
    legality = Legality.load(
        vocabularies.lexicon.characters,
        char_table=table,
        typo_table=typo,
        syllables=inventory,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_key_model(
        init_from, vocabularies.lexicon, device, char_table=table, allow_widen=True
    )
    collator = vocabularies.key_collator(context_dropout=0.0, seed=seed)
    cfg = DistillTrainConfig(
        distill=DistillConfig(
            ctc_weight=ctc_weight,
            ce_weight=ce_weight,
            t1_weight=t1_weight,
            t1_temperature=t1_temperature,
            t1_clean_only=t1_clean_only,
            t1_gold_first=t1_gold_first,
            t2_weight=t2_weight,
            t2_scale=t2_scale,
            t2_gold_first=t2_gold_first,
            rank_t3_weight=rank_t3_weight,
            rank_online_weight=rank_online_weight,
            lm_weight=lm_weight,
            lm_scale=lm_scale,
            beam=beam,
            negatives=negatives,
            other_lengths=other_lengths,
            beta=beta,
            gamma=gamma,
        ),
        base_lr=base_lr,
        new_lr=new_lr,
        weight_decay=weight_decay,
        warmup_fraction=warmup_fraction,
        batch_size=batch_size,
        accumulate=accumulate,
        max_steps=max_steps,
        seed=seed,
        log_every=log_every,
        checkpoint_every=checkpoint_every,
        pool_batches=pool_batches,
        prefetch_batches=prefetch_batches,
    )
    stream_source = (
        ParquetDistillSource(
            shards_dir=labels_dir,
            char_table=table,
            typo_table=typo,
            syllables=inventory,
            base_model=recorded.base_model,
            context_model=recorded.context,
            seed=seed,
            charlm_path=charlm_teacher if lm_weight > 0.0 else None,
            mix_shards=mix_shards,
            emittable=vocabularies.lexicon.characters,
        )
        if prefetch_batches > 0
        else None
    )
    summary = train_distill_loop(
        model,
        collator,
        legality,
        TeacherLabelShards(labels_dir, seed=seed, mix_shards=mix_shards),
        out,
        cfg,
        resume_path=resume,
        charlm_path=charlm_teacher,
        stream_source=stream_source,
        options=model.keys_config.options,
    )
    typer.echo(json.dumps(summary, indent=2))


def run() -> None:
    """The `mlime` entry point.

    Typer answers an `EOFError` raised anywhere inside a command -- `torch.load`
    on a truncated checkpoint, for one -- with a bare "Aborted." and exit 1, so
    the failure's cause never reaches the log; raise that cause instead.
    """
    try:
        app()
    except SystemExit as exit_:
        abort = exit_.__context__
        if isinstance(abort, typer.Abort) and isinstance(abort.__cause__, EOFError):
            raise abort.__cause__ from None
        raise


if __name__ == "__main__":
    run()
