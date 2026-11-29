"""The e2e kernel's resume pick, exercised against mounted trios.

kaggle/e2e/kernel.py is a kernel script rather than a package module, so it
is imported by path; INPUTS and SEGMENT stand in for the mount layout and
the stamp a push applies.
"""

import gzip
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType

import pytest
import torch

KERNEL_PATH = Path(__file__).resolve().parents[2] / "kaggle" / "e2e" / "kernel.py"


def load_kernel(monkeypatch: pytest.MonkeyPatch, inputs: Path, segment: int) -> ModuleType:
    """kernel.py as a module, with its mounts and its stamp redirected."""
    spec = importlib.util.spec_from_file_location("e2e_kernel", KERNEL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "INPUTS", inputs)
    monkeypatch.setattr(module, "SEGMENT", segment)
    return module


def trio(
    directory: Path,
    step: int,
    world: int = 2,
    segment: int = 0,
    max_steps: int = 100,
    last_step: int | None = None,
) -> Path:
    """A mounted resume trio whose checkpoint itself records *step*."""
    directory.mkdir(parents=True)
    torch.save(
        {"step": step, "positions": [{} for _ in range(world)]},
        directory / "checkpoint-paused.pt",
    )
    (directory / "run-config.json").write_text(
        json.dumps({"max_steps": max_steps, "epochs": 1, "segment": segment})
    )
    (directory / "run-summary.json").write_text(
        json.dumps({"last_step": step if last_step is None else last_step})
    )
    return directory


def test_segment_zero_with_a_mounted_trio_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A re-pushed segment 0 resumes what a Colab leg published."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    mounted = trio(tmp_path / "mlime-e2e-resume", step=40, segment=5)
    picked = kernel.previous_segment()
    assert picked is not None
    assert picked["checkpoint"] == mounted / "checkpoint-paused.pt"
    assert picked["world"] == 2


def test_segment_zero_with_nothing_mounted_starts_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    assert kernel.previous_segment() is None


def test_a_later_segment_with_nothing_mounted_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=2)
    with pytest.raises(FileNotFoundError, match="no resumable trio"):
        kernel.previous_segment()


def test_the_pick_is_the_checkpoint_step_not_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A summary's last_step can claim more than its checkpoint holds."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=3)
    ahead = trio(tmp_path / "mlime-e2e-resume", step=150, last_step=50)
    behind = trio(tmp_path / "mlime-e2e-s2" / "run", step=100, last_step=200)
    picked = kernel.previous_segment()
    assert picked is not None and picked["mount"] == ahead
    assert picked["checkpoint"] != behind / "checkpoint-paused.pt"


def test_two_lineages_of_run_config_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mounted trios that describe different runs fail the pick by name."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=3)
    trio(tmp_path / "a", step=10, max_steps=100)
    trio(tmp_path / "b", step=20, max_steps=200)
    with pytest.raises(ValueError, match="max_steps"):
        kernel.previous_segment()


def finished(directory: Path, stage: dict[str, object] | None) -> Path:
    """A mounted finished run whose run-config records *stage* (v1's records none)."""
    (directory / "run").mkdir(parents=True)
    (directory / "run" / "checkpoint-final.pt").write_bytes(b"")
    config: dict[str, object] = {"max_steps": 10, "epochs": 1, "segment": 3}
    if stage is not None:
        config.update(stage)
    (directory / "run-config.json").write_text(json.dumps(config))
    return directory / "run" / "checkpoint-final.pt"


def test_a_ranking_stage_starts_from_v1_and_evaluates_only_its_own_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """v1's finished run is the start of a ranking stage, never its result."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    ranking = {"segmentations": 8, "beam": 4, "negatives": 8, "weight": 1.0}
    monkeypatch.setattr(kernel, "RANKING", ranking)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-final")
    monkeypatch.setattr(kernel, "WHOLE_ALPHABET", True)
    v1 = finished(tmp_path / "mlime-e2e-final", None)
    assert kernel.init_checkpoint() == v1
    assert kernel.finished_checkpoint() is None
    assert kernel.start_argv(None, v1) == ["--init-e2e", str(v1)]
    assert kernel.ranking_argv(Path("/bin/ime-segment")) == [
        "--ranking",
        "--segmenter",
        "/bin/ime-segment",
        "--rank-segmentations",
        "8",
        "--rank-beam",
        "4",
        "--rank-negatives",
        "8",
        "--rank-weight",
        "1.0",
    ]

    ranked = finished(tmp_path / "mlime-e2e-rank-s2", kernel.stage())
    assert kernel.finished_checkpoint() == ranked
    assert kernel.init_checkpoint() == v1

    # The v1 kernel sees v1's run as its own finished one, and ranks nothing.
    monkeypatch.setattr(kernel, "RANKING", None)
    monkeypatch.setattr(kernel, "INIT_FROM", None)
    monkeypatch.setattr(kernel, "WHOLE_ALPHABET", False)
    assert kernel.finished_checkpoint() == v1
    assert kernel.ranking_argv(Path("/bin/ime-segment")) == []
    assert kernel.start_argv((Path("/enc"), Path("/dec")), None) == [
        "--init-encoder",
        "/enc",
        "--init-decoder",
        "/dec",
    ]


def test_a_control_stage_is_told_apart_from_the_ranking_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fine-tune from v1 without ranking evaluates its own run, not a ranking run's."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-final")
    monkeypatch.setattr(kernel, "WHOLE_ALPHABET", True)
    v1 = finished(tmp_path / "mlime-e2e-final", None)
    ranking = {"segmentations": 8, "beam": 4, "negatives": 8, "weight": 1.0}
    finished(
        tmp_path / "mlime-e2e-rank2-s1",
        {"ranking": ranking, "whole_alphabet": True, "init_from": "mlime-e2e-final"},
    )
    assert kernel.init_checkpoint() == v1
    assert kernel.finished_checkpoint() is None
    assert kernel.ranking_argv(Path("/bin/ime-segment")) == []

    control = finished(tmp_path / "mlime-e2e-control-s0", kernel.stage())
    assert kernel.finished_checkpoint() == control


def test_a_stage_starts_from_an_earlier_stage_mounted_as_kernel_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """INIT_FROM picks its parent by mount name, and the parent is never the result."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    finished(tmp_path / "datasets" / "lexoliu" / "mlime-e2e-final", None)
    parent = finished(
        tmp_path / "notebooks" / "lexoliu" / "mlime-e2e-control2-s0",
        {"ranking": None, "whole_alphabet": False, "init_from": "mlime-e2e-final"},
    )
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-control2-s0")
    assert kernel.init_checkpoint() == parent
    assert kernel.finished_checkpoint() is None
    assert kernel.start_argv(None, parent) == ["--init-e2e", str(parent)]

    own = finished(tmp_path / "notebooks" / "lexoliu" / "mlime-e2e-stage2-s1", kernel.stage())
    assert kernel.finished_checkpoint() == own

    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-missing")
    with pytest.raises(FileNotFoundError, match="mlime-e2e-missing"):
        kernel.init_checkpoint()


def test_a_finished_run_keeps_only_its_final_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The numbered checkpoints go; the final one and the metrics stay."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    out = tmp_path / "run"
    out.mkdir()
    for name in ("checkpoint-005000.pt", "checkpoint-010000.pt", "checkpoint-final.pt"):
        (out / name).write_bytes(b"")
    (out / "metrics.jsonl").write_text("")
    kernel.drop_numbered_checkpoints(out)
    assert sorted(path.name for path in out.iterdir()) == ["checkpoint-final.pt", "metrics.jsonl"]


def test_every_switch_the_kernel_passes_is_an_option_of_train_e2e(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The training command parses with every stamp switched on.

    The kernel builds `mlime train e2e`'s argv by hand; an option it passes
    that the command lacks otherwise surfaces only on Kaggle, after the
    install, as a usage error from every rank.
    """
    import typer
    from typer.core import TyperGroup

    from mlime.__main__ import app

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(
        kernel, "RANKING", {"segmentations": 8, "beam": 4, "negatives": 8, "weight": 1.0}
    )
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-final")
    monkeypatch.setattr(kernel, "WHOLE_ALPHABET", True)
    monkeypatch.setattr(kernel, "LEARNING_RATES", (2e-5, 2e-5))
    monkeypatch.setattr(kernel, "TYPOS", True)
    monkeypatch.setattr(kernel, "ACTIVATION_CHECKPOINTING", True)
    monkeypatch.setattr(kernel, "SEGMENT_STEPS", 70)
    monkeypatch.setattr(kernel, "SEARCH_GRAPHS", 128)
    monkeypatch.setattr(
        kernel,
        "CONTEXT_TOWER",
        {
            "tower": "Qwen/Qwen3-0.6B-Base",
            "revision": "abc",
            "lora_rank": 0,
            "lora_alpha": 16.0,
            "layers": 18,
        },
    )
    monkeypatch.setattr(kernel, "CONTEXT_WARM_UP", True)
    monkeypatch.setattr(kernel, "TOWER_GRAPHS", True)
    argv = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=tmp_path / "checkpoint-paused.pt",
        token_budget=12288,
        trace_steps=5,
        segmenter=tmp_path / "ime-segment",
    )
    command = argv.index("mlime")
    assert argv[command + 1 : command + 3] == ["train", "e2e"]
    assert argv[argv.index("--context-layers") + 1] == "18"
    group = typer.main.get_command(app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)
    train.commands["e2e"].make_context("e2e", [str(arg) for arg in argv[command + 3 :]])


def commit_repository(root: Path) -> tuple[Path, str]:
    """A repository with one commit holding `python/src/mlime/__init__.py`, and that commit."""
    import subprocess

    def git(*argv: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "commit.gpgsign=false", *argv],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    (root / "python" / "src" / "mlime").mkdir(parents=True)
    (root / "python" / "src" / "mlime" / "__init__.py").write_text("")
    git("init", "--quiet", "-b", "dev")
    git("-c", "user.email=t@invalid", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@invalid", "-c", "user.name=t", "commit", "--quiet", "-m", "one")
    return root, git("rev-parse", "HEAD")


def test_the_leg_fetches_its_commit_and_refuses_any_other_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path / "input", segment=0)
    origin, commit = commit_repository(tmp_path / "origin")
    checkout = tmp_path / "checkout"
    assert kernel.checkout(commit, checkout, str(origin)) == checkout
    assert (checkout / "python" / "src" / "mlime" / "__init__.py").is_file()
    # A second call verifies the checkout already there.
    assert kernel.checkout(commit, checkout, str(origin)) == checkout

    (checkout / "python" / "src" / "mlime" / "__init__.py").write_text("changed = True\n")
    with pytest.raises(RuntimeError, match="changed files"):
        kernel.checkout(commit, checkout, str(origin))
    with pytest.raises(RuntimeError, match=f"not the leg's {'0' * 40}"):
        kernel.checkout("0" * 40, checkout, str(origin))
    with pytest.raises(RuntimeError, match="no COMMIT is stamped"):
        kernel.checkout(None, checkout, str(origin))

    monkeypatch.setattr(kernel, "COMMIT", commit)
    monkeypatch.setattr(kernel, "CHECKOUT", tmp_path / "fresh")
    monkeypatch.setattr(kernel, "REPOSITORY", str(origin))
    monkeypatch.setattr(kernel.checkout, "__defaults__", (tmp_path / "fresh", str(origin)))
    assert kernel.package_root() == tmp_path / "fresh" / "python" / "src"


def test_a_resume_refuses_a_commit_the_run_did_not_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=1)
    monkeypatch.setattr(kernel, "COMMIT", "b" * 40)
    kernel.refuse_commit_change({"commit": "b" * 40})
    with pytest.raises(RuntimeError, match=f"recorded commit {'a' * 40}"):
        kernel.refuse_commit_change({"commit": "a" * 40})
    # v1's run-config records no commit: that is a change like any other.
    with pytest.raises(RuntimeError, match="recorded commit None"):
        kernel.refuse_commit_change({"max_steps": 10})
    monkeypatch.setattr(kernel, "ALLOW_COMMIT_CHANGE", True)
    kernel.refuse_commit_change({"commit": "a" * 40})


def test_trios_of_one_run_on_two_allowed_commits_still_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The commit is checked against the trio picked, not between candidates."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=3)
    older = trio(tmp_path / "mlime-e2e-v2-s1", step=10)
    newer = trio(tmp_path / "mlime-e2e-v2-resume", step=20)
    for mount, commit in ((older, "a" * 40), (newer, "b" * 40)):
        config = json.loads((mount / "run-config.json").read_text())
        (mount / "run-config.json").write_text(json.dumps({**config, "commit": commit}))
    picked = kernel.previous_segment()
    assert picked is not None and picked["mount"] == newer


def test_the_kernels_count_builds_on_every_core(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`count-batches` as the kernel runs it counts with one worker per usable core.

    The kernel passes no `--workers`, so the command's default is what sizes
    the census to the card's VM: twelve processes on an A100's, two on a T4's.
    """
    from typer.testing import CliRunner

    import mlime.__main__ as cli
    import mlime.train.count as count
    from mlime.train.run import Slices, Vocabularies

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    argv = kernel.count_argv(tmp_path / "char_pinyin.tsv", tmp_path / "batch-counts.json", None)
    command = argv.index("mlime")
    assert argv[command + 1 : command + 3] == ["train", "count-batches"]
    assert "--workers" not in argv

    asked: dict[str, object] = {}

    class CountedError(Exception):
        pass

    def counting(*args: object, **kwargs: object) -> None:
        asked.update(kwargs)
        raise CountedError

    monkeypatch.setattr(count, "count_batches", counting)
    monkeypatch.setattr(Vocabularies, "load", classmethod(lambda cls, *_, **__: None))
    monkeypatch.setattr(cli, "route_a_slices", lambda *_: Slices(train=("a",), held_out=()))
    (tmp_path / "char_pinyin.tsv").touch()
    result = CliRunner().invoke(cli.app, [str(arg) for arg in argv[command + 1 :]])
    assert isinstance(result.exception, CountedError), result.output
    assert asked["workers"] == os.cpu_count()
    assert asked["world_size"] == 2


def test_a_ranking_stage_replays_its_search_from_graphs_when_stamped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the trainer has a search; the count shares the ranking switches and refuses it."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "RANKING", {"weight": 0.05})
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-v2-g4")
    monkeypatch.setattr(kernel, "SEARCH_GRAPHS", 128)
    segmenter = tmp_path / "ime-segment"
    count = kernel.count_argv(tmp_path / "char_pinyin.tsv", tmp_path / "counts.json", segmenter)
    assert "--ranking" in count
    assert "--search-graphs" not in count
    train = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=12288,
        segmenter=segmenter,
    )
    graphs = train.index("--search-graphs")
    assert train[graphs + 1] == "128"


def test_the_segmenter_is_found_in_the_directory_named_after_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Colab driver mounts `ime-segment` at `<inputs>/ime-segment/ime-segment`."""
    kernel = load_kernel(monkeypatch, tmp_path / "input", segment=0)
    mount = tmp_path / "input" / "ime-segment"
    mount.mkdir(parents=True)
    (mount / "ime-segment").write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(kernel, "WORKING", tmp_path / "working")
    staged = kernel.stage_segmenter()
    assert staged == tmp_path / "working" / "bin" / "ime-segment"
    assert staged.read_bytes() == b"#!/bin/sh\n"


def test_the_window_start_reaches_the_trainer_from_the_stamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`mlime e2e stamp --profile-start` lands in the kernel, its argv, and the trainer's config."""
    from typer.testing import CliRunner

    import mlime.train.e2e
    from mlime.__main__ import app
    from mlime.train.loop import TrainingConfig

    out = tmp_path / "kernel"
    argv = ["e2e", "stamp", "mlime-e2e-v2-g4-trace", "--out", str(out)]
    argv += ["--profile-steps", "30", "--profile-start", "400", "--trace-steps", "3"]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert "  PROFILE_START = 400" in result.output

    spec = importlib.util.spec_from_file_location("stamped_kernel", out / "kernel.py")
    assert spec is not None and spec.loader is not None
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    assert (kernel.PROFILE_STEPS, kernel.PROFILE_START, kernel.TRACE_STEPS) == (30, 400, 3)
    monkeypatch.setattr(kernel, "TRAIN_SHARDS", ("news-00000.parquet",))
    command = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=None,
        start=None,
        resume=None,
        token_budget=12288,
        profile_steps=kernel.PROFILE_STEPS,
        profile_start=kernel.PROFILE_START,
        trace_steps=kernel.TRACE_STEPS,
    )

    seen: list[TrainingConfig] = []

    class ReachedError(Exception):
        """The trainer was called; the test has what it came for."""

    def trainer(*args: object, **_: object) -> None:
        training = args[2]
        assert isinstance(training, TrainingConfig)
        seen.append(training)
        raise ReachedError

    monkeypatch.setattr(mlime.train.e2e, "e2e", trainer)
    mlime_at = command.index("mlime")
    result = CliRunner().invoke(app, [str(arg) for arg in command[mlime_at + 1 :]])
    assert isinstance(result.exception, ReachedError), result.output
    (training,) = seen
    assert (training.profile_steps, training.profile_start, training.trace_steps) == (30, 400, 3)


def test_a_key_stage_passes_its_front_to_the_count_and_the_trainer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The count and the trainer see the same key examples; the shape goes to training only.

    Both commands parse the argv the kernel builds, and the count builds its
    examples with the key front's settings and the typo switch, so the census
    is the run's own.
    """
    import typer
    from typer.core import TyperGroup
    from typer.testing import CliRunner

    import mlime.__main__ as cli
    import mlime.train.count as count
    from mlime.train.keys import KeyFrontConfig
    from mlime.train.run import Slices, Vocabularies

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-v2-rank-g4")
    monkeypatch.setattr(
        kernel,
        "KEYS",
        {"layers": 3, "distill_weight": 0.5, "frame_weight": 0.25, "correct_syllables": False},
    )
    monkeypatch.setattr(kernel, "KEY_WARM_UP", True)
    monkeypatch.setattr(kernel, "TRAIN_FILL_TOWER", {"cross_attention": True})
    monkeypatch.setattr(kernel, "TYPOS", True)
    assert kernel.stage()["keys"] == {
        "layers": 3,
        "distill_weight": 0.5,
        "frame_weight": 0.25,
        "correct_syllables": False,
    }

    train_argv = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=12288,
        trace_steps=0,
        segmenter=None,
    )
    command = train_argv.index("mlime")
    tail = [str(arg) for arg in train_argv[command + 3 :]]
    assert kernel.stage()["train_fill_tower"] == {"cross_attention": True}
    for switch in (
        "--keys",
        "--no-correct-syllables",
        "--key-warm-up",
        "--train-fill-tower",
        "--train-cross-attention",
        "--typos",
    ):
        assert switch in tail, switch
    assert tail[tail.index("--key-front-layers") + 1] == "3"
    assert tail[tail.index("--distill-weight") + 1] == "0.5"
    assert tail[tail.index("--frame-weight") + 1] == "0.25"
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)
    train.commands["e2e"].make_context("e2e", tail)

    count_argv = kernel.count_argv(tmp_path / "char_pinyin.tsv", tmp_path / "counts.json", None)
    for switch in (
        "--key-front-layers",
        "--key-warm-up",
        "--train-fill-tower",
        "--train-cross-attention",
    ):
        assert switch not in count_argv, switch
    asked: dict[str, object] = {}

    class CountedError(Exception):
        pass

    def counting(*args: object, **kwargs: object) -> None:
        asked.update(kwargs)
        raise CountedError

    monkeypatch.setattr(count, "count_batches", counting)
    monkeypatch.setattr(Vocabularies, "load", classmethod(lambda cls, *_, **__: None))
    monkeypatch.setattr(cli, "route_a_slices", lambda *_: Slices(train=("a",), held_out=()))
    (tmp_path / "char_pinyin.tsv").touch()
    command = count_argv.index("mlime")
    result = CliRunner().invoke(cli.app, [str(arg) for arg in count_argv[command + 1 :]])
    assert isinstance(result.exception, CountedError), result.output
    keys = asked["keys"]
    assert isinstance(keys, KeyFrontConfig)
    assert keys.sampling() == KeyFrontConfig(correct_syllables=False).sampling()
    augmentation = asked["augmentation"]
    assert getattr(augmentation, "typos", None) is True


def test_the_unit_initials_reach_the_count_and_the_trainer_from_the_assets_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The lexicon is a file beside char_pinyin.tsv; both commands parse the switches."""
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-final")
    char_table = tmp_path / "char_pinyin.tsv"
    assert kernel.UNIT_INITIALS == 0.0 and kernel.UNIT_LEXICON is None
    for build in (
        lambda: kernel.count_argv(char_table, tmp_path / "counts.json", None),
        lambda: kernel.train_argv(
            char_table,
            tmp_path / "run",
            max_steps=100,
            wall_budget=3600,
            start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
            resume=None,
            token_budget=12288,
        ),
    ):
        assert "--unit-initials" not in build()
    monkeypatch.setattr(kernel, "UNIT_INITIALS", 0.5)
    monkeypatch.setattr(kernel, "UNIT_LEXICON", "unit-entries.tsv")
    assert kernel.stage()["unit_initials"] == 0.5
    assert kernel.stage()["unit_lexicon"] == "unit-entries.tsv"
    assert kernel.stage_of({}) == {
        **kernel.stage_of({}),
        "unit_initials": 0.0,
        "unit_lexicon": None,
        "typos": False,
    }
    with pytest.raises(FileNotFoundError, match=r"unit-entries\.tsv"):
        kernel.count_argv(char_table, tmp_path / "counts.json", None)
    (tmp_path / "unit-entries.tsv").write_text("一帆风顺\tidiom\n", encoding="utf-8")
    count_argv = kernel.count_argv(char_table, tmp_path / "counts.json", None)
    train_argv = kernel.train_argv(
        char_table,
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=12288,
    )
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)
    for name, argv in (("count-batches", count_argv), ("e2e", train_argv)):
        tail = [str(arg) for arg in argv[argv.index("mlime") + 3 :]]
        assert tail[tail.index("--unit-initials") + 1] == "0.5"
        assert tail[tail.index("--unit-lexicon") + 1] == str(tmp_path / "unit-entries.tsv")
        train.commands[name].make_context(name, tail)


def test_a_joint_key_stage_passes_its_transition_weight_and_no_warm_up_weight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S2 (#257): the trainer gets the transition weight and none of S1's switches, and parses."""
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-keys-s1-frame3-a100")
    keys = {"layers": 2, "transition_weight": 0.5, "correct_syllables": True}
    monkeypatch.setattr(kernel, "KEYS", keys)
    assert kernel.stage()["keys"] == keys
    assert kernel.stage()["key_warm_up"] is False
    train_argv = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=12288,
        trace_steps=0,
        segmenter=None,
    )
    command = train_argv.index("mlime")
    tail = [str(arg) for arg in train_argv[command + 3 :]]
    assert tail[tail.index("--transition-weight") + 1] == "0.5"
    for switch in ("--distill-weight", "--frame-weight", "--key-warm-up", "--train-fill-tower"):
        assert switch not in tail, switch
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)
    train.commands["e2e"].make_context("e2e", tail)


def test_a_key_stage_needs_the_run_it_warms_up_over(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(
        kernel,
        "KEYS",
        {"layers": 2, "distill_weight": 1.0, "frame_weight": 0.0, "correct_syllables": True},
    )
    with pytest.raises(RuntimeError, match="stamp INIT_FROM"):
        kernel.main()
    monkeypatch.setattr(kernel, "KEYS", None)
    monkeypatch.setattr(kernel, "KEY_WARM_UP", True)
    with pytest.raises(RuntimeError, match="stamp KEYS"):
        kernel.main()
    monkeypatch.setattr(kernel, "KEY_WARM_UP", False)
    monkeypatch.setattr(kernel, "TRAIN_FILL_TOWER", {"cross_attention": False})
    with pytest.raises(RuntimeError, match="stamp KEY_WARM_UP"):
        kernel.main()


def test_the_key_evaluation_is_an_eval_keys_command_with_or_without_test(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A finished S2 run's sweep (#257) parses as `mlime eval keys` in both phases."""
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    evaluation = group.commands["eval"]
    assert isinstance(evaluation, TyperGroup)
    for test in (False, True):
        for suffix, gammas in kernel.KEY_TWINS.items():
            argv = kernel.key_eval_argv(
                tmp_path / "checkpoint-final.pt",
                tmp_path / f"eval3{suffix}.jsonl",
                tmp_path / f"keys-eval3{suffix}-context-off",
                tmp_path / "report.txt",
                tmp_path / "char_pinyin.tsv",
                tmp_path / "ml-ime",
                False,
                gammas,
                test,
            )
            tail = argv[argv.index("keys") + 1 :]
            assert tail[tail.index("--typo-table") + 1].endswith("crates/ime-pinyin/data/typo.json")
            assert "--select-on-dev" in tail and "--no-context" in tail
            assert ("--selection-only" in tail) is not test
            betas = [float(tail[at + 1]) for at, item in enumerate(tail) if item == "--beta"]
            assert betas == [1.0, 2.0, 4.0, 8.0] == list(kernel.KEY_BETAS)
            swept = [float(tail[at + 1]) for at, item in enumerate(tail) if item == "--gamma"]
            assert swept == list(gammas)
            evaluation.commands["keys"].make_context("keys", tail)


def test_only_the_typo_twin_sweeps_gamma(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    assert kernel.KEY_TWINS == {
        "": (1.0,),
        "-abbreviated": (1.0,),
        "-mixed": (1.0,),
        "-typo": (0.5, 1.0, 2.0),
    }
    sections = kernel.key_sections(key_assets(tmp_path))
    assert [name for name, *_ in sections] == [
        f"eval3{suffix}-context-{side}"
        for suffix in ("-typo", "", "-abbreviated", "-mixed")
        for side in ("on", "off")
    ], "the sweeps with the most grid points are handed out first"
    assert {name: gammas for name, _, _, gammas, _ in sections}["eval3-typo-context-on"] == (
        0.5,
        1.0,
        2.0,
    )
    assert all(gammas == (1.0,) for name, _, _, gammas, _ in sections if "typo" not in name)
    assert all(eval_set.name.startswith("eval3") for _, eval_set, _, _, _ in sections)
    assert all(priors == (0.0,) for *_, priors in sections), "no arcs lexicon, no prior"


def test_key_arcs_sweep_the_prior_on_the_twins_that_type_initials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With KEY_ARCS stamped (#282) only the abbreviated and mixed twins read it (#282)."""
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    assert kernel.KEY_ARCS is None and kernel.KEY_PRIORS == (0.0, 4.0, 8.0, 12.0)
    assets = key_assets(tmp_path)
    monkeypatch.setattr(kernel, "KEY_ARCS", "knowledge.tsv")
    with pytest.raises(FileNotFoundError, match="no arcs lexicon"):
        kernel.key_sections(assets)
    (assets / "knowledge.tsv").write_text("一帆风顺\tidiom\n", encoding="utf-8")
    sections = kernel.key_sections(assets)
    priors = {name: swept for name, _, _, _, swept in sections}
    for side in ("on", "off"):
        assert priors[f"eval3-context-{side}"] == (0.0,)
        assert priors[f"eval3-typo-context-{side}"] == (0.0,)
        assert priors[f"eval3-abbreviated-context-{side}"] == kernel.KEY_PRIORS
        assert priors[f"eval3-mixed-context-{side}"] == kernel.KEY_PRIORS
    assert [name for name, *_ in sections] == [
        f"eval3{suffix}-context-{side}"
        for suffix in ("-abbreviated", "-mixed", "-typo", "")
        for side in ("on", "off")
    ], "four priors on one gamma outrank three gammas on one prior"

    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    evaluation = group.commands["eval"]
    assert isinstance(evaluation, TyperGroup)
    for name, eval_set, context, gammas, swept in sections:
        argv = kernel.key_eval_argv(
            tmp_path / "checkpoint-final.pt",
            eval_set,
            tmp_path / f"keys-{name}",
            tmp_path / "report.txt",
            assets / "char_pinyin.tsv",
            tmp_path / "ml-ime",
            context,
            gammas,
            False,
            swept,
        )
        tail = argv[argv.index("keys") + 1 :]
        if swept == (0.0,):
            assert "--arcs" not in tail and "--arc-prior" not in tail
        else:
            assert tail[tail.index("--arcs") + 1] == str(assets / "knowledge.tsv")
            given = [float(tail[at + 1]) for at, item in enumerate(tail) if item == "--arc-prior"]
            assert given == list(kernel.KEY_PRIORS)
        evaluation.commands["keys"].make_context("keys", tail)

    # A prior with no lexicon stamped is a stamping mistake, not a quiet no-op.
    monkeypatch.setattr(kernel, "KEY_ARCS", None)
    with pytest.raises(RuntimeError, match="stamp KEY_ARCS"):
        kernel.key_eval_argv(
            tmp_path / "c.pt",
            tmp_path / "e.jsonl",
            tmp_path / "d",
            tmp_path / "r.txt",
            assets / "char_pinyin.tsv",
            tmp_path / "ml-ime",
            True,
            (1.0,),
            False,
            (4.0,),
        )

    # The arcs lexicon is read by the key evaluation, which needs the key front.
    monkeypatch.setattr(kernel, "KEY_ARCS", "knowledge.tsv")
    monkeypatch.setattr(kernel, "KEYS", None)
    with pytest.raises(RuntimeError, match="stamp KEYS"):
        kernel.main()


def key_assets(tmp_path: Path) -> Path:
    assets = tmp_path / "inputs" / "assets"
    assets.mkdir(parents=True)
    for suffix in ("", "-abbreviated", "-mixed", "-typo"):
        (assets / f"eval3{suffix}.jsonl").write_text("{}\n")
    return assets


def stub_key_runs(
    monkeypatch: pytest.MonkeyPatch, kernel: ModuleType, estimate: float | None
) -> list[list[str]]:
    """Stand in for `mlime eval keys`: write each section's selection, record the argv."""
    calls: list[list[str]] = []

    def run(argv: list[str], env: dict[str, str], log: str) -> tuple[int, float]:
        calls.append([str(item) for item in argv])
        directory = Path(argv[argv.index("--dump-dir") + 1])
        directory.mkdir(parents=True, exist_ok=True)
        point = {"beta": 1.0, "gamma": 0.5, "combination": "sum"}
        for slice_ in ("dev", "test"):
            if slice_ == "dev" or "--selection-only" not in argv:
                (directory / f"{slice_}-beta1-gamma0.5-sum.jsonl").write_text(
                    f'{{"record": 1, "slice": "{slice_}"}}\n'
                )
        # A grid point that is not the chosen one is never published.
        (directory / "dev-beta8-gamma0.5-sum.jsonl").write_text('{"record": 2}\n')
        (directory / "selection.json").write_text(
            json.dumps(
                {
                    "grid": [{**point, "records": 500, "top1_hits": 300, "topk_hits": 400}],
                    "chosen": point,
                    "dev_records": 500,
                    "test_records": 5000,
                    "test_seconds_estimate": estimate,
                }
            )
        )
        return 0, 12.0

    monkeypatch.setattr(kernel, "run", run)
    monkeypatch.setattr(kernel, "gpu_count", lambda: 2)
    return calls


def test_the_key_test_slices_run_only_when_the_dev_rate_says_they_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path / "inputs", segment=0)
    monkeypatch.setattr(kernel, "WORKING", tmp_path / "working")
    (tmp_path / "working").mkdir()
    assets = key_assets(tmp_path)
    started = kernel.time.monotonic()

    calls = stub_key_runs(monkeypatch, kernel, estimate=4000.0)
    monkeypatch.setattr(kernel, "SESSION_SECONDS", kernel.RESERVE_SECONDS + 10_000)
    outcome = kernel.evaluate_keys(
        "final.pt", assets, assets / "char_pinyin.tsv", tmp_path, {}, started
    )
    # Eight sections of 4000s over two GPUs need 16000s; 10000s are left.
    assert outcome["test"] == "deferred" and "16000s" in outcome["reason"]
    assert "the 8 test sections" in outcome["reason"]
    assert len(calls) == 8 and all("--selection-only" in argv for argv in calls)
    assert set(outcome["sections"]) == {
        f"eval3{suffix}-context-{side}"
        for suffix in ("", "-abbreviated", "-mixed", "-typo")
        for side in ("on", "off")
    }
    # A deferred test publishes the selection and the dev decode at the choice only.
    published = sorted(path.name for path in (tmp_path / "working").glob("e2e-keys-*"))
    assert published == sorted(
        f"e2e-keys-{name}-{part}"
        for name in outcome["sections"]
        for part in ("selection.json", "dev.jsonl.gz")
    )
    section = outcome["sections"]["eval3-mixed-context-off"]
    assert section["chosen"] == {"beta": 1.0, "gamma": 0.5, "combination": "sum"}
    assert section["dev"] == {"records": 500, "top1_hits": 300, "topk_hits": 400}

    calls = stub_key_runs(monkeypatch, kernel, estimate=1000.0)
    outcome = kernel.evaluate_keys(
        "final.pt", assets, assets / "char_pinyin.tsv", tmp_path, {}, started
    )
    assert outcome["test"] == "decoded" and outcome["test_seconds_estimate"] == 4000.0
    assert len(calls) == 16
    assert sum("--selection-only" in argv for argv in calls) == 8
    assert all("test_seconds" in entry for entry in outcome["sections"].values())
    # Each section leaves its chosen point's dev and test dumps, gzipped, and no other point's.
    working = tmp_path / "working"
    for name in outcome["sections"]:
        for slice_ in ("dev", "test"):
            with gzip.open(working / f"e2e-keys-{name}-{slice_}.jsonl.gz", "rt") as dump:
                assert json.loads(dump.read()) == {"record": 1, "slice": slice_}
        assert (working / f"e2e-keys-{name}-selection.json").is_file()
    assert len(list(working.glob("e2e-keys-*"))) == 24

    stub_key_runs(monkeypatch, kernel, estimate=None)
    outcome = kernel.evaluate_keys(
        "final.pt", assets, assets / "char_pinyin.tsv", tmp_path, {}, started
    )
    assert outcome["test"] == "deferred" and "nothing to measure" in outcome["reason"]


def test_a_key_section_continues_from_a_mounted_earlier_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path / "inputs", segment=1)
    monkeypatch.setattr(kernel, "WORKING", tmp_path / "working")
    (tmp_path / "working").mkdir()
    mounted = tmp_path / "inputs" / "mlime-e2e-keys-s2" / "keys-eval3-context-on"
    mounted.mkdir(parents=True)
    (mounted / "dev-beta1-gamma1-sum.jsonl").write_text('{"record": 3}\n')
    kernel.seed_key_section("eval3-context-on")
    copied = tmp_path / "working" / "keys-eval3-context-on" / "dev-beta1-gamma1-sum.jsonl"
    assert copied.read_text() == '{"record": 3}\n'
    # Its own progress is never overwritten by a mount.
    copied.write_text("")
    kernel.seed_key_section("eval3-context-on")
    assert copied.read_text() == ""
    kernel.seed_key_section("eval3-mixed-context-off")
    assert not (tmp_path / "working" / "keys-eval3-mixed-context-off").exists()
    assert kernel.schedule_seconds([5.0, 4.0, 3.0, 3.0], 2) == 8.0


def mount(root: Path, name: str, shards: dict[str, str]) -> Path:
    """A mounted shard repo whose parquet files carry the given column."""
    import polars as pl

    directory = root / name
    directory.mkdir(parents=True)
    for shard, column in shards.items():
        pl.DataFrame({"id": ["a"], column: ["x"]}).write_parquet(directory / shard)
    return directory


def test_enrichment_shards_are_staged_only_when_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default shard list is whatever is staged, so unnamed enrichment shards are not."""
    inputs = tmp_path / "inputs"
    mount(inputs, "mlime-run3-v1-samples", {"dialogue-00000.parquet": "text"})
    mount(
        inputs, "mlime-enrich-samples", {"lift-00000.parquet": "text", "lift-00001.parquet": "text"}
    )
    mount(
        inputs,
        "mlime-enrich-labels",
        {"lift-00000.parquet": "syllables", "lift-00001.parquet": "syllables"},
    )
    kernel = load_kernel(monkeypatch, inputs, segment=0)
    monkeypatch.setattr(kernel, "DATA", tmp_path / "data")
    kernel.stage_data({"samples": (inputs / "mlime-run3-v1-samples",)})
    (tmp_path / "data" / "labels").mkdir()

    assert kernel.enrichment_shards(None) == []
    assert kernel.enrichment_shards(["dialogue-00000.parquet"]) == []
    kernel.stage_enrichment(kernel.enrichment_shards(None))
    assert not list((tmp_path / "data").rglob("lift-*"))

    # The default list, as `Slices.all_but` forms it, is every staged sample shard.
    from mlime.train.run import Slices

    default = Slices.all_but(tmp_path / "data" / "samples", ())
    assert not any(name.startswith("lift-") for name in default.train)

    named = kernel.enrichment_shards(["dialogue-00000.parquet", "lift-00001.parquet"])
    assert named == ["lift-00001.parquet"]
    kernel.stage_enrichment(named)
    staged = {p.name for p in (tmp_path / "data" / "samples").iterdir()}
    assert staged == {"dialogue-00000.parquet", "lift-00001.parquet"}
    assert [p.name for p in (tmp_path / "data" / "labels").iterdir()] == ["lift-00001.parquet"]


def test_a_named_enrichment_shard_the_mount_lacks_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs"
    mount(inputs, "mlime-enrich-samples", {"lift-00000.parquet": "text"})
    mount(inputs, "mlime-enrich-labels", {"lift-00000.parquet": "syllables"})
    kernel = load_kernel(monkeypatch, inputs, segment=0)
    monkeypatch.setattr(kernel, "DATA", tmp_path / "data")
    for kind in ("samples", "labels"):
        (tmp_path / "data" / kind).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="lift-00007"):
        kernel.stage_enrichment(["lift-00007.parquet"])


def test_a_key_ranking_stage_passes_its_term_to_the_count_and_the_trainer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S4 (#278): both the count and the trainer get ``--key-rank-*`` and parse them."""
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-keys-s3-a100")
    monkeypatch.setattr(
        kernel,
        "KEYS",
        {"layers": 2, "transition_weight": 1.0, "correct_syllables": True},
    )
    ranking = {
        "beam": 8,
        "negatives": 6,
        "other_lengths": 1,
        "weight": 0.05,
        "beta": 2.0,
        "gamma": 1.0,
        "objective": "rank",
    }
    monkeypatch.setattr(kernel, "KEY_RANKING", ranking)
    monkeypatch.setattr(kernel, "SEARCH_GRAPHS", 128)
    assert kernel.stage()["key_ranking"] == ranking
    assert kernel.stage_of({"keys": kernel.KEYS})["key_ranking"] is None
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)

    counted = kernel.count_argv(tmp_path / "char_pinyin.tsv", tmp_path / "counts.json", None, None)
    train_argv = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=36864,
        trace_steps=0,
        segmenter=None,
    )
    for name, argv in (("count-batches", counted), ("e2e", train_argv)):
        tail = [str(arg) for arg in argv[argv.index("mlime") + 3 :]]
        assert "--key-ranking" in tail, name
        assert tail[tail.index("--key-rank-negatives") + 1] == "6"
        assert tail[tail.index("--key-rank-objective") + 1] == "rank"
        train.commands[name].make_context(name, tail)

    # The term follows the joint stage.
    monkeypatch.setattr(kernel, "KEY_WARM_UP", True)
    with pytest.raises(RuntimeError, match="follows the joint stage"):
        kernel.main()


def test_the_key_evaluation_decodes_the_sum_combination_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    argv = kernel.key_eval_argv(
        tmp_path / "checkpoint-final.pt",
        tmp_path / "eval3.jsonl",
        tmp_path / "keys-eval3-context-on",
        tmp_path / "report.txt",
        tmp_path / "char_pinyin.tsv",
        tmp_path / "ml-ime",
        True,
        (1.0,),
        False,
    )
    assert "--sum" in argv and "--viterbi" not in argv


def test_training_budget_rates_the_leg_on_stepping_seconds_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Startup, stream skips and checkpoint writes in train_seconds do not skew the rate (#271)."""
    kernel = load_kernel(monkeypatch, tmp_path, segment=1)
    monkeypatch.setattr(kernel, "SESSION_SECONDS", 15_000)
    monkeypatch.setattr(kernel, "RESERVE_SECONDS", 2_000)
    monkeypatch.setattr(kernel, "SCORING_RESERVE_SECONDS", 3_000)
    # Budget before reserve check is 15000 - 2000 - 1000 = 12000s.
    # Suppose 10,000 steps took 5,000s of stepping (2 steps/s), plus 3,000s of legacy skip
    # (train_seconds = 8,000s). With 16,000 steps left (max_steps = 26,000):
    # - Under train_seconds (1.25 steps/s), predicted = 12,800s > 12,000s (no cut), OR with
    #   14,000 steps left (max_steps = 24,000): train_seconds predicts 11,200s (falsely inside
    #   [9000, 12000), cutting 3,000s!), whereas true stepping rate (2.0 steps/s) predicts
    #   7,000s, leaving 5,000s >= 3,000s for scoring so the run finishes and scores in one leg!
    previous = {
        "summary": {
            "processes": 2,
            "first_step": 1,
            "last_step": 9990,
            "checkpoint_step": 10000,
            "train_seconds": 8000.0,
            "stepping_seconds": 5000.0,
        }
    }
    assert kernel.training_budget(1_000, 24_000, previous, processes=2) == 12_000

    # Conversely, when true stepping time (2.0 steps/s on 20,000 remaining steps = 10,000s)
    # lands inside [9000, 12000), the scoring reserve is held back so scoring is not starved.
    assert kernel.training_budget(1_000, 30_000, previous, processes=2) == 9_000

    # A legacy summary without stepping_seconds (or non-positive) keeps the plain session budget
    # rather than trusting a skip-polluted train_seconds.
    legacy = {
        "summary": {
            "processes": 2,
            "first_step": 33075,
            "last_step": 33075,
            "train_seconds": 3135.0,
        }
    }
    assert kernel.training_budget(1_000, 40_000, legacy, processes=2) == 12_000
    zero_stepping = {"summary": {**legacy["summary"], "stepping_seconds": 0.0}}
    assert kernel.training_budget(1_000, 40_000, zero_stepping, processes=2) == 12_000


def test_joint_stage_passes_decoder_prelude_and_score_eos_to_trainer_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import typer
    from typer.core import TyperGroup

    import mlime.__main__ as cli

    kernel = load_kernel(monkeypatch, tmp_path, segment=0)
    monkeypatch.setattr(kernel, "INIT_FROM", "mlime-e2e-keys-s1-frame3-a100")
    monkeypatch.setattr(
        kernel,
        "KEYS",
        {
            "layers": 2,
            "transition_weight": 1.0,
            "decoder_prelude": True,
            "score_eos": True,
            "correct_syllables": True,
        },
    )
    train_argv = kernel.train_argv(
        tmp_path / "char_pinyin.tsv",
        tmp_path / "run",
        max_steps=100,
        wall_budget=3600,
        start=kernel.start_argv(None, tmp_path / "checkpoint-final.pt"),
        resume=None,
        token_budget=12288,
    )
    count_argv = kernel.count_argv(tmp_path / "char_pinyin.tsv", tmp_path / "counts.json", None)
    tail = [str(arg) for arg in train_argv[train_argv.index("mlime") + 3 :]]
    assert "--decoder-prelude" in tail and "--score-eos" in tail
    assert "--decoder-prelude" not in count_argv and "--score-eos" not in count_argv
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    train = group.commands["train"]
    assert isinstance(train, TyperGroup)
    train.commands["e2e"].make_context("e2e", tail)
