"""Tests that the reconstructed launch scripts match their lab-book entries, without training."""

import importlib.util
import json
import random
import re
import shlex
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

from runs import recorded
from runs.recorded import REPO, count_planned_runs

RUNS = REPO / "src" / "runs"
LAB_BOOK = REPO / "docs" / "lab-book.md"
DRIVER = RUNS / "2026-11-24-single_class_learning-all_launches.py"
NEW_DRIVER = RUNS / "undated-leakage_open_interval-grid.py"
RECONSTRUCTIONS = sorted(p for p in RUNS.glob("20*.py") if p != DRIVER)
PINNED = ["--examples-per-epoch", "full_pass"]


def _load(path: Path) -> ModuleType:
    """Imports a script by path, since file names that start with a date cannot be imported."""
    spec = importlib.util.spec_from_file_location(f"runs_{path.stem.replace('-', '_')}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entries() -> dict[str, str]:
    """Lab-book entries by launch id."""
    parts = re.split(r"(?m)^## ", LAB_BOOK.read_text())[1:]
    return {part.split("\n", 1)[0].strip(): part for part in parts}


def _launch_id(path: Path) -> str:
    match = re.search(r"lab-book entry `([^`]+)`", _load(path).__doc__ or "")
    assert match is not None, f"{path.name} names no lab-book entry"
    return match.group(1)


def test_there_is_one_script_for_each_launch_entry_but_legacy_import_and_the_aborted_one() -> None:
    entries = {k: v for k, v in _entries().items() if not k.startswith("2026-12")}
    covered = {_launch_id(path) for path in RECONSTRUCTIONS}
    driver_ids = {
        e for e in entries if e.startswith("2026-11-24") and e != "2026-11-24-18-18_e0da58e"
    }

    assert len(RECONSTRUCTIONS) == 10
    assert covered | driver_ids | {"legacy-import", "2026-11-24-18-18_e0da58e"} == set(entries)
    assert len(driver_ids) == 14


@pytest.mark.parametrize("path", RECONSTRUCTIONS, ids=lambda p: p.stem)
def test_script_reproduces_the_recorded_command_and_run_count(path: Path) -> None:
    module = _load(path)  # loading runs nothing
    entry = _entries()[_launch_id(path)]
    recorded = shlex.split(re.search(r"```sh\n(.*?)\n```", entry, re.DOTALL).group(1))  # ty: ignore[unresolved-attribute]
    planned = int(re.search(r"\*\*Planned runs:\*\* (\d+)", entry).group(1))  # ty: ignore[unresolved-attribute]

    assert recorded[:2] == ["python", "src/run_experiments.py"]
    argv = list(module.ARGV)
    pin = argv.index("--examples-per-epoch")
    assert argv[pin : pin + 2] == PINNED
    del argv[pin : pin + 2]
    if "--seeds" in argv:  # the recorded launch drew its seeds; the script pins the stored ones
        at = argv.index("--seeds")
        del argv[at : at + 6]
    assert argv == recorded[2:]
    assert module.PLANNED_RUNS == planned
    assert count_planned_runs(module.ARGV) == planned
    assert "reconstruction" in (module.__doc__ or "")
    assert "seeds" in (module.__doc__ or "")


def test_driver_counts_its_launches_by_construction() -> None:
    module = _load(DRIVER)
    entries = _entries()
    ids = [e for e in entries if e.startswith("2026-11-24") and e != "2026-11-24-18-18_e0da58e"]
    planned = [int(re.search(r"\*\*Planned runs:\*\* (\d+)", entries[e]).group(1)) for e in ids]  # ty: ignore[unresolved-attribute]
    seeds = len(module.SEEDS)
    models = 4  # unrolled ai2, leaky ai2, FCNN control, CNN control (relu_sigmoid only)

    grid = [len(module.GRID) * seeds]
    bisection = [seeds] * module.BISECTION_STEPS
    main = [models * seeds] * (2 * len(module.WIDTHS))

    assert module.GRID == (0.0, 0.25, 0.5, 0.75, 0.99)  # frozen
    assert len(ids) == 14
    assert planned == grid + bisection + main


def test_driver_pins_the_legacy_epoch_rule() -> None:
    assert '"--examples-per-epoch",\n        "full_pass"' in DRIVER.read_text()


def test_new_driver_counts_its_launches_by_construction_and_stays_in_the_open_interval() -> None:
    module = _load(NEW_DRIVER)
    seeds = len(module.SEEDS)

    planned = [len(module.GRID) * seeds, *[seeds] * module.BISECTION_STEPS]

    assert len(planned) == 6
    assert sum(planned) == 50  # runs per width, the figure in the script's docstring
    assert all(0.0 < decay < 1.0 for decay in module.GRID)
    assert module.EXAMPLES_PER_EPOCH == "6000"
    assert module.DEFAULT_WIDTHS == (7, 8, 9, 10, 11, 12)
    assert "full_pass" not in NEW_DRIVER.read_text().split('"""')[2]
    assert "0.0, 0.25" not in NEW_DRIVER.read_text()  # no frozen copy of the old grid


def test_december_launches_are_the_45_cumulative_launches_of_the_two_new_drivers() -> None:
    entries = {k: v for k, v in _entries().items() if k.startswith("2026-12")}
    main = [e for e in entries.values() if "Robustness check, W=" in e]
    scans = [e for e in entries.values() if "Leakage search at W=" in e]

    assert len(entries) == len(main) + len(scans) == 9 + 6 * 6
    for entry in entries.values():
        assert "**Protocol:** cumulative" in entry
        assert "**MLflow:** on" in entry
        assert "**Workers:** 16" in entry
        assert "single_class" not in entry
    assert all("**Examples per epoch:** full_pass" in e for e in main)
    assert all("**Examples per epoch:** 6000" in e for e in scans)
    assert all("5 are reused from the 2026-11-24 launches" in e for e in main)


def test_new_driver_has_no_main_comparison_and_no_single_class_protocol() -> None:
    text = NEW_DRIVER.read_text()

    launches = text.split("def main")[1]
    assert "single_class" not in launches
    assert 'f"main_' not in launches  # the keys of the removed main-comparison launches
    assert '"--protocol",\n        "cumulative"' in text
    assert "--no-mlflow" not in text


def test_new_driver_keys_and_summaries_differ_between_widths() -> None:
    module = _load(NEW_DRIVER)

    keys = {module.get_state_key(step, w) for step in ("grid", "bisect1") for w in (7, 12)}

    assert len(keys) == 4
    assert module.get_summary_path(7) != module.get_summary_path(12)


@pytest.fixture
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The new driver with the repository root moved to `tmp_path`, without sleeping."""
    module = _load(NEW_DRIVER)
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(recorded, "REPO", tmp_path)
    monkeypatch.setattr(module, "STATE", tmp_path / "results" / "state.json")
    monkeypatch.setattr(recorded.time, "sleep", lambda _seconds: None)
    return module


def _fake_launch(tmp_path: Path, monkeypatch, files: int, code: int) -> list:
    """Replaces `subprocess.run` by one that makes a launch directory with `files` run files."""
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        directory = tmp_path / "results" / f"launch{len(commands)}"
        directory.mkdir()
        for k in range(files):
            (directory / f"run{k}.h5").write_bytes(b"")
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(recorded.subprocess, "run", run)
    return commands


def _launch_one(driver: ModuleType, state: dict, planned: int = 5) -> Path:
    return driver._launch(state, "grid_w7", ["--width", "7"], planned=planned, goal="g", method="m")


def test_launch_command_is_cumulative_with_mlflow_and_split_seeds(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = _fake_launch(tmp_path, monkeypatch, files=5, code=0)

    _launch_one(driver, {})

    [command] = commands
    assert command[command.index("--protocol") + 1] == "cumulative"
    assert "--no-mlflow" not in command
    assert "--split-seeds" in command
    assert command[command.index("--workers") + 1] == driver.WORKERS
    assert command[:3] == ["uv", "run", "--extra"]


def test_launch_with_failed_exit_but_all_run_files_is_accepted_as_an_mlflow_failure(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_launch(tmp_path, monkeypatch, files=5, code=1)
    state: dict[str, str] = {}

    directory = _launch_one(driver, state)

    assert directory == tmp_path / "results" / "launch1"
    assert state == {"grid_w7": "launch1"}


def test_launch_with_failed_exit_and_missing_run_files_stops_the_script(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_launch(tmp_path, monkeypatch, files=4, code=1)
    state: dict[str, str] = {}

    with pytest.raises(SystemExit, match="4 of 5 run files"):
        _launch_one(driver, state)

    assert state == {}


def test_launch_that_creates_no_directory_stops_the_script(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        recorded.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 1),
    )

    with pytest.raises(SystemExit, match="0 new launch"):
        _launch_one(driver, {})


def test_finished_launch_is_skipped_by_its_width_key(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = _fake_launch(tmp_path, monkeypatch, files=5, code=0)
    (tmp_path / "results" / "old").mkdir()

    directory = _launch_one(driver, {"grid_w7": "old"})

    assert directory == tmp_path / "results" / "old"
    assert commands == []


MAIN_DRIVER = RUNS / "undated-robustness_widths-main.py"


def test_main_driver_plans_thirty_runs_per_width_and_270_in_total() -> None:
    module = _load(MAIN_DRIVER)

    planned = [count_planned_runs(module.build_argv(width, "16")) for width in module.WIDTHS]

    assert module.WIDTHS == tuple(range(4, 13))
    assert planned == [30] * 9
    assert sum(planned) == 270  # the figure in the script's docstring


def test_main_driver_uses_the_width_8_configuration_without_single_class_or_cnn() -> None:
    module = _load(MAIN_DRIVER)
    argv = module.build_argv(8, "16")

    def value(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert value("--protocol") == "cumulative"
    assert value("--leaky-decays") == "0.99"
    assert value("--examples-per-epoch") == "full_pass"
    assert value("--workers") == "16"
    assert argv[argv.index("--models") + 1 : argv.index("--models") + 4] == [
        "fcnn",
        "unrolled",
        "leaky",
    ]
    assert "cnn" not in argv[argv.index("--models") + 1 : argv.index("--schemes")]
    assert "--no-mlflow" not in argv
    assert "--split-seeds" in argv
    assert "single_class" not in MAIN_DRIVER.read_text()


def test_main_driver_seeds_are_ten_distinct_and_the_new_ones_come_from_the_documented_draw() -> (
    None
):
    module = _load(MAIN_DRIVER)
    rng = random.Random(20261202)

    assert len(set(module.SEEDS)) == 10
    assert tuple(str(s) for s in module.OLD_SEEDS) == _load(NEW_DRIVER).SEEDS
    assert module.NEW_SEEDS == tuple(rng.randrange(2**31) for _ in range(5))
    code_changes = module.build_argv(4)[-1]
    assert "reused" in code_changes
    assert all(str(seed) in code_changes for seed in module.SEEDS)


def test_a_rerun_with_skip_done_off_redoes_the_launch_and_keeps_the_other_states(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = _fake_launch(tmp_path, monkeypatch, files=5, code=0)
    monkeypatch.setenv("SKIP_DONE", "0")
    (tmp_path / "results" / "old").mkdir()
    state = {"grid_w7": "old", "grid_w8": "kept"}

    _launch_one(driver, state)

    assert len(commands) == 1
    assert state == {"grid_w7": "launch1", "grid_w8": "kept"}
    saved = json.loads((tmp_path / "results" / "state.json").read_text())
    assert saved == state


def test_load_state_reads_the_file_whatever_skip_done_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    path.write_text('{"a": "b"}')
    monkeypatch.setenv("SKIP_DONE", "0")

    assert recorded.load_state(path) == {"a": "b"}
    assert recorded.load_state(tmp_path / "missing.json") == {}


def test_launch_with_exit_zero_but_missing_run_files_stops_the_script(
    driver: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_launch(tmp_path, monkeypatch, files=3, code=0)
    state: dict[str, str] = {}

    with pytest.raises(SystemExit, match="3 of 5 run files"):
        _launch_one(driver, state)

    assert state == {}
