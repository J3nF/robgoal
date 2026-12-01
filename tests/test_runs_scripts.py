"""Tests that the reconstructed launch scripts match their lab-book entries, without training."""

import importlib.util
import re
import shlex
from pathlib import Path
from types import ModuleType

import pytest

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
    entries = _entries()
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
    models = 4

    planned = [len(module.GRID) * seeds, *[seeds] * module.BISECTION_STEPS]
    planned += [models * seeds] * (2 * len(module.WIDTHS))

    assert len(planned) == 14
    assert sum(planned) == 210  # the figure in the script's docstring
    assert all(0.0 < decay < 1.0 for decay in module.GRID)
    assert module.EXAMPLES_PER_EPOCH == "6000"
    assert "full_pass" not in NEW_DRIVER.read_text().split('"""')[2]
    assert "0.0, 0.25" not in NEW_DRIVER.read_text()  # no frozen copy of the old grid


def test_new_driver_is_not_in_the_lab_book_yet() -> None:
    assert not any("open_interval" in entry for entry in _entries())
