"""Reheating must raise the temperature, for both annealing optimisers."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

import optim.sa as sa_module
from optim import DBMOSAOptimiser, SimulatedAnnealingOptimiser
from optim.sa import _apply_schedule

SCHEDULES = ["Linear", "Geometric", "Logarithmic", "Very slow cooling"]


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("factor", [0.5, 1.5])
@pytest.mark.parametrize("step", [0, 1, 2, 3, 50])
def test_heat_raises_temperature(schedule, factor, step):
    assert _apply_schedule(100.0, factor, "Heat", schedule, step) > 100.0


def test_geometric_heat_reads_half_and_two_the_same():
    assert _apply_schedule(100.0, 0.5, "Heat", "Geometric", 1) == 200.0
    assert _apply_schedule(100.0, 2.0, "Heat", "Geometric", 1) == 200.0


def test_geometric_cooling_is_unchanged():
    assert _apply_schedule(100.0, 0.9, "Cool", "Geometric", 1) == pytest.approx(90.0)


@pytest.mark.parametrize("cls, objective", [
    (SimulatedAnnealingOptimiser, lambda x: x[0] ** 2),
    (DBMOSAOptimiser, lambda x: [x[0] ** 2, (x[0] - 2) ** 2]),
])
def test_default_reheating_rate_raises_temperature_in_a_run(
    monkeypatch, cls, objective
):
    heats = []

    def spy(T, factor, direction, schedule, step):
        new_T = _apply_schedule(T, factor, direction, schedule, step)
        if direction == "Heat":
            heats.append((T, new_T))
        return new_T

    monkeypatch.setattr(sa_module, "_apply_schedule", spy)
    cls(
        initial_temp=1e-3, cooling_rate=0.9, max_accepted=20, max_rejected=5,
        max_epochs=20, termination="epoch", seed=0,
    ).optimise(objective, bounds=[(-5.0, 5.0)])

    assert heats, "the run never reheated, so it tests nothing"
    assert all(after > before for before, after in heats)
