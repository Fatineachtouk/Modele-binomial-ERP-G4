"""Tests S5 (Yassine) : Gantt realise et brouillon de la section Resultats."""
import os

import pytest

from src.gantt import STATUS_COLORS, TASKS, tasks_dataframe
from src.make_results import build_markdown
from src.ml import METRICS_PATH


def test_every_task_has_consistent_weeks_and_status():
    for name, _, resp, dp, fp, dr, fr, status in TASKS:
        assert 1 <= dp <= fp <= 7, name
        assert 1 <= dr <= fr <= 7, name
        assert status in STATUS_COLORS, name
        assert resp.strip(), name


def test_milestones_tasks_are_present():
    names = " ".join(t[0] for t in TASKS).lower()
    assert "soutenance" in names and "rapport" in names


def test_tasks_dataframe_computes_real_duration():
    df = tasks_dataframe()
    assert len(df) == len(TASKS)
    assert (df["Duree reelle (semaines)"] >= 1).all()


@pytest.mark.skipif(not os.path.exists(METRICS_PATH), reason="metriques absentes")
def test_results_markdown_contains_the_main_sections():
    md = build_markdown()
    assert "Convergence" in md and "Deep Pricing" in md and "Gain de temps" in md
    assert "MLP" in md
