"""Tests for the 20-task evaluation suite definitions."""

from naviagent.config import Settings
from naviagent.eval.runner import evaluate_answer
from naviagent.eval.tasks import EVAL_TASKS, PUBLIC_WEB_TASKS


def test_eval_suite_has_20_unique_tasks():
    assert len(EVAL_TASKS) == 20
    ids = [t.id for t in EVAL_TASKS]
    assert len(set(ids)) == 20


def test_public_web_tasks_have_https_urls():
    assert len(PUBLIC_WEB_TASKS) >= 4
    ids = [t.id for t in PUBLIC_WEB_TASKS]
    assert len(set(ids)) == len(PUBLIC_WEB_TASKS)
    for task in PUBLIC_WEB_TASKS:
        assert task.start_path.startswith("https://")


def test_eval_start_paths_exist():
    practice_dir = Settings().practice_site_dir
    for task in EVAL_TASKS:
        assert (practice_dir / task.start_path).exists(), f"Missing {task.start_path} for {task.id}"


def test_evaluate_answer_case_insensitive():
    assert evaluate_answer("Cheapest is SpiceJet at Rs. 3890", ("spicejet", "3890"))
    assert evaluate_answer("Cheapest is IndiGo at Rs. 4,199", ("indigo", "4199"))
    assert not evaluate_answer("Cheapest is SpiceJet", ("spicejet", "3890"))
