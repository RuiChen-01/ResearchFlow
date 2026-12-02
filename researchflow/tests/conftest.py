"""Public unit fixtures stay independent of unpublished historical run archives."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def archived_sources():
    root = Path(__file__).resolve().parents[2]
    dataset = json.loads((root / "researchflow/evaluation/datasets/smoke.v1.json").read_text(encoding="utf-8"))
    missing = [source["path"] for source in dataset["sources"].values() if not (root / source["path"]).is_file()]
    if missing:
        pytest.skip("Requires unpublished historical evaluation archives; no synthetic substitution.")
