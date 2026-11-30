"""The 0.2.0 release notes name every breaking change and the new features (KinOpt parity)."""
import re
from pathlib import Path

NOTES = Path(__file__).resolve().parents[1] / "release-notes" / "v0.2.0.md"


def test_v0_2_0_notes_list_breaking_changes_new_features_and_results():
    text = NOTES.read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    breaking, new = sections.get("Breaking changes", ""), sections.get("New", "")
    for needle in ("protein row", "tf_protein_source", "legacy_first_site", "ms_alignment", "time_points",
                   "ms_time_points", "scipy-slsqp", "n_starts = 64", "jitter_scale = 0.10", "Source", "KKT",
                   "run_config.json", "tfopt.processing", "scripts/", "app/", "tfopt-app", "--config", "parse_args"):
        assert needle in breaking, needle
    for needle in ("tfopt.api", "tfopt-app", "run bundle", "tfopt bundle", "KKT", "prediction_transform",
                   "tfopt example", "PyArrow", "BSD-3-Clause"):
        assert needle.lower() in new.lower(), needle
    results = next(v for k, v in sections.items() if k.startswith("Results"))
    for needle in ("0.008672", "0.008838", "0.5546", "0.5535", "98.4 %", "1.6 %", "9 of 16"):
        assert needle in results, needle
    assert "TODO" not in text
