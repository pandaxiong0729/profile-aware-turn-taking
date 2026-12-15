from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_main_experiment.py"
SPEC = importlib.util.spec_from_file_location("main_experiment", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "DATA_DIR", tmp_path)
    for split in ("train", "val", "test"):
        path = tmp_path / split
        path.mkdir()
        ref = {
            "sample_id": f"{split}-1",
            "conversation_id": split,
            "prediction_boundary_in_conversation_s": 47.5,
            "reference_label": "T",
        }
        (path / "reference_labels.jsonl").write_text(json.dumps(ref) + "\n", encoding="utf-8")
        rows = []
        for mode in ("given", "shuffled", "hidden"):
            profile = f"Profile: {mode}"
            rows.append({
                "sample_id": ref["sample_id"],
                "conversation_id": split,
                "audio_window_start_s": 17.5,
                "audio_window_end_s": 47.5,
                "decision_time_in_conversation_s": 47.5,
                "audio_window_sha256": digest(split),
                "audio_sha256": digest(split),
                "transcript_prefix": "hello",
                "transcript_units": [{"start_s": 1.0, "end_s": 30.0, "text": "hello"}],
                "transcript_sha256": digest("hello"),
                "profile_mode": mode,
                "profile_text": profile,
                "profile_sha256": digest(profile),
                "prompt": f"Predict. hello\n{profile}",
                "prompt_template_sha256": digest("Predict. hello\n<PROFILE_CONDITION>"),
            })
        (path / "requests.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    return tmp_path / "test"


def rewrite(path, edit):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    edit(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_valid_profiles_and_window_relative_transcript(dataset):
    assert MODULE.paired_input_audit()["passed"]


def test_logical_audio_digest_and_empty_transcript_are_supported(dataset):
    def edit(rows):
        for row in rows:
            row.update(
                audio_window_sha256="", audio_logical_sha256=row["audio_sha256"],
                transcript_units=[], transcript_prefix="", transcript_sha256=digest(""),
                prompt=f"Predict.\n{row['profile_text']}",
                prompt_template_sha256=digest("Predict.\n<PROFILE_CONDITION>"),
            )

    rewrite(dataset / "requests.jsonl", edit)
    assert MODULE.paired_input_audit()["passed"]


@pytest.mark.parametrize("edit", [
    lambda rows: rows[0].update(sample_id="stale"),
    lambda rows: rows[0].update(conversation_id="other"),
    lambda rows: rows[0].update(prediction_boundary_in_conversation_s=47.4),
    lambda rows: rows[0].update(prediction_boundary_in_conversation_s=float("nan")),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows.clear(),
])
def test_references_must_match_the_requests(dataset, edit):
    rewrite(dataset / "reference_labels.jsonl", edit)
    result = MODULE.paired_input_audit()
    assert not result["passed"]
    assert result["splits"]["test"]["reference_errors"]


def test_extra_field_in_later_profile_is_detected_even_when_null(dataset):
    rewrite(dataset / "requests.jsonl", lambda rows: rows[1].update(decoding=None))
    result = MODULE.paired_input_audit()
    assert not result["passed"]
    assert result["splits"]["test"]["non_profile_difference_fields"] == {"decoding": 1}


def test_missing_profile_group_is_detected_when_references_are_also_empty(dataset):
    for file in ("requests.jsonl", "reference_labels.jsonl"):
        (dataset / file).write_text("", encoding="utf-8")
    assert not MODULE.paired_input_audit()["passed"]


def test_each_mode_must_appear_once(dataset):
    rewrite(dataset / "requests.jsonl", lambda rows: rows.append(rows[0]))
    result = MODULE.paired_input_audit()
    assert not result["passed"]
    assert result["splits"]["test"]["mode_group_errors"] == 1


@pytest.mark.parametrize("change", [
    {"audio_window_start_s": 17.6, "audio_window_end_s": 47.6},
    {"audio_window_start_s": 17.0},
    {"audio_window_end_s": float("nan")},
    {"transcript_units": [{"start_s": 2, "end_s": 30.01}]},
    {"transcript_units": [{"start_s": 20, "end_s": 19}]},
    {"transcript_units": [{"start_s": 0, "end_s": float("nan")}]},
    {"transcript_prefix": "changed"},
    {"audio_sha256": "", "audio_window_sha256": ""},
    {"paper_binary_targets": {"turn_change": 1}},
])
def test_identical_corruption_in_all_profiles_still_fails(dataset, change):
    def edit(rows):
        for row in rows:
            row.update(change)

    rewrite(dataset / "requests.jsonl", edit)
    assert not MODULE.paired_input_audit()["passed"]


@pytest.mark.parametrize("prompt", [
    "Predict something else. hello\nProfile: shuffled",
    "Predict. hello",
    "Predict. hello\nProfile: shuffled\nProfile: shuffled",
])
def test_prompt_must_match_stored_template_outside_profile(dataset, prompt):
    rewrite(dataset / "requests.jsonl", lambda rows: rows[1].update(prompt=prompt))
    assert not MODULE.paired_input_audit()["passed"]


def test_missing_private_files_fail_before_running_audits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(MODULE, "REPO_ROOT", tmp_path)
    missing = tmp_path / "data" / "train" / "requests.jsonl"
    monkeypatch.setattr(MODULE, "required_files", lambda: [missing])
    monkeypatch.setattr(MODULE, "DATA_DIR", tmp_path / "data")
    with pytest.raises(SystemExit, match="1"):
        MODULE.check()
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"]
    assert result["missing_files"] == [str(missing.relative_to(tmp_path))]
    assert not (tmp_path / "collaboration").exists()
