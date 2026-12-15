from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_espnet_talking_turns_baseline.py"
SPEC = importlib.util.spec_from_file_location("espnet_talking_turns_baseline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_named_ovr_auc_uses_probability_names_not_dictionary_or_alphabetic_order() -> None:
    labels = ("C", "BC", "T", "I", "NA")
    rows = []
    for expected in labels:
        # Deliberately store keys in the released checkpoint's native order.
        probabilities = {
            "C": 0.01,
            "NA": 0.01,
            "I": 0.01,
            "BC": 0.01,
            "T": 0.01,
        }
        probabilities[expected] = 0.96
        rows.append({"reference_label": expected, "probabilities": probabilities})

    result = MODULE.named_ovr_roc_auc(rows, labels)

    assert result == pytest.approx({label: 1.0 for label in labels})


def save_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def save_audit(args, include_rate=True):
    audit = {
        "passed": True,
        "checkpoint_sha256": MODULE.sha256_file(args.checkpoint),
        "config_sha256": MODULE.sha256_file(args.config),
    }
    if include_rate:
        audit["sample_rate"] = args.sample_rate
    path = args.output_dir / "input_audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    return path


@pytest.fixture
def run_files(tmp_path, monkeypatch):
    """A complete five-class scoring fixture, with one A/B pair per task."""
    args = SimpleNamespace(
        output_dir=tmp_path,
        selected_inputs=tmp_path / "inputs.jsonl",
        references=tmp_path / "references.jsonl",
        dataset_audit=tmp_path / "audit.json",
        qwen_predictions=tmp_path / "qwen.jsonl",
        config=tmp_path / "config",
        checkpoint=tmp_path / "checkpoint",
        espnet_source=tmp_path,
        resume=False, score_only=True, device="cpu", sample_rate=16000, batch_size=1,
    )
    for path in (args.config, args.checkpoint, tmp_path / "audio"):
        path.write_bytes(b"fixture")
    digest = MODULE.sha256_file(tmp_path / "audio")
    args.dataset_audit.write_text(json.dumps({
        "passed": True,
        "causal_transcript_timestamps_checked": True,
        "audio_window_sha256_checked": True,
        "reference_labels_kept_outside_requests": True,
    }), encoding="utf-8")
    inputs, references, predictions, qwen = [], [], [], []
    kinds = {"C": "hold_after_unsuccessful_interruption", "T": "shift_after_successful_interruption"}
    for index, label in enumerate(MODULE.FIVE_LABELS):
        window = {
            "sample_id": label, "conversation_id": "example",
            "prediction_boundary_in_conversation_s": 30.0 + index,
            "audio_window_start_s": float(index), "audio_window_end_s": 30.0 + index,
            "audio_window_sha256": digest,
        }
        inputs.append(dict(window, source_audio_path=str(tmp_path / "audio"),
                           source_audio_sha256=digest, transcript_sha256=digest))
        targets = {}
        for task, pair in MODULE.TASK_PAIRS.items():
            if label in pair:
                targets[task] = pair.index(label)
                qwen.append(dict(sample_id=label, task=task, seed=13, profile_mode="hidden",
                                 paper_balanced_subset=True))
        ref = {"sample_id": label, "reference_label": label, "source_kind": kinds.get(label, "")}
        references.append(dict(ref, paper_binary_targets=targets))
        predictions.append({
            **window, **ref, "prediction_label": label,
            "probabilities": {key: 0.96 if key == label else 0.01 for key in MODULE.FIVE_LABELS},
        })
    save_rows(args.selected_inputs, inputs)
    save_rows(args.references, references)
    save_rows(args.qwen_predictions, qwen)
    save_rows(tmp_path / "test_predictions.jsonl", predictions)
    monkeypatch.setattr(MODULE, "parse_args", lambda: args)
    monkeypatch.setattr(MODULE, "load_model", lambda *a: pytest.fail("unexpected model load"))
    return args


def test_score_only_uses_complete_aligned_rows_without_loading_a_model(run_files):
    MODULE.main()
    metrics = json.loads((run_files.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert not (run_files.output_dir / "input_audit.json").exists()
    assert metrics["prediction_provenance"]["verified"] is False
    assert metrics["five_way"]["accuracy"] == 1.0
    for task in MODULE.TASKS:
        assert metrics["binary"][task]["paper_balanced_samples"] == 2
        assert metrics["binary"][task]["paper_balanced_accuracy"] == 1.0


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize(("key", "value"), [
    ("reference_label", "I"),
    ("source_kind", "natural_turn_shift"),
    ("audio_window_start_s", 1.0),
    ("audio_window_sha256", "different"),
    ("prediction_label", "NA"),
    ("probabilities", {"C": 1.0}),
])
def test_stale_predictions_fail_before_writing_or_loading_model(run_files, resume, key, value):
    run_files.resume = resume
    run_files.score_only = not resume
    path = run_files.output_dir / "test_predictions.jsonl"
    rows = MODULE.read_jsonl(path)
    rows[0][key] = value
    save_rows(path, rows[:1] if resume else rows)
    before = path.read_bytes()
    with pytest.raises(ValueError, match=key):
        MODULE.main()
    assert path.read_bytes() == before
    assert not (run_files.output_dir / "metrics.json").exists()
    assert not (run_files.output_dir / "input_audit.json").exists()


@pytest.mark.parametrize("bad_value", [float("nan"), -0.01, 0.5])
def test_invalid_probability_distribution_fails(run_files, bad_value):
    path = run_files.output_dir / "test_predictions.jsonl"
    rows = MODULE.read_jsonl(path)
    rows[0]["probabilities"]["BC"] = bad_value
    save_rows(path, rows)
    with pytest.raises(ValueError, match="probabilities"):
        MODULE.main()


@pytest.mark.parametrize("edit", [
    lambda rows: rows[0].update(sample_id="unknown"),
    lambda rows: rows[0].update(sample_id="NA"),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows.pop(0),
])
def test_invalid_paper_subsets_are_rejected_before_scoring(run_files, edit):
    rows = MODULE.read_jsonl(run_files.qwen_predictions)
    edit(rows)
    save_rows(run_files.qwen_predictions, rows)
    with pytest.raises(ValueError, match="turn_change"):
        MODULE.main()
    assert not (run_files.output_dir / "metrics.json").exists()


def test_resume_appends_only_missing_rows_even_without_final_newline(run_files, monkeypatch):
    save_audit(run_files)
    path = run_files.output_dir / "test_predictions.jsonl"
    rows = MODULE.read_jsonl(path)
    path.write_text("\n".join(json.dumps(row) for row in rows[:-1]), encoding="utf-8")
    records = MODULE.read_jsonl(run_files.selected_inputs)
    audio = np.zeros(30 * run_files.sample_rate, dtype=np.float32)
    records[-1]["audio_window_sha256"] = MODULE.sha256_audio(audio)
    save_rows(run_files.selected_inputs, records)
    run_files.score_only = False
    run_files.resume = True
    monkeypatch.setattr(MODULE, "load_model", lambda *a: object())
    monkeypatch.setattr(MODULE, "read_wav_window_robust_mix", lambda *a, **k: audio)

    def infer(model, batch, device):
        assert batch.shape == (1, len(audio))
        return np.array([[0.01, 0.96, 0.01, 0.01, 0.01]])  # NA is second in ESPnet.

    monkeypatch.setattr(MODULE, "infer_batch", infer)
    MODULE.main()
    saved = MODULE.read_jsonl(path)
    assert saved[:-1] == rows[:-1]
    assert saved[-1]["prediction_label"] == "NA"
    assert saved[-1]["audio_window_sha256"] == MODULE.sha256_audio(audio)
    audit = json.loads((run_files.output_dir / "input_audit.json").read_text(encoding="utf-8"))
    assert audit["sample_rate"] == run_files.sample_rate


@pytest.mark.parametrize("key", ["checkpoint", "config"])
def test_changed_model_preserves_original_audit(run_files, key):
    audit_path = save_audit(run_files)
    audit = audit_path.read_bytes()
    getattr(run_files, key).write_bytes(b"changed")
    with pytest.raises(ValueError, match=f"{key}_sha256"):
        MODULE.main()
    assert audit_path.read_bytes() == audit


def test_score_only_needs_complete_predictions_even_with_resume(run_files):
    path = run_files.output_dir / "test_predictions.jsonl"
    save_rows(path, MODULE.read_jsonl(path)[:-1])
    run_files.resume = True
    with pytest.raises(ValueError, match="count"):
        MODULE.main()


def test_completed_resume_skips_model_load(run_files):
    run_files.score_only = False
    run_files.resume = True
    MODULE.main()
    assert (run_files.output_dir / "metrics.json").is_file()


def test_new_run_model_load_failure_preserves_previous_prediction_audit(run_files, monkeypatch):
    save_audit(run_files)
    old_paths = [run_files.output_dir / name for name in ("test_predictions.jsonl", "input_audit.json")]
    original = [path.read_bytes() for path in old_paths]
    run_files.score_only = False
    run_files.checkpoint.write_bytes(b"different model")

    def fail_to_load(*args):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(MODULE, "load_model", fail_to_load)
    with pytest.raises(RuntimeError, match="model unavailable"):
        MODULE.main()
    assert [path.read_bytes() for path in old_paths] == original


def test_legacy_audit_can_be_scored_without_recording_an_assumed_rate(run_files):
    path = save_audit(run_files, include_rate=False)
    original = path.read_bytes()
    MODULE.main()
    assert path.read_bytes() == original
    metrics = json.loads((run_files.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["prediction_provenance"]["verified"] is False
    assert "sample_rate" in metrics["prediction_provenance"]["missing"]


@pytest.mark.parametrize("with_legacy_audit", [False, True])
def test_resume_requires_verifiable_model_and_sample_rate(run_files, with_legacy_audit):
    path = run_files.output_dir / "test_predictions.jsonl"
    save_rows(path, MODULE.read_jsonl(path)[:1])
    original = path.read_bytes()
    if with_legacy_audit:
        save_audit(run_files, include_rate=False)
    run_files.score_only = False
    run_files.resume = True
    with pytest.raises(ValueError, match="unverified"):
        MODULE.main()
    assert path.read_bytes() == original


def test_changed_sample_rate_is_rejected(run_files):
    save_audit(run_files)
    run_files.sample_rate = 8000
    with pytest.raises(ValueError, match="sample_rate"):
        MODULE.main()


def test_missing_cached_window_hash_cannot_confirm_audio_identity(run_files):
    save_audit(run_files)
    path = run_files.output_dir / "test_predictions.jsonl"
    rows = MODULE.read_jsonl(path)
    del rows[0]["audio_window_sha256"]
    save_rows(path, rows)
    with pytest.raises(ValueError, match="audio_window_sha256"):
        MODULE.main()


@pytest.mark.parametrize("changed", [False, True])
def test_verify_saved_audio_when_input_manifest_omits_window_hash(run_files, monkeypatch, changed):
    save_audit(run_files)
    records = MODULE.read_jsonl(run_files.selected_inputs)
    records[0]["audio_window_sha256"] = ""
    save_rows(run_files.selected_inputs, records)
    audio = np.zeros(30 * run_files.sample_rate, dtype=np.float32)
    path = run_files.output_dir / "test_predictions.jsonl"
    rows = MODULE.read_jsonl(path)
    rows[0]["audio_window_sha256"] = MODULE.sha256_audio(audio)
    save_rows(path, rows)
    monkeypatch.setattr(MODULE, "read_wav_window_robust_mix", lambda *a, **k: audio)
    if changed:
        audio[0] = 1.0
        with pytest.raises(ValueError, match="audio_window_sha256"):
            MODULE.main()
    else:
        MODULE.main()
        metrics = json.loads((run_files.output_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["prediction_provenance"]["verified"] is True
