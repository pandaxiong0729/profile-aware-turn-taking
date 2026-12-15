#!/usr/bin/env python
"""Run the released Talking Turns ESPnet checkpoint on the SBCSAE test set.

The released model produces five probabilities in its native order
``C, NA, I, BC, T``.  This runner preserves the project's 30 s causal audio
windows, evaluates the five-way output, and also converts the probabilities to
the four paper-style binary tasks used by our Qwen experiments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "code" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from profile_turntaking.audio import read_wav_window_robust_mix


FIVE_LABELS = ("C", "BC", "T", "I", "NA")
ESP_NATIVE_LABELS = ("C", "NA", "I", "BC", "T")
TASKS = ("turn_change", "backchannel", "interruption", "floor_taking")
TASK_PAIRS = {
    "turn_change": ("C", "T"),
    "backchannel": ("C", "BC"),
    "interruption": ("C", "I"),
    "floor_taking": ("C", "T"),
}
FLOOR_SOURCE_TARGET = {
    "hold_after_unsuccessful_interruption": 0,
    "shift_after_successful_interruption": 1,
}


def parse_args() -> argparse.Namespace:
    model_root = REPO_ROOT / "models" / "talking_turns" / "checkpoint"
    model_exp = model_root / "exp" / "asr_train_asr_whisper_turn_taking_raw_en_word"
    dataset = REPO_ROOT / "data" / "processed" / "sbcsae_qwen_shared_ab_30s_causal_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--espnet-source",
        type=Path,
        default=REPO_ROOT / "models" / "talking_turns" / "espnet_source",
    )
    parser.add_argument("--config", type=Path, default=model_exp / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=model_exp / "valid.loss.ave.pth")
    parser.add_argument("--selected-inputs", type=Path, default=dataset / "test" / "selected_inputs.jsonl")
    parser.add_argument("--references", type=Path, default=dataset / "test" / "reference_labels.jsonl")
    parser.add_argument("--dataset-audit", type=Path, default=dataset / "test" / "input_audit.json")
    parser.add_argument(
        "--qwen-predictions",
        type=Path,
        default=REPO_ROOT
        / "artifacts"
        / "main_experiment"
        / "audio_only_baseline"
        / "test_predictions.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "talking_turns" / "sbcsae_test",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Recompute metrics from an existing test_predictions.jsonl without loading the model.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_audio(samples: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(samples, dtype="<f4").tobytes()).hexdigest()


def resolve_audio_path(row: dict[str, Any]) -> Path:
    """Resolve old recorded paths and the portable repository-relative fallback."""
    recorded = Path(str(row["source_audio_path"]))
    if recorded.is_file():
        return recorded
    portable = REPO_ROOT / "data/sbcsae/openslr/WAV" / f"{row['conversation_id']}.wav"
    if portable.is_file():
        return portable
    raise FileNotFoundError(
        f"Audio for {row['sample_id']} was not found at the recorded path or {portable}"
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_floor_targets(references: list[dict[str, Any]]) -> dict[str, int]:
    return {
        str(row["sample_id"]): FLOOR_SOURCE_TARGET[str(row.get("source_kind", ""))]
        for row in references
        if str(row.get("source_kind", "")) in FLOOR_SOURCE_TARGET
    }


def load_balanced_ids(path: Path) -> dict[str, set[str]]:
    rows = read_jsonl(path)
    # The subset is deterministic and identical across seeds/profile modes.
    chosen = [
        row
        for row in rows
        if int(row["seed"]) == 13
        and str(row["profile_mode"]) == "hidden"
        and bool(row.get("paper_balanced_subset", False))
    ]
    result = {task: set() for task in TASKS}
    for row in chosen:
        task = str(row["task"])
        sample_id = str(row["sample_id"])
        if sample_id in result[task]:
            raise ValueError(f"duplicate sample in {task} balanced subset: {sample_id}")
        result[task].add(sample_id)
    return result


def preflight_audit(
    *,
    records: list[dict[str, Any]],
    references: list[dict[str, Any]],
    dataset_audit: dict[str, Any],
    checkpoint: Path,
    config: Path,
    balanced_ids: dict[str, set[str]],
    sample_rate: int,
) -> dict[str, Any]:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    ids = [str(row["sample_id"]) for row in records]
    reference_ids = [str(row["sample_id"]) for row in references]
    if ids != reference_ids:
        raise ValueError("selected_inputs and reference_labels are not identically ordered")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample IDs")
    if not bool(dataset_audit.get("passed")):
        raise ValueError("source dataset audit did not pass")
    if not bool(dataset_audit.get("causal_transcript_timestamps_checked")):
        raise ValueError("causal transcript timestamps were not checked")
    if not bool(dataset_audit.get("audio_window_sha256_checked")):
        raise ValueError("source audio-window SHA audit is missing")
    if not bool(dataset_audit.get("reference_labels_kept_outside_requests")):
        raise ValueError("target-leakage audit is missing")

    bad_boundaries = []
    bad_durations = []
    for row in records:
        boundary = float(row["prediction_boundary_in_conversation_s"])
        start = float(row["audio_window_start_s"])
        end = float(row["audio_window_end_s"])
        if not math.isfinite(boundary) or not math.isclose(end, boundary, rel_tol=0, abs_tol=1e-6):
            bad_boundaries.append(str(row["sample_id"]))
        if not math.isclose(end - start, 30.0, rel_tol=0, abs_tol=1e-5):
            bad_durations.append(str(row["sample_id"]))
    if bad_boundaries or bad_durations:
        raise ValueError(
            f"invalid causal windows: boundary={len(bad_boundaries)} duration={len(bad_durations)}"
        )

    source_hashes: dict[str, str] = {}
    for row in records:
        path = str(resolve_audio_path(row).resolve())
        expected = str(row["source_audio_sha256"])
        if path not in source_hashes:
            source_hashes[path] = sha256_file(Path(path))
        if source_hashes[path] != expected:
            raise ValueError(f"source audio SHA mismatch: {path}")

    class_counts = Counter(str(row["reference_label"]) for row in references)
    missing_labels = set(FIVE_LABELS) - class_counts.keys()
    if missing_labels:
        raise ValueError(f"test set is missing labels: {sorted(missing_labels)}")
    if any(not str(row.get("transcript_sha256", "")) for row in records):
        raise ValueError("matching causal transcript SHA is missing")
    for task in TASKS:
        targets = task_targets(references, task)
        counts = Counter(targets.values())
        per_class = min(counts[0], counts[1])
        selected = Counter(targets.get(key) for key in balanced_ids[task])
        if not per_class or selected != {0: per_class, 1: per_class}:
            raise ValueError(f"invalid A/B subset for {task}: expected {per_class} eligible samples per class")

    audit = {
        "passed": True,
        "samples": len(records),
        "sample_rate": sample_rate,
        "class_counts": dict(class_counts),
        "causal_audio": {
            "all_windows_end_at_prediction_boundary": True,
            "all_windows_seconds": 30.0,
            "source_audio_files": len(source_hashes),
            "source_audio_sha256_equality_checked": True,
            "window_audio_sha256_rechecked_during_inference": True,
        },
        "matching_causal_transcript": {
            "available_for_every_sample": True,
            "sha256_available_for_every_sample": True,
            "timestamps_checked_by_source_audit": True,
            "fed_to_released_espnet_model": False,
            "reason": "The released Talking Turns checkpoint has an audio-only input interface.",
        },
        "profile": {
            "fed_to_released_espnet_model": False,
            "reason": "This is an external audio-only baseline, not a hidden/given/shuffled profile comparison.",
        },
        "target_absence": {
            "model_input_fields": ["causal_audio_float32"],
            "labels_or_annotation_evidence_in_model_input": False,
            "references_loaded_only_for_scoring": True,
        },
        "output_schema": {
            "native_probability_order": list(ESP_NATIVE_LABELS),
            "saved_probability_order": list(FIVE_LABELS),
            "binary_tasks": {task: list(TASK_PAIRS[task]) for task in TASKS},
        },
        "paper_balanced_subset_counts": {task: len(ids_) for task, ids_ in balanced_ids.items()},
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "config": str(config.resolve()),
        "config_sha256": sha256_file(config),
    }
    return audit


def prediction_metadata(record: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": str(record["sample_id"]),
        "conversation_id": str(record["conversation_id"]),
        "prediction_boundary_in_conversation_s": float(record["prediction_boundary_in_conversation_s"]),
        "audio_window_start_s": float(record["audio_window_start_s"]),
        "audio_window_end_s": float(record["audio_window_end_s"]),
        "reference_label": str(ref["reference_label"]),
        "source_kind": str(ref.get("source_kind", "")),
    }


def load_audio_window(record: dict[str, Any], sample_rate: int) -> np.ndarray:
    audio = read_wav_window_robust_mix(
        resolve_audio_path(record),
        float(record["audio_window_start_s"]),
        float(record["audio_window_end_s"]),
        target_rate=sample_rate,
    )
    if audio.shape != (30 * sample_rate,):
        raise ValueError(f"unexpected audio shape for {record['sample_id']}: {audio.shape}")
    return audio


def check_prediction_provenance(path: Path, audit: dict[str, Any]) -> list[str]:
    """Report missing evidence separately from a confirmed model or sample-rate mismatch."""
    if not path.is_file():
        return [path.name]
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("passed") is not True:
        raise ValueError("saved input audit did not pass")
    missing = []
    for key in ("checkpoint_sha256", "config_sha256", "sample_rate"):
        if not previous.get(key):
            missing.append(key)
        elif previous[key] != audit[key]:
            raise ValueError(f"saved predictions have a different {key}")
    return missing


def load_saved_predictions(
    path: Path,
    records: list[dict[str, Any]],
    references: list[dict[str, Any]],
    *,
    allow_prefix: bool,
    sample_rate: int,
) -> list[dict[str, Any]]:
    """Reject stale rows before mixing cached five-way labels with current A/B targets."""
    rows = read_jsonl(path)
    if len(rows) > len(records) or (not allow_prefix and len(rows) != len(records)):
        raise ValueError(f"saved prediction count {len(rows)} does not match {len(records)} inputs")
    for row, record, ref in zip(rows, records, references):
        sample_id = str(record["sample_id"])
        expected = prediction_metadata(record, ref)
        # Some input manifests only hashed a subset of the actual waveforms.
        expected["audio_window_sha256"] = record.get("audio_window_sha256") or sha256_audio(
            load_audio_window(record, sample_rate)
        )
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"saved {key} mismatch for {sample_id}")
        probs = row.get("probabilities")
        if (
            not isinstance(probs, dict)
            or probs.keys() != set(FIVE_LABELS)
            or not all(type(p) in (int, float) and 0 <= p <= 1 for p in probs.values())
            or not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)
        ):
            raise ValueError(f"invalid saved probabilities for {sample_id}")
        if row.get("prediction_label") != max(FIVE_LABELS, key=probs.get):
            raise ValueError(f"saved prediction_label disagrees with probabilities for {sample_id}")
    return rows


def load_model(espnet_source: Path, config: Path, checkpoint: Path, device: str):
    source = str(espnet_source.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from espnet2.bin.asr_inference import Speech2Text

    return Speech2Text(
        str(config.resolve()),
        str(checkpoint.resolve()),
        device=device,
        run_chunk=False,
    )


@torch.inference_mode()
def infer_batch(model: Any, audio_batch: np.ndarray, device: str) -> np.ndarray:
    speech = torch.from_numpy(audio_batch).to(device=device, dtype=torch.float32)
    lengths = torch.full(
        (speech.shape[0],), speech.shape[1], device=device, dtype=torch.long
    )
    enc, enc_lens = model.asr_model.encode(speech=speech, speech_lengths=lengths)
    transformed = model.asr_model.transform_mean(model.asr_model.act_fn(enc))
    final_frames = torch.stack(
        [transformed[index, enc_lens[index] - 1] for index in range(len(enc_lens))]
    )
    logits = model.asr_model.transform_linear(final_frames)
    return torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float64)


def run_inference(
    *,
    model: Any,
    records: list[dict[str, Any]],
    references: list[dict[str, Any]],
    output_path: Path,
    batch_size: int,
    device: str,
    sample_rate: int,
    existing: list[dict[str, Any]],
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reference_by_id = {str(row["sample_id"]): row for row in references}
    initial_count = completed = len(existing)
    needs_separator = False
    if completed:
        # A complete last JSON object may lack a trailing newline after an interrupted run.
        with output_path.open("rb") as handle:
            handle.seek(-1, 2)
            needs_separator = handle.read(1) != b"\n"
    started_all = time.perf_counter()
    current_batch_size = max(1, int(batch_size))
    while completed < len(records):
        batch_records = records[completed : completed + current_batch_size]
        audios = []
        audio_hashes = []
        for row in batch_records:
            audio = load_audio_window(row, sample_rate)
            digest = sha256_audio(audio)
            expected_digest = str(row.get("audio_window_sha256", ""))
            if expected_digest and digest != expected_digest:
                raise ValueError(f"audio-window SHA mismatch: {row['sample_id']}")
            audios.append(audio)
            audio_hashes.append(digest)
        batch_audio = np.stack(audios).astype(np.float32, copy=False)
        started = time.perf_counter()
        try:
            native_probabilities = infer_batch(model, batch_audio, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current_batch_size == 1:
                raise
            current_batch_size = max(1, current_batch_size // 2)
            print(f"CUDA OOM; retrying with batch_size={current_batch_size}", flush=True)
            continue
        elapsed = time.perf_counter() - started
        native_index = {label: index for index, label in enumerate(ESP_NATIVE_LABELS)}
        with output_path.open("a" if completed else "w", encoding="utf-8") as handle:
            # Keep the previous model's audit until the first new batch is ready to write.
            if completed == initial_count:
                write_json(output_path.with_name("input_audit.json"), audit)
            if needs_separator:
                handle.write("\n")
                needs_separator = False
            for row, digest, native_probs in zip(batch_records, audio_hashes, native_probabilities):
                probs = {label: float(native_probs[native_index[label]]) for label in FIVE_LABELS}
                prediction = max(probs, key=probs.get)
                reference = reference_by_id[str(row["sample_id"])]
                payload = {
                    **prediction_metadata(row, reference),
                    "audio_window_sha256": digest,
                    "prediction_label": prediction,
                    "probabilities": probs,
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                existing.append(payload)
        completed += len(batch_records)
        print(
            f"[espnet] {completed}/{len(records)} batch={len(batch_records)} "
            f"seconds={elapsed:.2f} per_sample={elapsed / len(batch_records):.3f}",
            flush=True,
        )
    print(f"[espnet] total_seconds={time.perf_counter() - started_all:.2f}", flush=True)
    return existing


def task_targets(references: list[dict[str, Any]], task: str) -> dict[str, int]:
    if task == "floor_taking":
        return build_floor_targets(references)
    result = {}
    for row in references:
        value = row.get("paper_binary_targets", {}).get(task)
        if value is not None:
            result[str(row["sample_id"])] = int(value)
    return result


def binary_metrics(
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    balanced_ids: dict[str, set[str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prediction_by_id = {str(row["sample_id"]): row for row in predictions}
    metrics: dict[str, Any] = {}
    binary_rows: list[dict[str, Any]] = []
    for task in TASKS:
        label_a, label_b = TASK_PAIRS[task]
        targets = task_targets(references, task)
        y_true = []
        y_pred = []
        y_score = []
        subset_mask = []
        for sample_id, target in targets.items():
            row = prediction_by_id[sample_id]
            probability_a = float(row["probabilities"][label_a])
            probability_b = float(row["probabilities"][label_b])
            denominator = probability_a + probability_b
            if denominator <= 0:
                probability_a = probability_b = 0.5
            else:
                probability_a /= denominator
                probability_b /= denominator
            predicted = int(probability_b > probability_a)
            balanced = sample_id in balanced_ids[task]
            y_true.append(target)
            y_pred.append(predicted)
            y_score.append(probability_b)
            subset_mask.append(balanced)
            binary_rows.append(
                {
                    "task": task,
                    "sample_id": sample_id,
                    "reference_answer": "B" if target else "A",
                    "prediction_answer": "B" if predicted else "A",
                    "prob_A": probability_a,
                    "prob_B": probability_b,
                    "paper_balanced_subset": balanced,
                }
            )
        y_true_arr = np.asarray(y_true, dtype=np.int64)
        y_pred_arr = np.asarray(y_pred, dtype=np.int64)
        y_score_arr = np.asarray(y_score, dtype=np.float64)
        mask = np.asarray(subset_mask, dtype=bool)
        metrics[task] = {
            "eligible_samples": int(len(y_true_arr)),
            "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
            "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro")),
            "roc_auc": float(roc_auc_score(y_true_arr, y_score_arr)),
            "paper_balanced_samples": int(mask.sum()),
            "paper_balanced_accuracy": float(accuracy_score(y_true_arr[mask], y_pred_arr[mask])),
        }
    metrics["overall"] = {
        "paper_balanced_accuracy_mean": float(
            np.mean([metrics[task]["paper_balanced_accuracy"] for task in TASKS])
        ),
        "eligible_accuracy_mean": float(np.mean([metrics[task]["accuracy"] for task in TASKS])),
    }
    return metrics, binary_rows


def named_ovr_roc_auc(
    predictions: list[dict[str, Any]], labels: tuple[str, ...] = FIVE_LABELS
) -> dict[str, float]:
    """Compute one-vs-rest AUCs from named probability fields.

    Using the probability names directly avoids silently pairing a non-alphabetic
    probability-column order with scikit-learn's alphabetic class order.
    """
    y_true = np.asarray([str(row["reference_label"]) for row in predictions])
    result: dict[str, float] = {}
    for label in labels:
        binary_target = (y_true == label).astype(np.int64)
        if np.unique(binary_target).size != 2:
            raise ValueError(f"ROC-AUC for {label} requires both positive and negative samples")
        scores = np.asarray(
            [float(row["probabilities"][label]) for row in predictions], dtype=np.float64
        )
        result[label] = float(roc_auc_score(binary_target, scores))
    return result


def evaluate(
    *,
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    balanced_ids: dict[str, set[str]],
    output_dir: Path,
    missing_provenance: list[str],
) -> dict[str, Any]:
    y_true = [str(row["reference_label"]) for row in predictions]
    y_pred = [str(row["prediction_label"]) for row in predictions]
    per_class_auc = named_ovr_roc_auc(predictions)
    five_way = {
        "samples": len(predictions),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(FIVE_LABELS), average="macro")),
        "per_class_ovr_roc_auc": per_class_auc,
        "macro_ovr_roc_auc": float(np.mean(list(per_class_auc.values()))),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=list(FIVE_LABELS),
            output_dict=True,
            zero_division=0,
        ),
        "prediction_counts": dict(Counter(y_pred)),
        "confusion_matrix_label_order": list(FIVE_LABELS),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(FIVE_LABELS)).tolist(),
    }
    binary, binary_rows = binary_metrics(predictions, references, balanced_ids)
    result = {
        "five_way": five_way,
        "binary": binary,
        "prediction_provenance": {"verified": not missing_provenance, "missing": missing_provenance},
    }
    write_json(output_dir / "metrics.json", result)
    with (output_dir / "binary_predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(binary_rows[0]))
        writer.writeheader()
        writer.writerows(binary_rows)
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reference\\prediction", *FIVE_LABELS])
        for label, row in zip(FIVE_LABELS, five_way["confusion_matrix"]):
            writer.writerow([label, *row])
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(args.selected_inputs)
    references = read_jsonl(args.references)
    dataset_audit = json.loads(args.dataset_audit.read_text(encoding="utf-8"))
    balanced_ids = load_balanced_ids(args.qwen_predictions)
    audit = preflight_audit(
        records=records,
        references=references,
        dataset_audit=dataset_audit,
        checkpoint=args.checkpoint,
        config=args.config,
        balanced_ids=balanced_ids,
        sample_rate=args.sample_rate,
    )
    prediction_path = args.output_dir / "test_predictions.jsonl"
    audit_path = args.output_dir / "input_audit.json"
    predictions = []
    missing_provenance = []
    if args.score_only or (args.resume and prediction_path.is_file()):
        predictions = load_saved_predictions(
            prediction_path, records, references, allow_prefix=not args.score_only,
            sample_rate=args.sample_rate,
        )
        if predictions:
            missing_provenance = check_prediction_provenance(audit_path, audit)
    if len(predictions) < len(records):
        if missing_provenance:
            raise ValueError(f"cannot resume unverified predictions: missing {missing_provenance}")
        model = load_model(args.espnet_source, args.config, args.checkpoint, args.device)
        predictions = run_inference(
            model=model,
            records=records,
            references=references,
            output_path=prediction_path,
            batch_size=args.batch_size,
            device=args.device,
            sample_rate=args.sample_rate,
            existing=predictions,
            audit=audit,
        )
    # Scoring alone cannot establish how an earlier prediction file was produced.
    result = evaluate(
        predictions=predictions,
        references=references,
        balanced_ids=balanced_ids,
        output_dir=args.output_dir,
        missing_provenance=missing_provenance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
