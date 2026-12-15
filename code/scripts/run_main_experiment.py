"""Single entry point for the collaborator-facing main experiment.

Commands:
  check        Verify required files, paired input invariants, and five-class labels.
  train        Re-run the validation-selected shared gated A/B adapter.
  show-results Print the canonical result table from the saved summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/processed/sbcsae_qwen_shared_ab_30s_causal_v1"
CACHE_DIR = REPO_ROOT / "artifacts/main_experiment/qwen_feature_cache"
PROFILE_VIEW_DIR = REPO_ROOT / "artifacts/main_experiment/profile_features"
CANONICAL_RESULT_DIR = REPO_ROOT / "artifacts/main_experiment/results"

PROFILE_ONLY_FIELDS = {
    "request_id",
    "profile_mode",
    "profile_text",
    "profile_sha256",
    "prompt",
    "request_sha256",
}
EXPECTED_MODES = {"hidden", "given", "shuffled"}
WINDOW_SECONDS = 30.0
TARGET_FIELDS = {"reference_label", "candidate_label", "label_evidence", "paper_binary_targets"}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def input_hashes_match(row: dict[str, Any]) -> bool:
    """Check the rendered inputs, including the part of the prompt outside the profile."""
    prompt = row.get("prompt", "")
    profile = row.get("profile_text", "")
    transcript = row.get("transcript_prefix")
    if not all(isinstance(value, str) for value in (prompt, profile, transcript)):
        return False
    if not profile or prompt.count(profile) != 1:
        return False
    template = prompt.replace(profile, "<PROFILE_CONDITION>", 1)
    # The data builder stores a logical digest for windows without a waveform hash.
    audio_hash = row.get("audio_window_sha256") or row.get("audio_logical_sha256")
    return bool(
        audio_hash
        and row.get("audio_sha256") == audio_hash
        and row.get("transcript_sha256") == text_digest(transcript)
        and transcript in template
        and row.get("profile_sha256") == text_digest(profile)
        and row.get("prompt_template_sha256") == text_digest(template)
    )


def paired_input_audit() -> dict[str, Any]:
    report: dict[str, Any] = {"splits": {}}
    all_passed = True
    split_conversations: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in read_jsonl(DATA_DIR / split / "requests.jsonl"):
            grouped[str(row["sample_id"])].append(row)
        mode_errors = 0
        non_profile_differences: Counter[str] = Counter()
        target_leakage = 0
        future_transcript = 0
        invalid_transcript = 0
        invalid_windows = 0
        hash_errors = 0
        conversations: set[str] = set()
        references = list(read_jsonl(DATA_DIR / split / "reference_labels.jsonl"))
        labels = Counter(str(row["reference_label"]) for row in references)
        by_id = {str(row["sample_id"]): row for row in references}
        reference_errors = len(references) - len(by_id) + len(by_id.keys() ^ grouped.keys())
        for sample_id, rows in grouped.items():
            modes = {str(row["profile_mode"]) for row in rows}
            if len(rows) != 3 or modes != EXPECTED_MODES:
                mode_errors += 1
                continue
            baseline = rows[0]
            conversations.add(str(baseline["conversation_id"]))
            ref = by_id.get(sample_id)
            if ref is not None and (
                ref["conversation_id"] != baseline["conversation_id"]
                or not math.isclose(
                    float(ref["prediction_boundary_in_conversation_s"]),
                    float(baseline["decision_time_in_conversation_s"]),
                    rel_tol=0, abs_tol=1e-6,
                )
            ):
                reference_errors += 1
            for row in rows[1:]:
                for key in (baseline.keys() | row.keys()) - PROFILE_ONLY_FIELDS:
                    if key not in baseline or key not in row or row[key] != baseline[key]:
                        non_profile_differences[key] += 1
            for row in rows:
                prompt_lower = str(row.get("prompt", "")).lower()
                target_leakage += int(
                    any(key in row or key in prompt_lower for key in TARGET_FIELDS)
                )
                hash_errors += int(not input_hashes_match(row))
                boundary = float(row["decision_time_in_conversation_s"])
                start = float(row["audio_window_start_s"])
                end = float(row["audio_window_end_s"])
                if not (abs(end - boundary) <= 1e-6 and abs(end - start - WINDOW_SECONDS) <= 1e-6):
                    invalid_windows += 1
                # Transcript timestamps are relative to the audio window.
                for unit in row.get("transcript_units", []):
                    left, right = float(unit["start_s"]), float(unit["end_s"])
                    if not (0 <= left <= right and math.isfinite(right)):
                        invalid_transcript += 1
                    elif right > WINDOW_SECONDS + 1e-6:
                        future_transcript += 1
        errors = {
            "reference_errors": reference_errors,
            "mode_group_errors": mode_errors,
            "non_profile_difference_fields": dict(non_profile_differences),
            "target_leakage_rows": target_leakage,
            "future_transcript_units": future_transcript,
            "invalid_transcript_units": invalid_transcript,
            "invalid_audio_windows": invalid_windows,
            "input_hash_errors": hash_errors,
        }
        passed = bool(grouped) and not any(errors.values())
        all_passed &= passed
        split_conversations[split] = conversations
        report["splits"][split] = {
            "passed": passed,
            "samples": len(grouped),
            "class_counts": dict(labels),
            **errors,
            "conversations": sorted(conversations),
        }
    overlap = {
        "train_val": sorted(split_conversations["train"] & split_conversations["val"]),
        "train_test": sorted(split_conversations["train"] & split_conversations["test"]),
        "val_test": sorted(split_conversations["val"] & split_conversations["test"]),
    }
    report["conversation_overlap"] = overlap
    report["passed"] = all_passed and not any(overlap.values())
    return report


def required_files() -> list[Path]:
    paths = [
        DATA_DIR / "summary.json",
        REPO_ROOT / "data/processed/sbcsae_turn_events_v3/ipus.jsonl",
        REPO_ROOT / "data/processed/sbcsae_turn_events_v3/event_candidates.jsonl",
        REPO_ROOT / "data/processed/sbcsae_vad_fiveclass_v2/summary.json",
        REPO_ROOT / "data/processed/sbcsae_vad_fiveclass_v2/verification.json",
        PROFILE_VIEW_DIR / "metadata.json",
        CANONICAL_RESULT_DIR / "summary.json",
        CANONICAL_RESULT_DIR / "aggregate.csv",
        CANONICAL_RESULT_DIR / "test_predictions.jsonl",
    ]
    for split in ("train", "val", "test"):
        paths.extend(
            [
                DATA_DIR / split / "requests.jsonl",
                DATA_DIR / split / "reference_labels.jsonl",
                CACHE_DIR / f"{split}.qwen-hidden.npz",
                PROFILE_VIEW_DIR / f"{split}.profile-view.npz",
            ]
        )
    return paths


def check() -> None:
    missing = [str(path.relative_to(REPO_ROOT)) for path in required_files() if not path.is_file()]
    if missing:
        # A public checkout lacks the private corpus. Keep the last complete audit intact.
        print(json.dumps({"passed": False, "missing_files": missing}, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    paired = paired_input_audit()
    audit_command = [
        sys.executable,
        str(REPO_ROOT / "code/scripts/audit_fiveclass_event_labels.py"),
    ]
    labels_completed = subprocess.run(audit_command, cwd=REPO_ROOT, check=False).returncode == 0
    result = {
        "passed": paired["passed"] and labels_completed,
        "missing_files": missing,
        "paired_input_audit": paired,
        "fiveclass_label_audit_passed": labels_completed,
    }
    output = REPO_ROOT / "collaboration/audits/main_experiment_preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


def train(device: str, output_dir: str) -> None:
    check()
    command = [
        sys.executable,
        str(REPO_ROOT / "code/scripts/run_qwen_shared_binary_multitask_adapter.py"),
        "--train-cache", str(CACHE_DIR / "train.qwen-hidden.npz"),
        "--val-cache", str(CACHE_DIR / "val.qwen-hidden.npz"),
        "--test-cache", str(CACHE_DIR / "test.qwen-hidden.npz"),
        "--profile-view-dir", str(PROFILE_VIEW_DIR),
        "--output-dir", str((REPO_ROOT / output_dir).resolve()),
        "--task-scheme", "paper",
        "--seeds", "3", "13", "37", "71", "101",
        "--device", device,
        "--hidden-dim", "256",
        "--dropout", "0.15",
        "--profile-dropout", "0.25",
        "--epochs", "100",
        "--patience", "14",
        "--batch-size", "128",
        "--lr", "0.0008",
        "--weight-decay", "0.0001",
        "--hidden-ce-weight", "0.5",
        "--hidden-margin-weight", "0.1",
        "--control-margin-weight", "0.25",
        "--margin", "0.05",
        "--balanced-margin",
        "--selection-delta-weight", "0.25",
        "--selection-min-delta-weight", "0.1",
        "--fusion", "gate",
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def show_results() -> None:
    summary = json.loads((CANONICAL_RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
    aggregate = summary["aggregate"]
    print("task\thidden\tgiven\tshuffled\tgiven-hidden\tgiven-shuffled")
    for task in ("turn_change", "backchannel", "interruption", "floor_taking"):
        row = aggregate[task]
        h = row["hidden"]["paper_balanced_accuracy_mean"]
        g = row["given"]["paper_balanced_accuracy_mean"]
        s = row["shuffled"]["paper_balanced_accuracy_mean"]
        print(f"{task}\t{h:.4f}\t{g:.4f}\t{s:.4f}\t{g-h:+.4f}\t{g-s:+.4f}")
    row = aggregate["overall"]
    h = row["hidden"]["paper_balanced_accuracy_mean"]
    g = row["given"]["paper_balanced_accuracy_mean"]
    s = row["shuffled"]["paper_balanced_accuracy_mean"]
    print(f"overall\t{h:.4f}\t{g:.4f}\t{s:.4f}\t{g-h:+.4f}\t{g-s:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or inspect the main collaborator experiment")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check")
    subparsers.add_parser("show-results")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument(
        "--output-dir", default="artifacts/main_experiment/rerun"
    )
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "show-results":
        show_results()
    else:
        train(args.device, args.output_dir)


if __name__ == "__main__":
    main()
