"""Evaluate a PieDecision v2-Pointer model on `LocalLLaMA/typed-decisions` & export HF `.eval_results/`.

Usage (local merged dir or HF Hub repo ID, e.g. on Colab L4/T4/TPU):
  python scripts/eval_typed_decisions.py \
      --model-dir /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/merged/v2_pointer_qwen3_5_2b_pure10k_lora \
      --repo-id letoan9319/PieDecision-2-2B \
      --out-dir /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/eval_runs/typed_decisions/pie2_2b

  # Optional: push `.eval_results/typed-decisions.yaml` + `eval/typed-decisions/predictions.jsonl` to HF Hub:
  python scripts/eval_typed_decisions.py \
      --model-dir letoan9319/PieDecision-2-2B \
      --repo-id letoan9319/PieDecision-2-2B \
      --out-dir ./typed_decisions_out \
      --push-to-hub
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.eval_pointer_v2 import score_prompts_with_latency  # noqa: E402

from piedecision.pointer_prompts import DEFAULT_POINTER_MAX_PROMPT_TOKENS  # noqa: E402
from piedecision.pointer_serve import PointerScoringBackend  # noqa: E402
from piedecision.scoring import softmax_from_logp  # noqa: E402
from piedecision.tpu_utils import (  # noqa: E402
    DEFAULT_TPU_K_BUCKETS,
    DEFAULT_TPU_SEQ_BUCKETS,
    AcceleratorPreference,
    parse_int_buckets,
)
from piedecision.typed_decisions_eval import (  # noqa: E402
    TYPED_DECISIONS_REPO,
    build_typed_decisions_eval_yaml,
    compute_typed_decisions_metrics,
    load_typed_decisions_test_rows,
    typed_decisions_rows_to_pointer_items,
)

DEFAULT_ZERO_SHOT_NOTES = (
    "General, zero-shot: never trained on the Typed Decisions train split, its workflows, "
    "or its question schemas. Scored on all 400 test cases (2,000 decisions, zero errors) "
    "in a single prefill pass with PieDecisionPointerModel (p2-v1)."
)


def push_typed_decisions_results_to_hub(
    *,
    repo_id: str,
    eval_yaml_path: Path,
    predictions_path: Path | None,
    summary: dict[str, Any],
    mode: str = "general",
    create_pr: bool = False,
) -> dict[str, Any]:
    """Commit `.eval_results/typed-decisions.yaml` and optional `predictions.jsonl` to HF Hub."""
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = [
        CommitOperationAdd(
            path_in_repo=".eval_results/typed-decisions.yaml",
            path_or_fileobj=str(eval_yaml_path),
        )
    ]
    uploaded_paths = [".eval_results/typed-decisions.yaml"]
    if predictions_path is not None and predictions_path.is_file():
        ops.append(
            CommitOperationAdd(
                path_in_repo="eval/typed-decisions/predictions.jsonl",
                path_or_fileobj=str(predictions_path),
            )
        )
        uploaded_paths.append("eval/typed-decisions/predictions.jsonl")

    api = HfApi()
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        create_pr=create_pr,
        commit_message="Add LocalLLaMA/typed-decisions evaluation results",
        commit_description=(
            f"{mode} run: accuracy={summary['accuracy']:.4f}, "
            f"kl_from_gold={summary['kl_from_gold']:.4f}, "
            f"brier={summary['brier']:.4f}, ece={summary['ece']:.4f} "
            f"({summary['n_decisions']} decisions across {summary['n_cases']} cases)."
        ),
    )
    return {
        "repo_id": repo_id,
        "create_pr": create_pr,
        "uploaded_paths": uploaded_paths,
        "commit_url": getattr(commit, "commit_url", None),
        "pr_url": getattr(commit, "pr_url", None) or getattr(commit, "pull_request_url", None),
    }


def evaluate_pointer_typed_decisions(
    backend: PointerScoringBackend,
    *,
    out_dir: Path,
    model_name: str,
    temperature_cal: float = 1.0,
    mode: str = "general",
    user: str = "",
    notes: str = "",
    max_cases: int = 0,
    rows: Sequence[dict[str, Any]] | None = None,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Run `LocalLLaMA/typed-decisions` on a `PointerScoringBackend` and export artifacts."""
    if rows is None:
        loaded_rows, rev = load_typed_decisions_test_rows()
        rows_list = list(loaded_rows)
        revision = dataset_revision or rev
    else:
        rows_list = list(rows)
        revision = dataset_revision

    if max_cases > 0:
        rows_list = rows_list[:max_cases]

    items = typed_decisions_rows_to_pointer_items(
        rows_list, prompt_version=backend.prompt_format
    )
    prompts = [it.prompt for it in items]
    scored, latency = score_prompts_with_latency(backend, prompts)

    pred_probs_list: list[dict[str, float]] = []
    for item, sr in zip(items, scored, strict=True):
        probs = softmax_from_logp(sr.logp_vocab, temperature_cal)
        pred_probs_list.append(
            {
                opt_id: float(p_val)
                for opt_id, p_val in zip(item.prompt.canonical_option_ids, probs.tolist(), strict=True)
            }
        )

    summary, pred_rows = compute_typed_decisions_metrics(
        items, pred_probs_list, model_name=model_name
    )
    summary["dataset_revision"] = revision
    summary["temperature_cal"] = float(temperature_cal)
    summary["mode"] = mode
    summary["latency"] = latency

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    predictions_path = out_dir / "predictions.jsonl"
    eval_yaml_dir = out_dir / ".eval_results"
    eval_yaml_dir.mkdir(parents=True, exist_ok=True)
    eval_yaml_path = eval_yaml_dir / "typed-decisions.yaml"

    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8") as fh:
        for row in pred_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    resolved_notes = notes.strip() or (DEFAULT_ZERO_SHOT_NOTES if mode == "general" else "")
    yaml_text = build_typed_decisions_eval_yaml(
        summary,
        dataset_id=TYPED_DECISIONS_REPO,
        revision=revision,
        mode=mode,
        user=user,
        notes=resolved_notes,
    )
    eval_yaml_path.write_text(yaml_text, encoding="utf-8")

    return {
        "summary": summary,
        "results_path": str(results_path),
        "predictions_path": str(predictions_path),
        "eval_yaml_path": str(eval_yaml_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate PieDecision v2-Pointer on LocalLLaMA/typed-decisions and export HF .eval_results YAML"
    )
    p.add_argument(
        "--model-dir",
        required=True,
        help="Local merged BF16 pointer dir or HF Hub repo ID (e.g. letoan9319/PieDecision-2-2B)",
    )
    p.add_argument(
        "--repo-id",
        default="",
        help="Target HF model repo ID for --push-to-hub (defaults to --model-dir if owner/repo)",
    )
    p.add_argument("--out-dir", required=True, help="Output directory for results.json, predictions.jsonl, .eval_results/")
    p.add_argument("--temperature-cal", type=float, default=1.0)
    p.add_argument("--mode", choices=["general", "specialist"], default="general")
    p.add_argument("--user", default="", help="Optional HF username/org recorded in .eval_results YAML")
    p.add_argument("--notes", default="", help="Optional notes recorded in .eval_results YAML")
    p.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_POINTER_MAX_PROMPT_TOKENS)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-batch-tokens", type=int, default=16384)
    p.add_argument(
        "--device",
        choices=["auto", "tpu", "cuda", "cpu"],
        default="auto",
    )
    p.add_argument("--tpu-static-shapes", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tpu-seq-buckets", default=",".join(str(x) for x in DEFAULT_TPU_SEQ_BUCKETS))
    p.add_argument("--tpu-k-buckets", default=",".join(str(x) for x in DEFAULT_TPU_K_BUCKETS))
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--max-cases", type=int, default=0, help="Optional cap on test cases (0 = all 400)")
    p.add_argument("--push-to-hub", action="store_true", help="Upload .eval_results/typed-decisions.yaml & predictions.jsonl to --repo-id")
    p.add_argument("--create-pr", action="store_true", help="Open a PR instead of committing directly to main")
    p.add_argument("--dry-run", action="store_true", help="Do not upload even if --push-to-hub is passed")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device_prefer: AcceleratorPreference = args.device
    backend = PointerScoringBackend.from_pretrained(
        args.model_dir,
        max_prompt_tokens=args.max_prompt_tokens,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        truncate_state=True,
        compile_model=args.compile_model,
        device_prefer=device_prefer,
        static_shape_buckets=args.tpu_static_shapes,
        seq_buckets=parse_int_buckets(args.tpu_seq_buckets),
        k_buckets=parse_int_buckets(args.tpu_k_buckets),
    )

    model_label = args.repo_id.strip() or str(args.model_dir)
    out = evaluate_pointer_typed_decisions(
        backend,
        out_dir=Path(args.out_dir),
        model_name=model_label,
        temperature_cal=args.temperature_cal,
        mode=args.mode,
        user=args.user,
        notes=args.notes,
        max_cases=args.max_cases,
    )
    print(json.dumps(out["summary"], indent=2))
    print(f"\nSaved .eval_results YAML -> {out['eval_yaml_path']}")
    print(Path(out["eval_yaml_path"]).read_text(encoding="utf-8"))

    if args.push_to_hub and not args.dry_run:
        target_repo = args.repo_id.strip() or str(args.model_dir)
        push_res = push_typed_decisions_results_to_hub(
            repo_id=target_repo,
            eval_yaml_path=Path(out["eval_yaml_path"]),
            predictions_path=Path(out["predictions_path"]),
            summary=out["summary"],
            mode=args.mode,
            create_pr=args.create_pr,
        )
        print("PUSHED TO HUB:", json.dumps(push_res, indent=2))


if __name__ == "__main__":
    main()
