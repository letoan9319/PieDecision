"""Evaluator & Hugging Face `.eval_results/` exporter for `LocalLLaMA/typed-decisions`.

Implements exact metric parity with the official `LocalLLaMA/typed-decisions` scorer
(`bench/score_with_jobs.py` & `bench/submit_results.py`):
- 400 test cases (2,000 decisions across `agent_trace_observability`, `customer_service`,
  `invoice_processing`, and `security_incidents`).
- Metrics: `accuracy` (higher is better), `kl_from_gold` (lower), `brier` (lower),
  and 10-bin `ece` (lower).
- Exports `results.json`, `predictions.jsonl`, and Hugging Face `.eval_results/typed-decisions.yaml`.
"""

from __future__ import annotations

import datetime
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from piedecision.pointer_prompts import (
    POINTER_PROMPT_VERSION,
    PointerPrompt,
    evalsafe_row_to_pointer_prompt,
)

TYPED_DECISIONS_REPO = "LocalLLaMA/typed-decisions"
TYPED_DECISIONS_TEST_PARQUET = "all/test-00000-of-00001.parquet"
TYPED_DECISIONS_TASKS: tuple[str, ...] = ("accuracy", "kl_from_gold", "brier", "ece")
NOTE_SPECIALIST = (
    "Model was fitted/fine-tuned on this benchmark's train split; "
    "not comparable with zero-shot rows."
)


@dataclass(frozen=True)
class TypedDecisionItem:
    """One `(case_id, workflow, question_id)` decision paired with its gold distribution and prompt."""

    case_id: str
    workflow: str
    question_id: str
    question_type: str
    gold: dict[str, Any]
    prompt: PointerPrompt


def load_typed_decisions_test_rows(
    *,
    cache_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Download `LocalLLaMA/typed-decisions` (`all`, `test`) Parquet and return `(rows, revision_sha)`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    cache_str = str(cache_dir) if cache_dir is not None else None
    local_pq = hf_hub_download(
        TYPED_DECISIONS_REPO,
        TYPED_DECISIONS_TEST_PARQUET,
        repo_type="dataset",
        cache_dir=cache_str,
    )
    rows = pq.read_table(local_pq).to_pylist()
    revision: str | None = None
    try:
        info = HfApi().dataset_info(TYPED_DECISIONS_REPO)
        if getattr(info, "sha", None):
            revision = str(info.sha)
    except Exception:
        revision = None
    return rows, revision


def typed_decisions_rows_to_pointer_items(
    rows: Sequence[Mapping[str, Any]],
    *,
    prompt_version: str = POINTER_PROMPT_VERSION,
) -> list[TypedDecisionItem]:
    """Convert `LocalLLaMA/typed-decisions` case rows into flat `TypedDecisionItem` prompts."""
    items: list[TypedDecisionItem] = []
    for raw in rows:
        case_id = str(raw["id"])
        workflow = str(raw.get("workflow", "unknown"))
        state_obj = (
            json.loads(raw["state"]) if isinstance(raw["state"], str) else raw["state"]
        )
        questions_obj = (
            json.loads(raw["questions"])
            if isinstance(raw["questions"], str)
            else raw["questions"]
        )
        gold_obj = (
            json.loads(raw["gold"]) if isinstance(raw["gold"], str) else raw["gold"]
        )
        for qid, gq in gold_obj.items():
            q_spec = questions_obj[qid]
            pp = evalsafe_row_to_pointer_prompt(
                {
                    "question_instance_id": f"{case_id}__{qid}",
                    "kind": str(q_spec.get("type", gq.get("type", ""))),
                    "state_json": state_obj,
                    "question_json": q_spec,
                },
                prompt_version=prompt_version,
            )
            items.append(
                TypedDecisionItem(
                    case_id=case_id,
                    workflow=workflow,
                    question_id=str(qid),
                    question_type=str(gq["type"]),
                    gold=dict(gq),
                    prompt=pp,
                )
            )
    return items


def score_typed_decision_one(
    pred_probs: Mapping[str, float],
    gold: Mapping[str, Any],
) -> tuple[bool, float, float, float, dict[str, float]]:
    """Score one decision matching `LocalLLaMA/typed-decisions` `bench/score_with_jobs.py::score_one`."""
    gold_probs = gold["probabilities"]
    opts = list(gold_probs.keys())
    g = [float(gold_probs[o]) for o in opts]
    mapped_pred = dict(pred_probs)
    if str(gold.get("type", "")) == "noul":
        mapped_pred = {
            {"yes": "true", "no": "false"}.get(str(k), str(k)): float(v)
            for k, v in mapped_pred.items()
        }
    p = [float(mapped_pred.get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0.0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p, strict=True) if gi > 0.0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g, strict=True))
    return (am_p == am_g), kl, brier, max(p), dict(zip(opts, p, strict=True))


def _compute_10bin_ece(accs: Sequence[bool], confs: Sequence[float]) -> float:
    n = len(accs)
    if n == 0:
        return 0.0
    n_bins = 10
    bin_hits = [0] * n_bins
    bin_total = [0] * n_bins
    bin_conf = [0.0] * n_bins
    for ok, conf in zip(accs, confs, strict=True):
        b = min(max(int(conf * n_bins), 0), n_bins - 1)
        bin_total[b] += 1
        bin_hits[b] += int(ok)
        bin_conf[b] += conf
    ece = 0.0
    for b in range(n_bins):
        if bin_total[b]:
            ece += (bin_total[b] / n) * abs(bin_hits[b] / bin_total[b] - bin_conf[b] / bin_total[b])
    return ece


def compute_typed_decisions_metrics(
    items: Sequence[TypedDecisionItem],
    pred_probs_list: Sequence[Mapping[str, float]],
    *,
    model_name: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute official `LocalLLaMA/typed-decisions` summary metrics and `predictions.jsonl` rows."""
    if len(items) != len(pred_probs_list):
        raise ValueError(
            f"Length mismatch: {len(items)} items vs {len(pred_probs_list)} predictions"
        )
    if not items:
        raise ValueError("Cannot score empty typed-decisions list")

    accs: list[bool] = []
    kls: list[float] = []
    briers: list[float] = []
    confs: list[float] = []
    pred_rows: list[dict[str, Any]] = []
    case_ids: set[str] = set()

    by_type_buckets: dict[str, list[tuple[bool, float, float, float]]] = defaultdict(list)
    by_wf_buckets: dict[str, list[tuple[bool, float, float, float]]] = defaultdict(list)

    for item, raw_probs in zip(items, pred_probs_list, strict=True):
        ok, kl, brier, conf, norm_probs = score_typed_decision_one(raw_probs, item.gold)
        case_ids.add(item.case_id)
        accs.append(ok)
        kls.append(kl)
        briers.append(brier)
        confs.append(conf)
        by_type_buckets[item.question_type].append((ok, kl, brier, conf))
        by_wf_buckets[item.workflow].append((ok, kl, brier, conf))
        pred_rows.append(
            {
                "id": item.case_id,
                "workflow": item.workflow,
                "question": item.question_id,
                "type": item.question_type,
                "probabilities": norm_probs,
            }
        )

    def _agg(bucket: Sequence[tuple[bool, float, float, float]]) -> dict[str, Any]:
        b_accs = [x[0] for x in bucket]
        b_kls = [x[1] for x in bucket]
        b_briers = [x[2] for x in bucket]
        b_confs = [x[3] for x in bucket]
        nb = len(bucket)
        return {
            "n": nb,
            "accuracy": round(sum(b_accs) / nb, 6),
            "kl_from_gold": round(sum(b_kls) / nb, 6),
            "brier": round(sum(b_briers) / nb, 6),
            "ece": round(_compute_10bin_ece(b_accs, b_confs), 6),
        }

    n = len(accs)
    summary: dict[str, Any] = {
        "model": model_name,
        "dataset": TYPED_DECISIONS_REPO,
        "n_cases": len(case_ids),
        "n_decisions": n,
        "accuracy": sum(accs) / n,
        "kl_from_gold": sum(kls) / n,
        "brier": sum(briers) / n,
        "ece": _compute_10bin_ece(accs, confs),
        "by_type": {k: _agg(v) for k, v in sorted(by_type_buckets.items())},
        "by_workflow": {k: _agg(v) for k, v in sorted(by_wf_buckets.items())},
    }
    return summary, pred_rows


def build_typed_decisions_eval_yaml(
    summary: Mapping[str, Any],
    *,
    dataset_id: str = TYPED_DECISIONS_REPO,
    revision: str | None = None,
    mode: str = "general",
    date: str | None = None,
    source_url: str = f"https://huggingface.co/datasets/{TYPED_DECISIONS_REPO}",
    source_name: str = "Typed Decisions benchmark (zero-shot, PieDecision Pointer)",
    user: str = "",
    notes: str = "",
) -> str:
    """Build Hugging Face Hub `.eval_results/typed-decisions.yaml` for all 4 benchmark tasks."""
    missing = [t for t in TYPED_DECISIONS_TASKS if t not in summary]
    if missing:
        raise ValueError(f"Summary missing required task keys: {missing}")

    run_date = date or datetime.date.today().isoformat()
    resolved_notes = notes.strip()
    if mode == "specialist" and NOTE_SPECIALIST not in resolved_notes:
        resolved_notes = f"{NOTE_SPECIALIST} {resolved_notes}".strip()

    lines: list[str] = []
    for task_id in TYPED_DECISIONS_TASKS:
        val = round(float(summary[task_id]), 4)
        lines.extend(
            [
                "- dataset:",
                f"    id: {dataset_id}",
                f"    task_id: {task_id}",
            ]
        )
        if revision:
            lines.append(f"    revision: {revision}")
        lines.extend(
            [
                f"  value: {val}",
                f'  date: "{run_date}"',
                "  source:",
                f"    url: {source_url}",
                f"    name: {json.dumps(source_name)}",
            ]
        )
        if user.strip():
            lines.append(f"  user: {user.strip()}")
        if resolved_notes:
            lines.append(f"  notes: {json.dumps(resolved_notes)}")
    return "\n".join(lines) + "\n"
