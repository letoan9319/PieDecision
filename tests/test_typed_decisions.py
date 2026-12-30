"""Unit tests for LocalLLaMA/typed-decisions evaluation & HF .eval_results YAML export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piedecision.serve import ScoringResult
from piedecision.typed_decisions_eval import (
    TYPED_DECISIONS_REPO,
    build_typed_decisions_eval_yaml,
    compute_typed_decisions_metrics,
    score_typed_decision_one,
    typed_decisions_rows_to_pointer_items,
)


def _sample_typed_decisions_rows() -> list[dict[str, Any]]:
    return [
        {
            "id": "customer_service_000001",
            "workflow": "customer_service",
            "split": "test",
            "state": json.dumps({"ticket": "Customer was billed twice for invoice #42."}),
            "questions": json.dumps(
                {
                    "action": {
                        "type": "choice",
                        "instructions": "Which action should support take?",
                        "criteria": {
                            "refund": "Issue a duplicate charge refund.",
                            "close": "Close ticket without refund.",
                            "escalate": "Escalate to fraud team.",
                        },
                    },
                    "needs_review": {
                        "type": "noul",
                        "instructions": "This ticket requires human review.",
                        "criteria": {
                            "false": "No human review needed.",
                            "true": "A human reviewer must check this.",
                        },
                    },
                    "severity": {
                        "type": "score",
                        "instructions": "Rate billing severity.",
                        "criteria": [
                            "None",
                            "Low",
                            "Medium",
                            "High",
                        ],
                    },
                }
            ),
            "gold": json.dumps(
                {
                    "action": {
                        "type": "choice",
                        "probabilities": {"refund": 0.80, "close": 0.10, "escalate": 0.10},
                    },
                    "needs_review": {
                        "type": "noul",
                        "probabilities": {"false": 0.25, "true": 0.75},
                    },
                    "severity": {
                        "type": "score",
                        "probabilities": {"0": 0.05, "1": 0.15, "2": 0.60, "3": 0.20},
                    },
                }
            ),
        }
    ]


def test_score_typed_decision_one_matches_official_formula_and_yes_no_alias() -> None:
    gold_noul = {"type": "noul", "probabilities": {"false": 0.25, "true": 0.75}}
    ok, kl, brier, conf, norm = score_typed_decision_one({"yes": 0.75, "no": 0.25}, gold_noul)
    assert ok is True
    assert abs(kl) < 1e-12
    assert abs(brier) < 1e-12
    assert abs(conf - 0.75) < 1e-12
    assert norm == {"false": 0.25, "true": 0.75}

    # Unnormalized/zero prediction falls back to uniform cleanly without NaN
    ok_u, kl_u, brier_u, conf_u, norm_u = score_typed_decision_one({}, gold_noul)
    assert ok_u is False
    assert math.isfinite(kl_u) and kl_u > 0.0
    assert abs(brier_u - ((0.5 - 0.25) ** 2 + (0.5 - 0.75) ** 2)) < 1e-12
    assert abs(conf_u - 0.5) < 1e-12
    assert norm_u == {"false": 0.5, "true": 0.5}


def test_typed_decisions_prompts_metrics_and_hf_eval_yaml() -> None:
    rows = _sample_typed_decisions_rows()
    items = typed_decisions_rows_to_pointer_items(rows, prompt_version="p2-v1")
    assert len(items) == 3

    by_qid = {it.question_id: it for it in items}
    assert by_qid["action"].prompt.canonical_option_ids == ["refund", "close", "escalate"]
    assert by_qid["needs_review"].prompt.canonical_option_ids == ["true", "false"]
    # Custom noul criteria descriptions preserved verbatim!
    assert by_qid["needs_review"].prompt.displayed_option_descriptions == [
        "A human reviewer must check this.",
        "No human review needed.",
    ]
    assert by_qid["severity"].prompt.canonical_option_ids == ["0", "1", "2", "3"]

    preds = [
        {"refund": 0.80, "close": 0.10, "escalate": 0.10},  # exact match
        {"true": 0.75, "false": 0.25},  # exact match
        {"0": 0.05, "1": 0.15, "2": 0.60, "3": 0.20},  # exact match
    ]
    summary, pred_rows = compute_typed_decisions_metrics(
        items, preds, model_name="letoan9319/PieDecision-2-2B"
    )
    assert summary["n_cases"] == 1
    assert summary["n_decisions"] == 3
    assert summary["accuracy"] == 1.0
    assert summary["kl_from_gold"] < 1e-12
    assert summary["brier"] < 1e-12
    assert len(pred_rows) == 3
    assert set(summary["by_type"].keys()) == {"choice", "noul", "score"}
    assert "customer_service" in summary["by_workflow"]

    yaml_text = build_typed_decisions_eval_yaml(
        summary,
        revision="abc123def456",
        mode="general",
        date="2026-12-30",
        user="letoan9319",
        notes="Zero-shot PieDecision 2 2B run.",
    )
    assert f"id: {TYPED_DECISIONS_REPO}" in yaml_text
    for task_id in ("accuracy", "kl_from_gold", "brier", "ece"):
        assert f"task_id: {task_id}" in yaml_text
    assert "revision: abc123def456" in yaml_text
    assert "user: letoan9319" in yaml_text
    assert 'date: "2026-12-30"' in yaml_text


def test_eval_typed_decisions_script_end_to_end_and_hub_push_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub
    from scripts.eval_typed_decisions import (
        evaluate_pointer_typed_decisions,
        push_typed_decisions_results_to_hub,
    )

    class _FakePointerBackend:
        prompt_format = "p2-v1"
        batch_size = 8
        device = type("Dev", (), {"type": "cpu"})()

        def score_pointer_batch(self, prompts: list[Any]) -> list[ScoringResult]:
            out: list[ScoringResult] = []
            for pp in prompts:
                k = len(pp.canonical_option_ids)
                logits = np.zeros(k, dtype=np.float32)
                logits[0] = 1.5
                logp = logits - np.log(np.sum(np.exp(logits)))
                out.append(ScoringResult(logp_vocab=logp, valid_mass=1.0))
            return out

    out_dir = tmp_path / "td_out"
    res = evaluate_pointer_typed_decisions(
        _FakePointerBackend(),  # type: ignore[arg-type]
        out_dir=out_dir,
        model_name="letoan9319/PieDecision-2-2B",
        rows=_sample_typed_decisions_rows(),
        dataset_revision="deadbeef",
        user="letoan9319",
    )
    assert Path(res["results_path"]).is_file()
    assert Path(res["predictions_path"]).is_file()
    assert Path(res["eval_yaml_path"]).is_file()

    # Verify push_typed_decisions_results_to_hub builds exact CommitOperationAdd entries
    captured: dict[str, Any] = {}

    class _FakeApi:
        def create_commit(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return type("Commit", (), {"commit_url": "https://huggingface.co/commit/1", "pr_url": None})()

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    push_res = push_typed_decisions_results_to_hub(
        repo_id="letoan9319/PieDecision-2-2B",
        eval_yaml_path=Path(res["eval_yaml_path"]),
        predictions_path=Path(res["predictions_path"]),
        summary=res["summary"],
        create_pr=False,
    )
    assert push_res["uploaded_paths"] == [
        ".eval_results/typed-decisions.yaml",
        "eval/typed-decisions/predictions.jsonl",
    ]
    assert captured["repo_id"] == "letoan9319/PieDecision-2-2B"
    assert captured["repo_type"] == "model"
    assert captured["create_pr"] is False
    assert len(captured["operations"]) == 2
