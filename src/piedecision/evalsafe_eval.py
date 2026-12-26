"""Adapter and evaluator for TypeSafe AI EvalSafe (`typesafeAI/evalsafe-customer-service`)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from piedecision.calibrate import apply_temperature
from piedecision.prompts import DEFAULT_CODES, RenderedPrompt, render_prompt
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)
from piedecision.scoring import total_variation_distance
from piedecision.serve import ScoringResult

EXTENDED_CODES: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def evalsafe_row_to_rendered_prompt(row: Mapping[str, Any]) -> RenderedPrompt:
    """Convert one `typesafeAI/evalsafe-*` questions.parquet row into a PieDecision a1-v1 prompt.

    Preserves custom Noul criteria descriptions (`true`/`false`), exact Choice option order,
    and 0-indexed Score levels.
    """
    q = json.loads(row["question_json"]) if isinstance(row["question_json"], str) else row["question_json"]
    state = json.loads(row["state_json"]) if isinstance(row["state_json"], str) else row["state_json"]
    q_type = str(q.get("type", row.get("kind")))
    instructions = str(q["instructions"]).strip()
    qid = str(row.get("question_instance_id", ""))

    noul_desc: dict[str, str] | None = None
    if q_type == "noul":
        pq: Any = NoulQuestion(type="noul", instructions=instructions)
        crit = q.get("criteria")
        if isinstance(crit, dict) and "true" in crit and "false" in crit:
            noul_desc = {
                "true": str(crit["true"]).strip() or "True",
                "false": str(crit["false"]).strip() or "False",
            }
    elif q_type == "choice":
        crit = q["criteria"]
        opts = [
            ChoiceOption(id=str(oid), description=(str(desc).strip() or str(oid)))
            for oid, desc in crit.items()
        ]
        pq = ChoiceQuestion(type="choice", instructions=instructions, options=opts)
    elif q_type == "score":
        crit = q["criteria"]
        lvls = [
            ScoreLevel(value=idx, description=(str(desc).strip() or str(idx)))
            for idx, desc in enumerate(crit)
        ]
        pq = ScoreQuestion(type="score", instructions=instructions, levels=lvls)
    else:
        raise ValueError(f"Unsupported EvalSafe question type: {q_type!r}")

    k = len(pq.canonical_option_ids())
    codes = DEFAULT_CODES if k <= len(DEFAULT_CODES) else EXTENDED_CODES
    return render_prompt(
        state,
        pq,
        permutation=0,
        seed=0,
        sample_id=qid,
        shuffle_options=False,
        codes=codes,
        noul_descriptions=noul_desc,
    )


def _normalize_modal_answer(answer_json: Any, kind: str) -> str | None:
    if answer_json is None:
        return None
    if isinstance(answer_json, str):
        raw = answer_json.strip()
        if not raw or raw == "null":
            return None
        try:
            val = json.loads(raw)
        except Exception:
            val = raw
    else:
        val = answer_json
    if val is None:
        return None
    if kind == "noul":
        if isinstance(val, bool):
            return "true" if val else "false"
        low = str(val).strip().lower()
        return low if low in ("true", "false") else None
    return str(val)


def extract_reference_probs(
    ref_obj: Mapping[str, Any] | None,
    canonical_option_ids: Sequence[str],
) -> np.ndarray | None:
    """Extract reference probability vector aligned to `canonical_option_ids`, or None if unanswered."""
    if not isinstance(ref_obj, Mapping):
        return None
    if ref_obj.get("status") != "answered":
        return None
    probs_list = ref_obj.get("probabilities")
    if not probs_list:
        return None
    pmap: dict[str, float] = {}
    for entry in probs_list:
        opt = str(entry["option"])
        pmap[opt] = float(entry["probability"])
    if not all(oid in pmap for oid in canonical_option_ids):
        return None
    arr = np.array([pmap[oid] for oid in canonical_option_ids], dtype=np.float64)
    total = float(np.sum(arr))
    if total <= 0.0 or not math.isfinite(total):
        return None
    return arr / total


def compute_evalsafe_metrics(
    rows: Sequence[Mapping[str, Any]],
    score_by_id: Mapping[str, ScoringResult],
    *,
    temperature_cal: float = 1.0,
    temperature_by_type: Mapping[str, float] | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare PieDecision predictions against EvalSafe `consensus`, `openai`, and `anthropic` refs."""
    references = ("consensus", "openai", "anthropic")
    by_ref_out: dict[str, Any] = {}

    for ref_name in references:
        agrees: list[float] = []
        brier_soft: list[float] = []
        brier_hard: list[float] = []
        tvs: list[float] = []
        lls: list[float] = []
        by_kind: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"agree": [], "brier_soft": [], "brier_hard": [], "tv": [], "ll": []}
        )

        for row in rows:
            qid = str(row["question_instance_id"])
            if qid not in score_by_id:
                continue
            kind = str(row["kind"])
            if "canonical_option_ids" in row:
                opt_ids = list(row["canonical_option_ids"])
            else:
                opt_ids = evalsafe_row_to_rendered_prompt(row).canonical_option_ids

            ref_obj = row.get(ref_name)
            p_ref = extract_reference_probs(ref_obj, opt_ids)
            if p_ref is None:
                continue

            sr = score_by_id[qid]
            t_eff = (
                float(temperature_by_type[kind])
                if temperature_by_type and kind in temperature_by_type
                else float(temperature_cal)
            )
            p_mod = apply_temperature(sr.logp_vocab, t_eff)

            modal_ans = _normalize_modal_answer(ref_obj.get("answer_json"), kind)
            if modal_ans is not None and modal_ans in opt_ids:
                ref_idx = opt_ids.index(modal_ans)
            else:
                ref_idx = int(np.argmax(p_ref))

            mod_top = float(np.max(p_mod))
            winners = [i for i, v in enumerate(p_mod) if abs(float(v) - mod_top) <= 1e-9]
            agree_val = (1.0 / len(winners)) if ref_idx in winners else 0.0
            bs_soft = float(np.sum((p_mod - p_ref) ** 2))
            one_hot = np.zeros_like(p_mod)
            one_hot[ref_idx] = 1.0
            bs_hard = float(np.sum((p_mod - one_hot) ** 2))
            tv_val = total_variation_distance(p_mod, p_ref)
            ll_val = -math.log(max(float(p_mod[ref_idx]), eps))

            agrees.append(agree_val)
            brier_soft.append(bs_soft)
            brier_hard.append(bs_hard)
            tvs.append(tv_val)
            lls.append(ll_val)
            by_kind[kind]["agree"].append(agree_val)
            by_kind[kind]["brier_soft"].append(bs_soft)
            by_kind[kind]["brier_hard"].append(bs_hard)
            by_kind[kind]["tv"].append(tv_val)
            by_kind[kind]["ll"].append(ll_val)

        n = len(agrees)
        kind_summary: dict[str, Any] = {}
        for k, b in sorted(by_kind.items()):
            cnt = len(b["agree"])
            kind_summary[k] = {
                "n": cnt,
                "agreement": sum(b["agree"]) / cnt,
                "brier_vs_ref_probs": sum(b["brier_soft"]) / cnt,
                "brier_vs_modal": sum(b["brier_hard"]) / cnt,
                "tv_vs_ref": sum(b["tv"]) / cnt,
                "log_loss": sum(b["ll"]) / cnt,
            }

        by_ref_out[ref_name] = {
            "n": n,
            "agreement": (sum(agrees) / n) if n else None,
            "brier_vs_ref_probs": (sum(brier_soft) / n) if n else None,
            "brier_vs_modal": (sum(brier_hard) / n) if n else None,
            "tv_vs_ref": (sum(tvs) / n) if n else None,
            "log_loss": (sum(lls) / n) if n else None,
            "by_kind": kind_summary,
        }

    return {"by_reference": by_ref_out}
