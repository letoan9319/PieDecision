"""JevBench wire-format adapter, prompt deduplication, cascade evaluation, and gold metrics."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from piedecision.calibrate import apply_temperature
from piedecision.prompts import DEFAULT_CODES, RenderedPrompt, render_prompt
from piedecision.schema import (
    MAX_QUESTIONS_PER_REQUEST,
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    Question,
    ScoreLevel,
    ScoreQuestion,
)
from piedecision.serve import (
    CascadedDecisionService,
    CascadePolicy,
    DecisionService,
    ScoringResult,
)

EXTENDED_CODES: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True)
class UniqueJevBenchPrompt:
    """One unique (state, question) rendered under PieDecision A1 for batched vLLM scoring."""

    prompt_hash: str
    state_hash: str
    question_type: str
    user_prompt: str
    codes_by_option: tuple[str, ...]
    canonical_option_ids: tuple[str, ...]


def jevbench_question_to_piedecision(q: Mapping[str, Any]) -> Question:
    """Convert one JevBench wire question dict into a PieDecision Question schema.

    Preserves exact Choice option insertion order so JevBench representation-consistency
    (REP) option-permutation laws are evaluated authentically without hidden sorting.
    """
    q_type = q["type"]
    instructions = str(q["instructions"]).strip()
    if q_type == "noul":
        return NoulQuestion(type="noul", instructions=instructions)
    if q_type == "choice":
        criteria = q["criteria"]
        options = [
            ChoiceOption(id=str(opt_id), description=(str(desc).strip() or str(opt_id)))
            for opt_id, desc in criteria.items()
        ]
        return ChoiceQuestion(type="choice", instructions=instructions, options=options)
    if q_type == "score":
        criteria = q["criteria"]
        levels = [
            ScoreLevel(value=idx, description=(str(lvl).strip() or str(idx)))
            for idx, lvl in enumerate(criteria)
        ]
        return ScoreQuestion(type="score", instructions=instructions, levels=levels)
    raise ValueError(f"Unsupported JevBench question type: {q_type!r}")


def render_jevbench_prompt(
    state: Any,
    q: Mapping[str, Any],
    *,
    question_key: str = "",
) -> RenderedPrompt:
    """Render a JevBench (state, question) pair under PieDecision's exact a1-v1 contract."""
    pq = jevbench_question_to_piedecision(q)
    k = len(pq.canonical_option_ids())
    codes = DEFAULT_CODES if k <= len(DEFAULT_CODES) else EXTENDED_CODES
    return render_prompt(
        state,
        pq,
        permutation=0,
        seed=0,
        sample_id=question_key,
        shuffle_options=False,
        codes=codes,
    )


def scoring_result_to_jevbench_answer(
    q: Mapping[str, Any],
    result: ScoringResult,
    *,
    temperature_cal: float = 1.0,
) -> dict[str, Any]:
    """Convert raw ScoringResult (canonical order) into a calibrated JevBench wire answer."""
    probs = apply_temperature(result.logp_vocab, temperature_cal)
    q_type = q["type"]
    if q_type == "noul":
        return {"type": "noul", "noul": float(np.clip(probs[0], 0.0, 1.0))}
    if q_type == "choice":
        opt_ids = list(q["criteria"].keys())
        return {
            "type": "choice",
            "probabilities": {
                str(opt_id): float(p) for opt_id, p in zip(opt_ids, probs, strict=True)
            },
        }
    if q_type == "score":
        return {
            "type": "score",
            "probabilities": {str(idx): float(p) for idx, p in enumerate(probs)},
        }
    raise ValueError(f"Unsupported JevBench question type: {q_type!r}")


def make_jevbench_callable(
    service: DecisionService | CascadedDecisionService,
    *,
    tier: str = "auto",
) -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
    """Wrap a live DecisionService or CascadedDecisionService for `jevbench.from_callable`.

    Safely chunks requests exceeding DecisionRequest's 8-question schema cap while scoring
    every question independently.
    """

    def _ask(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        keys = list(questions.keys())
        wire_answers: dict[str, Any] = {}
        for start in range(0, len(keys), MAX_QUESTIONS_PER_REQUEST):
            chunk_keys = keys[start : start + MAX_QUESTIONS_PER_REQUEST]
            req_questions = {
                k: jevbench_question_to_piedecision(questions[k]) for k in chunk_keys
            }
            req = DecisionRequest(state=state, questions=req_questions)
            if isinstance(service, CascadedDecisionService):
                resp, _meta = service.decide(req, tier=tier)
            else:
                resp, _meta = service.decide(req)

            for k in chunk_keys:
                ans = resp.answers[k]
                if ans.type == "noul":
                    wire_answers[k] = {"type": "noul", "noul": float(ans.p_true)}
                elif ans.type == "choice":
                    wire_answers[k] = {
                        "type": "choice",
                        "probabilities": {oid: float(p) for oid, p in ans.probabilities.items()},
                    }
                else:
                    wire_answers[k] = {
                        "type": "score",
                        "probabilities": {lvl: float(p) for lvl, p in ans.probabilities.items()},
                    }
        return wire_answers

    return _ask


def collect_unique_jevbench_prompts(suite: str = "jevbench-240") -> list[UniqueJevBenchPrompt]:
    """Enumerate all unique PieDecision A1 prompts in a JevBench suite, grouped by state prefix.

    Grouping by `state_hash` ensures consecutive prompts share identical `<state_json>` prefixes
    for maximal vLLM Automatic Prefix Caching hit rates.
    """
    import jevbench as jb

    seen: dict[str, UniqueJevBenchPrompt] = {}

    def _collector(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        state_json = json.dumps(state, ensure_ascii=False, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode("utf-8")).hexdigest()[:16]
        answers: dict[str, Any] = {}
        for q_key, q in questions.items():
            rp = render_jevbench_prompt(state, q, question_key=q_key)
            if rp.prompt_hash not in seen:
                seen[rp.prompt_hash] = UniqueJevBenchPrompt(
                    prompt_hash=rp.prompt_hash,
                    state_hash=state_hash,
                    question_type=str(q["type"]),
                    user_prompt=rp.user_prompt,
                    codes_by_option=tuple(rp.codes_by_option),
                    canonical_option_ids=tuple(rp.canonical_option_ids),
                )
            q_type = q["type"]
            if q_type == "noul":
                answers[q_key] = {"type": "noul", "noul": 0.5}
            elif q_type == "choice":
                opts = list(q["criteria"].keys())
                p = 1.0 / len(opts)
                answers[q_key] = {"type": "choice", "probabilities": {o: p for o in opts}}
            else:
                n_lvl = len(q["criteria"])
                p = 1.0 / n_lvl
                answers[q_key] = {
                    "type": "score",
                    "probabilities": {str(i): p for i in range(n_lvl)},
                }
        return answers

    model = jb.from_callable(_collector, name=f"collector-{suite}")
    jb.evaluate(model, suite=suite, cache=False, bootstrap=0, progress=False)
    return sorted(seen.values(), key=lambda x: (x.state_hash, len(x.user_prompt), x.prompt_hash))


def make_cached_jevbench_callable(
    score_lookup: Mapping[str, ScoringResult],
    *,
    temperature_cal: float = 1.0,
    temperature_by_type: Mapping[str, float] | None = None,
) -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
    """Build a JevBench callable backed by pre-scored raw vocab logprobs keyed by prompt_hash."""

    def _ask(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for q_key, q in questions.items():
            rp = render_jevbench_prompt(state, q, question_key=q_key)
            if rp.prompt_hash not in score_lookup:
                raise KeyError(
                    f"Missing pre-scored prompt_hash={rp.prompt_hash} for question {q_key!r}"
                )
            res = score_lookup[rp.prompt_hash]
            q_type = str(q["type"])
            t_eff = (
                float(temperature_by_type[q_type])
                if temperature_by_type and q_type in temperature_by_type
                else float(temperature_cal)
            )
            answers[q_key] = scoring_result_to_jevbench_answer(
                q, res, temperature_cal=t_eff
            )
        return answers

    return _ask


def make_cascade_jevbench_callable(
    tiny_lookup: Mapping[str, ScoringResult],
    standard_lookup: Mapping[str, ScoringResult],
    *,
    policy: CascadePolicy,
    tiny_temperature_cal: float = 1.0,
    standard_temperature_cal: float = 1.0,
) -> tuple[Callable[[Any, dict[str, Any]], dict[str, Any]], dict[str, Any]]:
    """Build an Auto Cascade (`Tiny -> Standard`) JevBench callable with live routing stats."""
    stats: dict[str, Any] = {
        "total_questions": 0,
        "tiny_accepted": 0,
        "standard_escalated": 0,
        "by_type": {
            "noul": {"total": 0, "tiny": 0, "standard": 0},
            "choice": {"total": 0, "tiny": 0, "standard": 0},
            "score": {"total": 0, "tiny": 0, "standard": 0},
        },
        "unique_prompt_tier": {},
    }

    def _ask(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for q_key, q in questions.items():
            rp = render_jevbench_prompt(state, q, question_key=q_key)
            h = rp.prompt_hash
            if h not in tiny_lookup or h not in standard_lookup:
                raise KeyError(f"Missing prompt_hash={h} in tiny/standard lookups for {q_key!r}")
            q_type = str(q["type"])
            t_res = tiny_lookup[h]
            t_probs = apply_temperature(t_res.logp_vocab, tiny_temperature_cal)
            accept_tiny = policy.accepts_tiny(q_type, t_probs, t_res.valid_mass)

            stats["total_questions"] += 1
            stats["by_type"][q_type]["total"] += 1
            if accept_tiny:
                stats["tiny_accepted"] += 1
                stats["by_type"][q_type]["tiny"] += 1
                stats["unique_prompt_tier"][h] = "tiny"
                answers[q_key] = scoring_result_to_jevbench_answer(
                    q, t_res, temperature_cal=tiny_temperature_cal
                )
            else:
                stats["standard_escalated"] += 1
                stats["by_type"][q_type]["standard"] += 1
                stats["unique_prompt_tier"][h] = "standard"
                answers[q_key] = scoring_result_to_jevbench_answer(
                    q, standard_lookup[h], temperature_cal=standard_temperature_cal
                )
        return answers

    return _ask, stats


def compute_jevbench_gold_metrics(
    report_dict: Mapping[str, Any],
    gold_by_case: Mapping[str, Mapping[str, Any]],
    questions_by_case: Mapping[str, Mapping[str, Any]],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact JevBench leaderboard gold metrics (accuracy, Brier, log_loss, gold_prob).

    Matches `JevBench/jevbench` (`bench/analysis/site_data.py` & `data/leaderboard.jsonl`)
    to 6 decimal places over base-case answers whose gold label is not `"unknown"`.
    """
    bases = report_dict["result"]["bases"]
    accs: list[float] = []
    briers: list[float] = []
    log_losses: list[float] = []
    gold_probs: list[float] = []
    by_type_raw: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"acc": [], "brier": [], "log_loss": [], "gold_prob": []}
    )

    for cid, base_entry in bases.items():
        base_answers = base_entry.get("base", {})
        case_gold = gold_by_case.get(cid, {})
        case_qs = questions_by_case.get(cid, {})
        for qid, g in case_gold.items():
            if g == "unknown" or qid not in base_answers:
                continue
            p_map: Mapping[str, float] = base_answers[qid]
            q_type = str(case_qs[qid]["type"])
            gold_key = ("true" if g is True else "false") if q_type == "noul" else str(g)
            top = max(p_map.values())
            winners = [opt for opt, val in p_map.items() if abs(val - top) <= 1e-9]
            acc_val = (1.0 / len(winners)) if gold_key in winners else 0.0
            brier_val = sum(
                (float(val) - (1.0 if opt == gold_key else 0.0)) ** 2
                for opt, val in p_map.items()
            )
            p_gold = float(p_map[gold_key])
            ll_val = -math.log(max(p_gold, eps))

            accs.append(acc_val)
            briers.append(brier_val)
            log_losses.append(ll_val)
            gold_probs.append(p_gold)
            by_type_raw[q_type]["acc"].append(acc_val)
            by_type_raw[q_type]["brier"].append(brier_val)
            by_type_raw[q_type]["log_loss"].append(ll_val)
            by_type_raw[q_type]["gold_prob"].append(p_gold)

    n = len(accs)
    if n == 0:
        raise ValueError("No known gold answers matched report bases")

    by_type: dict[str, dict[str, float | int]] = {}
    for q_type, buckets in sorted(by_type_raw.items()):
        cnt = len(buckets["acc"])
        by_type[q_type] = {
            "n": cnt,
            "accuracy": sum(buckets["acc"]) / cnt,
            "brier": sum(buckets["brier"]) / cnt,
            "log_loss": sum(buckets["log_loss"]) / cnt,
            "gold_prob": sum(buckets["gold_prob"]) / cnt,
        }

    return {
        "n": n,
        "accuracy": sum(accs) / n,
        "brier": sum(briers) / n,
        "log_loss": sum(log_losses) / n,
        "gold_prob": sum(gold_probs) / n,
        "by_type": by_type,
    }
