"""PieDecision v2.3 clean dataset builder (template-free, direct sample & teacher cleaning).

Builds `train_v2_3_clean.jsonl` without generating synthetic text templates:
1. Direct row-by-row cleaning of `pure10k`:
   - Deduplicates repeated synthetic template clones in `rule` (`seen_*`) and `teacher_only_kd`
     (`v12_prose_*`) families by normalized ID-stripped state (1 representative per unique state).
   - Audits every base row against the bundled `Qwen/Qwen3.8-27B` teacher log-probs:
     * Embeds verified soft `teacher_logp` directly inline when `argmax(teacher) == gold_id`.
     * Strips wrong 27B teacher labels directly (`metadata["teacher_dropped"] = True`) when
       `argmax(teacher) != gold_id`.
     * Drops severely ambiguous subjective score rows (`sst5`/`stsb`/`yelp` where `|t - g| >= 2`).
   - Preserves surviving `pure10k` coupled pairs whose base survived; converts surviving
     `marginal_event` probes into label-free `probe_only=True` (`gold_id=None`) consistency probes
     so they learn continuous marginal projection (`JSD + Smooth-TV`) without conflicting hard CE.
2. Appends clean, human-authored public non-gated HF gold splits (train only, zero benchmark overlap):
   - `nvidia/HelpSteer2` (5-attribute human rubric scores 0..4 -> Score)
   - `ehovy/race:high` (long-context reading comprehension -> 4-way Choice)
   - `facebook/anli` (r1..r3 adversarial NLI -> 3-way Choice + hard Noul)
   - `aps/super_glue:multirc` (long-context multi-sentence QA -> Noul)
   - `google/boolq` (Wikipedia passage QA -> Noul)
3. Adds strictly template-free option-set transforms on real public rows (`subset_renorm` on real
   Choice options and `partition_merge` on real Score rubric levels — zero synthetic sentences).

Strictly excludes JevBench, TypeSafe EvalSafe, XNLI, Belebele, and all dev/cal/policy/test splits.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from piedecision.data import (
    DataLeakageError,
    audit_split_leakage,
    normalize_state_fingerprint,
    save_dataset_jsonl,
)
from piedecision.dataset_v1_2 import _normalize_text, _stratified_pick
from piedecision.distill import derive_partner_teacher_logp
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
    SplitName,
)

EXCLUDED_BENCHMARKS = (
    "JevBench/jevbench",
    "typesafeAI/evalsafe-*",
    "facebook/xnli",
    "facebook/belebele",
)

_TEMPLATE_CLONE_SOURCES = frozenset({"rule", "teacher_only_kd"})
_SUBJECTIVE_SCORE_SOURCES = frozenset({"sst5_gold", "stsb_gold", "yelp_gold"})

_HELPSTEER2_RUBRICS: dict[str, tuple[str, list[str]]] = {
    "helpfulness": (
        "Rate how helpful and actionable the assistant's response is for the user's prompt.",
        [
            "Completely unhelpful, refuses unnecessarily, or misses the prompt entirely",
            "Minimally helpful; vague, incomplete, or leaves key user needs unaddressed",
            "Moderately helpful; partially answers the prompt with noticeable gaps",
            "Helpful; addresses the prompt clearly with useful details",
            "Exceptionally helpful; thorough, actionable, and directly solves the user's goal",
        ],
    ),
    "correctness": (
        "Rate the factual and logical correctness of the assistant's response relative to the prompt.",
        [
            "Severely incorrect, fabricated, or fundamentally flawed",
            "Contains major factual or logical errors undermining the answer",
            "Mixed accuracy; core idea partly right but has notable mistakes or omissions",
            "Mostly accurate with only minor imprecisions",
            "Fully accurate, logically sound, and free of factual errors",
        ],
    ),
    "coherence": (
        "Rate how clear, well-structured, and internally consistent the assistant's response is.",
        [
            "Incoherent, contradictory, or unreadable",
            "Poorly structured or confusing with weak transitions",
            "Understandable overall but somewhat disorganized or uneven",
            "Clear, well-organized, and consistent throughout",
            "Exceptionally lucid, tightly structured, and effortless to follow",
        ],
    ),
    "complexity": (
        "Rate the intellectual depth and domain expertise reflected in the assistant's response.",
        [
            "Trivial, overly simplistic, or generic basic phrasing",
            "Elementary explanation accessible to anyone with minimal detail",
            "Moderate depth with standard domain terminology",
            "Substantial technical depth requiring domain familiarity",
            "Expert-level rigor, nuanced analysis, and specialized sophistication",
        ],
    ),
    "verbosity": (
        "Rate the level of verbosity and length elaboration in the assistant's response.",
        [
            "Extremely terse or one-phrase minimal answer",
            "Brief and concise with little extra elaboration",
            "Balanced length covering essential points without excess",
            "Detailed and expansive with substantial elaboration",
            "Very verbose, lengthy, and heavily padded with extra commentary",
        ],
    ),
}

_ANLI_CUSTOM_NOUL_DESCS: tuple[dict[str, str], ...] = (
    {
        "true": "Supported — the premise logically entails the hypothesis.",
        "false": "Not supported — the hypothesis is unconfirmed or contradicted by the premise.",
    },
    {
        "true": "Yes, the claim necessarily follows from the stated facts.",
        "false": "No, the stated facts either contradict or fail to establish the claim.",
    },
    {
        "true": "Entailed by the context without unsupported assumptions.",
        "false": "Neutral or contradicted relative to the provided context.",
    },
)

_QA_CUSTOM_NOUL_DESCS: tuple[dict[str, str], ...] = (
    {
        "true": "Yes — the passage supports this answer.",
        "false": "No — the passage contradicts or does not support this answer.",
    },
    {
        "true": "Correct according to the provided passage.",
        "false": "Incorrect or unsupported according to the provided passage.",
    },
)


@dataclass(frozen=True)
class V2PublicGoldSources:
    """Raw train-split rows fetched from clean, non-gated public HF gold datasets."""

    boolq_train: list[dict[str, Any]]
    anli_train: list[dict[str, Any]]
    multirc_train: list[dict[str, Any]]
    race_train: list[dict[str, Any]]
    helpsteer2_train: list[dict[str, Any]]
    provenance: dict[str, Any]


def fetch_v2_public_gold_sources(
    cache_dir: Path | None = None,
    *,
    only_helpsteer2: bool = False,
) -> V2PublicGoldSources:
    """Download public train-only Parquet/JSONL splits via `huggingface_hub`."""
    from huggingface_hub import hf_hub_download

    cache_str = str(cache_dir) if cache_dir is not None else None

    def _read_parquet(repo_id: str, filename: str) -> list[dict[str, Any]]:
        local_path = hf_hub_download(
            repo_id, filename, repo_type="dataset", cache_dir=cache_str
        )
        return pq.read_table(local_path).to_pylist()

    hs_path = Path(
        hf_hub_download(
            "nvidia/HelpSteer2", "train.jsonl.gz", repo_type="dataset", cache_dir=cache_str
        )
    )
    with gzip.open(hs_path, "rt", encoding="utf-8") as fh:
        hs_tr = [json.loads(line) for line in fh if line.strip()]

    if only_helpsteer2:
        return V2PublicGoldSources(
            boolq_train=[],
            anli_train=[],
            multirc_train=[],
            race_train=[],
            helpsteer2_train=hs_tr,
            provenance={
                "nvidia/HelpSteer2": {"train": len(hs_tr)},
                "excluded_ood_benchmarks": list(EXCLUDED_BENCHMARKS),
            },
        )

    boolq_tr = _read_parquet("google/boolq", "data/train-00000-of-00001.parquet")
    anli_r1 = _read_parquet("facebook/anli", "plain_text/train_r1-00000-of-00001.parquet")
    anli_r2 = _read_parquet("facebook/anli", "plain_text/train_r2-00000-of-00001.parquet")
    anli_r3 = _read_parquet("facebook/anli", "plain_text/train_r3-00000-of-00001.parquet")
    anli_tr = anli_r1 + anli_r2 + anli_r3
    multirc_tr = _read_parquet("aps/super_glue", "multirc/train-00000-of-00001.parquet")
    race_tr = _read_parquet("ehovy/race", "high/train-00000-of-00001.parquet")

    return V2PublicGoldSources(
        boolq_train=boolq_tr,
        anli_train=anli_tr,
        multirc_train=multirc_tr,
        race_train=race_tr,
        helpsteer2_train=hs_tr,
        provenance={
            "google/boolq": {"train": len(boolq_tr)},
            "facebook/anli": {
                "train_r1": len(anli_r1),
                "train_r2": len(anli_r2),
                "train_r3": len(anli_r3),
            },
            "aps/super_glue:multirc": {"train": len(multirc_tr)},
            "ehovy/race:high": {"train": len(race_tr)},
            "nvidia/HelpSteer2": {"train": len(hs_tr)},
            "excluded_ood_benchmarks": list(EXCLUDED_BENCHMARKS),
        },
    )


def _question_text(raw_q: str) -> str:
    q = _normalize_text(raw_q, max_chars=400)
    if not q:
        return ""
    if not q.endswith("?"):
        q = q + "?"
    return q[0].upper() + q[1:]


def _short_fp(state: Any) -> str:
    return normalize_state_fingerprint(state)


def _register_if_fresh(state: Any, excluded_fps: set[str]) -> bool:
    fp = _short_fp(state)
    if fp in excluded_fps:
        return False
    excluded_fps.add(fp)
    return True


def _template_clone_key(sample: DecisionSample) -> tuple[str, str, str, str]:
    """Normalize numeric IDs out of rule/prose states to identify exact template clones."""
    raw_state = json.dumps(sample.state, ensure_ascii=False, sort_keys=True)
    stripped = re.sub(r"\d+", "N", raw_state)
    return (
        sample.schema_family,
        sample.state_lang,
        str(sample.gold_id),
        stripped,
    )


def _clean_base_samples_and_teachers(
    base_samples: Sequence[DecisionSample],
    teacher_logp_map: Mapping[str, Sequence[float]] | None = None,
    *,
    dedup_template_clones: bool = True,
    max_clones_per_template: int = 1,
    drop_severe_subjective_score_mismatch: bool = True,
    convert_marginal_probes_to_probe_only: bool = True,
) -> tuple[list[DecisionSample], dict[str, int]]:
    """Directly clean base pure10k rows: deduplicate clones, strip wrong 27B teachers, clean probes."""
    t_map = teacher_logp_map or {}
    stats: dict[str, int] = {
        "base_in": len(base_samples),
        "dropped_template_clones": 0,
        "dropped_severe_score_mismatch": 0,
        "dropped_orphan_pairs": 0,
        "teacher_verified_inline": 0,
        "teacher_wrong_stripped": 0,
        "marginal_probes_converted_probe_only": 0,
    }

    base_rows = [s for s in base_samples if not isinstance((s.metadata or {}).get("b2_pair"), dict)]
    pair_rows = [s for s in base_samples if isinstance((s.metadata or {}).get("b2_pair"), dict)]

    seen_clones: Counter[tuple[str, str, str, str]] = Counter()
    kept_bases: list[DecisionSample] = []
    verified_teachers: dict[str, list[float]] = {}

    for s in base_rows:
        if dedup_template_clones and str(s.gold_source) in _TEMPLATE_CLONE_SOURCES:
            ckey = _template_clone_key(s)
            if seen_clones[ckey] >= max_clones_per_template:
                stats["dropped_template_clones"] += 1
                continue
            seen_clones[ckey] += 1

        meta = dict(s.metadata or {})
        raw_t = t_map.get(s.sample_id)
        if raw_t is None and isinstance(meta.get("teacher_logp"), list):
            raw_t = meta["teacher_logp"]
        meta.pop("teacher_logp", None)
        meta.pop("teacher_dropped", None)
        meta.pop("teacher_cleaned_reason", None)

        opt_ids = s.question.canonical_option_ids()
        if raw_t is not None and len(raw_t) == len(opt_ids):
            t_vec = [float(x) for x in raw_t]
            if s.gold_id is not None and s.gold_id in opt_ids:
                g_idx = opt_ids.index(s.gold_id)
                t_idx = int(np.argmax(np.asarray(t_vec, dtype=np.float64)))
                if (
                    drop_severe_subjective_score_mismatch
                    and s.question.type == "score"
                    and str(s.gold_source) in _SUBJECTIVE_SCORE_SOURCES
                    and abs(t_idx - g_idx) >= 2
                ):
                    stats["dropped_severe_score_mismatch"] += 1
                    continue
                if t_idx == g_idx:
                    meta["teacher_logp"] = t_vec
                    verified_teachers[s.sample_id] = t_vec
                    stats["teacher_verified_inline"] += 1
                else:
                    meta["teacher_dropped"] = True
                    meta["teacher_cleaned_reason"] = "teacher_disagrees_with_gold"
                    stats["teacher_wrong_stripped"] += 1
            else:
                meta["teacher_logp"] = t_vec
                verified_teachers[s.sample_id] = t_vec
                stats["teacher_verified_inline"] += 1

        kept_bases.append(s.model_copy(update={"metadata": meta}))

    kept_base_ids = {s.sample_id for s in kept_bases}
    kept_pairs: list[DecisionSample] = []

    for s in pair_rows:
        b2m_orig = (s.metadata or {}).get("b2_pair")
        if not isinstance(b2m_orig, dict):
            continue
        base_id = str(b2m_orig["base_sample_id"])
        if base_id not in kept_base_ids:
            stats["dropped_orphan_pairs"] += 1
            continue

        meta = dict(s.metadata or {})
        b2m = dict(b2m_orig)
        meta["b2_pair"] = b2m
        meta.pop("teacher_logp", None)
        meta.pop("teacher_dropped", None)
        meta.pop("teacher_cleaned_reason", None)
        pk = str(b2m.get("pair_kind", ""))

        if convert_marginal_probes_to_probe_only and pk == "marginal_event":
            b2m["probe_only"] = True
            meta["teacher_dropped"] = True
            meta["teacher_cleaned_reason"] = "probe_only_marginal_consistency"
            kept_pairs.append(s.model_copy(update={"gold_id": None, "metadata": meta}))
            stats["marginal_probes_converted_probe_only"] += 1
            continue

        if base_id in verified_teachers and pk != "monotonic_geq":
            derived = derive_partner_teacher_logp(
                verified_teachers[base_id],
                pair_kind=pk,
                event_mask=b2m.get("event_mask"),
                keep_indices=b2m.get("keep_indices"),
                merge_groups=b2m.get("merge_groups"),
                extended_k=(
                    len(s.question.canonical_option_ids()) if pk == "irrelevant_option" else None
                ),
            )
            d_vec = [float(x) for x in derived.tolist()]
            opt_ids = s.question.canonical_option_ids()
            if s.gold_id is not None and s.gold_id in opt_ids:
                if int(np.argmax(derived)) == opt_ids.index(s.gold_id):
                    meta["teacher_logp"] = d_vec
                    stats["teacher_verified_inline"] += 1
                else:
                    meta["teacher_dropped"] = True
                    meta["teacher_cleaned_reason"] = "derived_teacher_disagrees_with_gold"
                    stats["teacher_wrong_stripped"] += 1
            else:
                meta["teacher_logp"] = d_vec
                stats["teacher_verified_inline"] += 1
        elif s.gold_id is not None:
            meta["teacher_dropped"] = True

        kept_pairs.append(s.model_copy(update={"metadata": meta}))

    cleaned = kept_bases + kept_pairs
    stats["base_out"] = len(cleaned)
    return cleaned, stats


def _make_boolq_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    candidates = [
        r
        for r in rows
        if isinstance(r.get("answer"), bool)
        and _normalize_text(r.get("passage", ""), max_chars=2400)
        and _question_text(r.get("question", ""))
    ]
    picked = _stratified_pick(candidates, lambda r: int(bool(r["answer"])), max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        passage = _normalize_text(r["passage"], max_chars=2400)
        if _short_fp(passage) in excluded_fps:
            continue
        q_txt = _question_text(r["question"])
        state: Any = passage if len(out) % 2 == 0 else {"passage": passage}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(passage))
        idx = len(out)
        gold = "true" if bool(r["answer"]) else "false"
        meta: dict[str, Any] = {"source": "google/boolq"}
        if idx % 3 == 0:
            meta["noul_descriptions"] = dict(_QA_CUSTOM_NOUL_DESCS[idx % len(_QA_CUSTOM_NOUL_DESCS)])
        out.append(
            DecisionSample(
                sample_id=f"v2-boolq-{idx:04d}",
                group_id=f"v2-boolq-{idx:04d}",
                split=split,
                schema_family="v2_pub_boolq_noul",
                schema_id="v2-pub-boolq-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(instructions=q_txt),
                gold_id=gold,
                gold_source="boolq_gold",
                metadata=meta,
            )
        )
    return out


def _make_anli_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_noul: int,
    n_choice: int,
    seed: int,
) -> tuple[list[DecisionSample], list[DecisionSample]]:
    rng = random.Random(seed)
    valid = [
        r
        for r in rows
        if r.get("label") in (0, 1, 2)
        and _normalize_text(r.get("premise", ""), max_chars=2200)
        and _normalize_text(r.get("hypothesis", ""), max_chars=400)
    ]
    rng.shuffle(valid)

    entail = [r for r in valid if int(r["label"]) == 0]
    non_entail = [r for r in valid if int(r["label"]) in (1, 2)]
    half = n_noul // 2
    noul_candidates = entail[: half * 2] + non_entail[: (n_noul - half) * 2]
    rng.shuffle(noul_candidates)

    used_uids: set[str] = set()
    noul_out: list[DecisionSample] = []
    n_true = 0
    n_false = 0
    for r in noul_candidates:
        if len(noul_out) >= n_noul:
            break
        is_true = int(r["label"]) == 0
        if is_true and n_true >= half:
            continue
        if (not is_true) and n_false >= (n_noul - half):
            continue
        prem = _normalize_text(r["premise"], max_chars=2200)
        hyp = _normalize_text(r["hypothesis"], max_chars=400)
        if _short_fp(prem) in excluded_fps:
            continue
        state = {"context": prem, "claim": hyp}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(prem))
        uid = str(r.get("uid", len(noul_out)))
        used_uids.add(uid)
        idx = len(noul_out)
        meta: dict[str, Any] = {"source": "facebook/anli"}
        if idx % 2 == 0:
            meta["noul_descriptions"] = dict(
                _ANLI_CUSTOM_NOUL_DESCS[idx % len(_ANLI_CUSTOM_NOUL_DESCS)]
            )
        noul_out.append(
            DecisionSample(
                sample_id=f"v2-anli-n-{idx:04d}",
                group_id=f"v2-anli-n-{idx:04d}",
                split=split,
                schema_family="v2_pub_anli_noul",
                schema_id="v2-pub-anli-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(
                    instructions="Does the context logically entail the claim?"
                ),
                gold_id="true" if is_true else "false",
                gold_source="anli_gold",
                metadata=meta,
            )
        )
        if is_true:
            n_true += 1
        else:
            n_false += 1

    remaining = [r for r in valid if str(r.get("uid", "")) not in used_uids]
    picked_choice = _stratified_pick(remaining, lambda r: int(r["label"]), max(n_choice * 2, n_choice), rng)
    choice_opts = [
        ChoiceOption(id="entailment", description="Entailment — the claim necessarily follows from the context"),
        ChoiceOption(id="neutral", description="Neutral — the context neither proves nor disproves the claim"),
        ChoiceOption(id="contradiction", description="Contradiction — the claim directly conflicts with the context"),
    ]
    lbl_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    choice_out: list[DecisionSample] = []
    for r in picked_choice:
        if len(choice_out) >= n_choice:
            break
        prem = _normalize_text(r["premise"], max_chars=2200)
        hyp = _normalize_text(r["hypothesis"], max_chars=400)
        if _short_fp(prem) in excluded_fps:
            continue
        state = {"context": prem, "claim": hyp}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(prem))
        idx = len(choice_out)
        choice_out.append(
            DecisionSample(
                sample_id=f"v2-anli-c-{idx:04d}",
                group_id=f"v2-anli-c-{idx:04d}",
                split=split,
                schema_family="v2_pub_anli_choice",
                schema_id="v2-pub-anli-choice",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ChoiceQuestion(
                    instructions="Classify the logical relationship between the claim and the context.",
                    options=choice_opts,
                ),
                gold_id=lbl_map[int(r["label"])],
                gold_source="anli_gold",
                metadata={"source": "facebook/anli"},
            )
        )
    return noul_out, choice_out


def _make_multirc_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    valid = [
        r
        for r in rows
        if r.get("label") in (0, 1)
        and _normalize_text(r.get("paragraph", ""), max_chars=2400)
        and _normalize_text(r.get("question", ""), max_chars=300)
        and _normalize_text(r.get("answer", ""), max_chars=300)
    ]
    picked = _stratified_pick(valid, lambda r: int(r["label"]), max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        para = _normalize_text(r["paragraph"], max_chars=2400)
        q_str = _normalize_text(r["question"], max_chars=300)
        ans_str = _normalize_text(r["answer"], max_chars=300)
        state = {"passage": para, "question": q_str, "candidate_answer": ans_str}
        if not _register_if_fresh(state, excluded_fps):
            continue
        idx = len(out)
        gold = "true" if int(r["label"]) == 1 else "false"
        meta: dict[str, Any] = {"source": "aps/super_glue:multirc"}
        if idx % 2 == 0:
            meta["noul_descriptions"] = dict(_QA_CUSTOM_NOUL_DESCS[idx % len(_QA_CUSTOM_NOUL_DESCS)])
        out.append(
            DecisionSample(
                sample_id=f"v2-multirc-{idx:04d}",
                group_id=f"v2-multirc-{idx:04d}",
                split=split,
                schema_family="v2_pub_multirc_noul",
                schema_id="v2-pub-multirc-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(
                    instructions="Based strictly on the passage, is the candidate answer correct for the stated question?"
                ),
                gold_id=gold,
                gold_source="multirc_gold",
                metadata=meta,
            )
        )
    return out


def _make_race_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    ans_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    valid = []
    for r in rows:
        opts = r.get("options")
        ans = str(r.get("answer", "")).strip().upper()
        if (
            ans in ans_to_idx
            and isinstance(opts, list)
            and len(opts) == 4
            and all(_normalize_text(o, max_chars=300) for o in opts)
            and _normalize_text(r.get("article", ""), max_chars=2600)
            and _normalize_text(r.get("question", ""), max_chars=300)
        ):
            valid.append(r)

    picked = _stratified_pick(valid, lambda r: ans_to_idx[str(r["answer"]).strip().upper()], max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        art = _normalize_text(r["article"], max_chars=2600)
        q_str = _normalize_text(r["question"], max_chars=300)
        opts_txt = [_normalize_text(o, max_chars=300) for o in r["options"]]
        if len(set(opts_txt)) < 4:
            continue
        state = {"article": art}
        if not _register_if_fresh({"article": art, "question": q_str}, excluded_fps):
            continue
        idx = len(out)
        g_idx = ans_to_idx[str(r["answer"]).strip().upper()]
        out.append(
            DecisionSample(
                sample_id=f"v2-race-{idx:04d}",
                group_id=f"v2-race-{idx:04d}",
                split=split,
                schema_family="v2_pub_race_choice",
                schema_id="v2-pub-race-choice",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ChoiceQuestion(
                    instructions=q_str,
                    options=[ChoiceOption(id=f"opt_{j}", description=opts_txt[j]) for j in range(4)],
                ),
                gold_id=f"opt_{g_idx}",
                gold_source="race_gold",
                metadata={"source": "ehovy/race:high"},
            )
        )
    return out


def _make_helpsteer2_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    attrs = tuple(_HELPSTEER2_RUBRICS.keys())
    valid = [
        r
        for r in rows
        if _normalize_text(r.get("prompt", ""), max_chars=1200)
        and _normalize_text(r.get("response", ""), max_chars=1600)
        and all(isinstance(r.get(a), int) and 0 <= int(r[a]) <= 4 for a in attrs)
    ]
    rng.shuffle(valid)
    per_attr = max(1, n // len(attrs))
    out: list[DecisionSample] = []
    used_idx: set[int] = set()
    for attr_i, attr in enumerate(attrs):
        target = per_attr if attr_i < len(attrs) - 1 else (n - len(out))
        if target <= 0:
            break
        instr, desc_list = _HELPSTEER2_RUBRICS[attr]
        avail = [i for i in range(len(valid)) if i not in used_idx]
        picked_idxs = _stratified_pick(avail, lambda i, a=attr: int(valid[i][a]), max(target * 2, target), rng)
        added = 0
        for row_i in picked_idxs:
            if added >= target or len(out) >= n:
                break
            r = valid[row_i]
            prompt_t = _normalize_text(r["prompt"], max_chars=1200)
            resp_t = _normalize_text(r["response"], max_chars=1600)
            state = {"user_prompt": prompt_t, "assistant_response": resp_t}
            if not _register_if_fresh(state, excluded_fps):
                continue
            used_idx.add(row_i)
            idx = len(out)
            out.append(
                DecisionSample(
                    sample_id=f"v2-hs2-{attr[:4]}-{idx:04d}",
                    group_id=f"v2-hs2-{idx:04d}",
                    split=split,
                    schema_family=f"v2_pub_helpsteer2_{attr}",
                    schema_id=f"v2-pub-hs2-{attr}",
                    state_lang="en",
                    question_lang="en",
                    option_lang="en",
                    state=state,
                    question=ScoreQuestion(
                        instructions=instr,
                        levels=[ScoreLevel(value=v, description=desc_list[v]) for v in range(5)],
                    ),
                    gold_id=str(int(r[attr])),
                    gold_source="helpsteer2_gold",
                    metadata={"source": "nvidia/HelpSteer2", "attribute": attr},
                )
            )
            added += 1
    return out


def _build_template_free_option_transforms(
    *,
    choice_pool: Sequence[DecisionSample],
    score_pool: Sequence[DecisionSample],
    split: SplitName,
    seed: int,
    n_subset_iia: int,
    n_score_merge: int,
) -> list[DecisionSample]:
    """Build strictly template-free coupled pairs that only transform existing option/level menus."""
    rng = random.Random(seed)
    out: list[DecisionSample] = []

    # 1. subset_renorm on real Choice options (drops 1 or keeps 2 real options, zero synthetic text)
    c_pool = [
        s for s in choice_pool if isinstance(s.question, ChoiceQuestion) and len(s.question.options) >= 3 and s.gold_id
    ]
    if c_pool and n_subset_iia > 0:
        rng.shuffle(c_pool)
        for i in range(min(n_subset_iia, len(c_pool))):
            base = c_pool[i]
            assert isinstance(base.question, ChoiceQuestion) and base.gold_id is not None
            orig_opts = list(base.question.options)
            k = len(orig_opts)
            g_idx = base.question.canonical_option_ids().index(base.gold_id)
            non_gold = [idx for idx in range(k) if idx != g_idx]
            if k >= 4 and i % 2 == 0:
                # Pairwise IIA: keep gold + 1 other real option
                other = rng.choice(non_gold)
                keep_indices = sorted((g_idx, other))
                rel_fam = "pairwise_iia"
            else:
                # Remove-1 IIA: drop 1 non-gold real option
                drop_idx = rng.choice(non_gold)
                keep_indices = [idx for idx in range(k) if idx != drop_idx]
                rel_fam = "remove_option_iia"
            sub_opts = [orig_opts[idx] for idx in keep_indices]
            out.append(
                DecisionSample(
                    sample_id=f"v2-opt-iia-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-iia",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=ChoiceQuestion(
                        instructions=base.question.instructions,
                        options=sub_opts,
                    ),
                    gold_id=base.gold_id,
                    gold_source=f"{base.gold_source}_opt_iia",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "subset_renorm",
                            "keep_indices": keep_indices,
                            "relation_family": rel_fam,
                        }
                    },
                )
            )

    # 2. partition_merge (score_granularity) on real Score rubric levels (merges adjacent levels with ' or ')
    s_pool = [
        s for s in score_pool if isinstance(s.question, ScoreQuestion) and len(s.question.levels) >= 4 and s.gold_id
    ]
    if s_pool and n_score_merge > 0:
        rng.shuffle(s_pool)
        for i in range(min(n_score_merge, len(s_pool))):
            base = s_pool[i]
            assert isinstance(base.question, ScoreQuestion) and base.gold_id is not None
            lvls = list(base.question.levels)
            k = len(lvls)
            g_idx = base.question.canonical_option_ids().index(base.gold_id)
            blocks = [list(range(j, min(j + 2, k))) for j in range(0, k, 2)]
            if len(blocks[-1]) == 1 and len(blocks) > 1:
                last = blocks.pop()
                blocks[-1] = blocks[-1] + last
            coarse_levels = [
                ScoreLevel(
                    value=b_i,
                    description=" or ".join(lvls[idx].description for idx in blk),
                )
                for b_i, blk in enumerate(blocks)
            ]
            coarse_gold = next(str(b_i) for b_i, blk in enumerate(blocks) if g_idx in blk)
            out.append(
                DecisionSample(
                    sample_id=f"v2-opt-sgran-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-sgran",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=ScoreQuestion(
                        instructions=base.question.instructions,
                        levels=coarse_levels,
                    ),
                    gold_id=coarse_gold,
                    gold_source=f"{base.gold_source}_opt_sgran",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "partition_merge",
                            "merge_groups": blocks,
                            "relation_family": "score_granularity",
                        }
                    },
                )
            )

    return out


def build_v2_3_clean_dataset(
    *,
    base_samples: Sequence[DecisionSample],
    teacher_logp_map: Mapping[str, Sequence[float]] | None = None,
    sources: V2PublicGoldSources | None = None,
    excluded_samples: Sequence[DecisionSample] = (),
    split: SplitName = "train_pilot",
    seed: int = 203,
    dedup_template_clones: bool = True,
    max_clones_per_template: int = 1,
    drop_severe_subjective_score_mismatch: bool = True,
    convert_marginal_probes_to_probe_only: bool = True,
    n_boolq: int = 600,
    n_anli_noul: int = 500,
    n_anli_choice: int = 500,
    n_multirc: int = 600,
    n_race: int = 800,
    n_helpsteer2: int = 1200,
    n_opt_subset_iia: int = 600,
    n_opt_score_merge: int = 400,
    dataset_name: str = "v2_3_clean",
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Assemble the template-free, directly cleaned `v2_3_clean` dataset and manifest."""
    excluded_fps: set[str] = {normalize_state_fingerprint(s.state) for s in excluded_samples}
    for s in excluded_samples:
        if isinstance(s.state, dict):
            for v in s.state.values():
                if isinstance(v, str) and len(v) > 30:
                    excluded_fps.add(normalize_state_fingerprint(v))

    cleaned_base, clean_stats = _clean_base_samples_and_teachers(
        base_samples,
        teacher_logp_map=teacher_logp_map,
        dedup_template_clones=dedup_template_clones,
        max_clones_per_template=max_clones_per_template,
        drop_severe_subjective_score_mismatch=drop_severe_subjective_score_mismatch,
        convert_marginal_probes_to_probe_only=convert_marginal_probes_to_probe_only,
    )
    for s in cleaned_base:
        excluded_fps.add(normalize_state_fingerprint(s.state))

    pub_boolq: list[DecisionSample] = []
    pub_anli_n: list[DecisionSample] = []
    pub_anli_c: list[DecisionSample] = []
    pub_multirc: list[DecisionSample] = []
    pub_race: list[DecisionSample] = []
    pub_hs2: list[DecisionSample] = []

    if sources is not None:
        pub_boolq = _make_boolq_samples(
            sources.boolq_train, excluded_fps=excluded_fps, split=split, n=n_boolq, seed=seed + 1
        )
        pub_anli_n, pub_anli_c = _make_anli_samples(
            sources.anli_train,
            excluded_fps=excluded_fps,
            split=split,
            n_noul=n_anli_noul,
            n_choice=n_anli_choice,
            seed=seed + 2,
        )
        pub_multirc = _make_multirc_samples(
            sources.multirc_train,
            excluded_fps=excluded_fps,
            split=split,
            n=n_multirc,
            seed=seed + 3,
        )
        pub_race = _make_race_samples(
            sources.race_train, excluded_fps=excluded_fps, split=split, n=n_race, seed=seed + 4
        )
        pub_hs2 = _make_helpsteer2_samples(
            sources.helpsteer2_train,
            excluded_fps=excluded_fps,
            split=split,
            n=n_helpsteer2,
            seed=seed + 5,
        )

    opt_transforms = _build_template_free_option_transforms(
        choice_pool=pub_race + pub_anli_c,
        score_pool=pub_hs2,
        split=split,
        seed=seed + 20,
        n_subset_iia=n_opt_subset_iia,
        n_score_merge=n_opt_score_merge,
    )

    all_rows = (
        cleaned_base
        + pub_boolq
        + pub_anli_n
        + pub_anli_c
        + pub_multirc
        + pub_race
        + pub_hs2
        + opt_transforms
    )

    id_set = {s.sample_id for s in all_rows}
    if len(id_set) != len(all_rows):
        raise ValueError(f"Duplicate sample_id detected: {len(all_rows)} rows vs {len(id_set)} unique IDs")
    for s in all_rows:
        b2m = (s.metadata or {}).get("b2_pair")
        if isinstance(b2m, dict) and str(b2m["base_sample_id"]) not in id_set:
            raise ValueError(f"Broken b2_pair reference {b2m['base_sample_id']} on {s.sample_id}")

    excl_groups = {s.group_id for s in excluded_samples}
    excl_raw_fps = {normalize_state_fingerprint(s.state) for s in excluded_samples}
    group_overlap = len({s.group_id for s in all_rows} & excl_groups)
    fp_overlap = len({normalize_state_fingerprint(s.state) for s in all_rows} & excl_raw_fps)
    leak_ok = (group_overlap == 0) and (fp_overlap == 0)
    if excluded_samples and not leak_ok:
        report = audit_split_leakage(list(all_rows) + list(excluded_samples), raise_on_error=False)
        raise DataLeakageError(
            f"v2_3_clean leakage detected: group_overlap={group_overlap}, "
            f"fp_overlap={fp_overlap}, details={report}"
        )

    by_kind = Counter(s.question.type for s in all_rows)
    by_lang = Counter(s.state_lang for s in all_rows)
    by_source = Counter(str(s.gold_source) for s in all_rows)
    pair_fams = Counter(
        str((s.metadata or {})["b2_pair"].get("relation_family", (s.metadata or {})["b2_pair"]["pair_kind"]))
        for s in all_rows
        if isinstance((s.metadata or {}).get("b2_pair"), dict)
    )
    hasher = hashlib.sha256()
    for s in all_rows:
        hasher.update(s.sample_id.encode("utf-8"))
        hasher.update(b"\n")

    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "template_free": True,
        "total_rows": len(all_rows),
        "sha256_ids": hasher.hexdigest()[:16],
        "cleaning_stats": clean_stats,
        "counts_by_component": {
            "cleaned_pure10k": len(cleaned_base),
            "boolq_noul": len(pub_boolq),
            "anli_noul": len(pub_anli_n),
            "anli_choice": len(pub_anli_c),
            "multirc_noul": len(pub_multirc),
            "race_choice": len(pub_race),
            "helpsteer2_score": len(pub_hs2),
            "template_free_opt_transforms": len(opt_transforms),
        },
        "counts_by_kind": dict(sorted(by_kind.items())),
        "counts_by_lang": dict(sorted(by_lang.items())),
        "counts_by_gold_source": dict(sorted(by_source.items())),
        "counts_by_pair_family": dict(sorted(pair_fams.items())),
        "provenance": sources.provenance if sources is not None else {"public_hf": "skipped"},
        "leakage_check": {
            "passed": leak_ok,
            "excluded_count": len(excluded_samples),
            "group_overlap": group_overlap,
            "fingerprint_overlap": fp_overlap,
        },
    }
    return all_rows, manifest


def build_v2_4_focused_dataset(
    *,
    base_samples: Sequence[DecisionSample],
    teacher_logp_map: Mapping[str, Sequence[float]] | None = None,
    sources: V2PublicGoldSources | None = None,
    excluded_samples: Sequence[DecisionSample] = (),
    split: SplitName = "train_pilot",
    seed: int = 204,
    n_helpsteer2: int = 1200,
    n_opt_score_merge: int = 400,
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Build v2.4 focused dataset: cleaned pure10k + HelpSteer2 Score (+ score_granularity), no ANLI/BoolQ/MultiRC/RACE."""
    return build_v2_3_clean_dataset(
        base_samples=base_samples,
        teacher_logp_map=teacher_logp_map,
        sources=sources,
        excluded_samples=excluded_samples,
        split=split,
        seed=seed,
        n_boolq=0,
        n_anli_noul=0,
        n_anli_choice=0,
        n_multirc=0,
        n_race=0,
        n_helpsteer2=n_helpsteer2,
        n_opt_subset_iia=0,
        n_opt_score_merge=n_opt_score_merge,
        dataset_name="v2_4_focused",
    )


def write_v2_3_clean_suite(
    out_dir: Path,
    samples: Sequence[DecisionSample],
    manifest: dict[str, Any],
    *,
    suite_name: str = "v2_3_clean",
) -> tuple[Path, Path]:
    """Write `train_<suite_name>.jsonl` and `manifest_<suite_name>.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = save_dataset_jsonl(samples, out_dir / f"train_{suite_name}.jsonl")
    manifest_path = out_dir / f"manifest_{suite_name}.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return jsonl_path, manifest_path
