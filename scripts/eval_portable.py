"""Standalone portable evaluator for Official JevBench, TypeSafe EvalSafe, and 2/3-Tier Cascades.

Works on Google Colab (T4/L4/A100), Kaggle, RunPod, Vast.ai, or local CUDA GPUs with zero Modal
dependency. Outputs are 100% compatible with `scripts/analyze_jevbench.py` and `scripts/analyze_evalsafe.py`.

Examples:
  # 1. Evaluate a merged model or LoRA adapter on both JevBench & EvalSafe
  python scripts/eval_portable.py \
      --model Qwen/Qwen3.5-0.8B --adapter-dir runs/tiny_0_8b_v1_2/latest_adapter \
      --tag tiny_0_8b_v1_2 --benchmark both --backend transformers --batch-size 16

  # 2. Evaluate a merged BF16 model via vLLM (fastest on L4/A100)
  python scripts/eval_portable.py \
      --model merged/pro_9b_v1_3 --tag pro_9b_v1_3 --benchmark both --backend vllm

  # 3. Offline 3-Tier Cascade evaluation ($0 GPU) from cached EvalSafe question_scores.jsonl.gz
  python scripts/eval_portable.py \
      --cascade-evalsafe \
      --tiny-scores data/runs/evalsafe/tiny_0_8b_v1_2/question_scores.jsonl.gz \
      --std-scores data/runs/evalsafe/standard_4b_v1_3/question_scores.jsonl.gz \
      --pro-scores data/runs/evalsafe/pro_9b_v1_3/question_scores.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from piedecision.evalsafe_eval import (
    EXTENDED_CODES,
    compute_evalsafe_metrics,
    evalsafe_row_to_rendered_prompt,
)
from piedecision.scoring import depermute_logprobs, softmax_from_logp, valid_mass_from_logp
from piedecision.serve import CascadePolicy, ScoringResult


def plan_token_budgeted_batches(
    lengths: Sequence[int],
    *,
    max_batch_size: int,
    max_batch_tokens: int = 8192,
) -> list[list[int]]:
    """Sort prompt indices by length and pack batches under both item and padded-token budgets.

    Prevents GPU OOM spikes on long 1.5k-2k token eval prompts while keeping full batch_size
    throughput on short prompts. Always isolates single prompts that exceed max_batch_tokens.
    """
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}")
    order = sorted(range(len(lengths)), key=lambda i: int(lengths[i]))
    if max_batch_tokens <= 0:
        return [order[st : st + max_batch_size] for st in range(0, len(order), max_batch_size)]

    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        ln = max(1, int(lengths[idx]))
        if cur:
            # Because `order` is ascending, `ln` is the new batch max length
            projected_tokens = (len(cur) + 1) * ln
            if len(cur) >= max_batch_size or projected_tokens > max_batch_tokens:
                batches.append(cur)
                cur = []
        cur.append(idx)
    if cur:
        batches.append(cur)
    return batches


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Portable JevBench + EvalSafe + 3-Tier Cascade evaluator")
    p.add_argument("--model", default="", help="Base HF model ID or merged BF16 directory")
    p.add_argument("--adapter-dir", default="", help="Optional PEFT LoRA adapter directory (transformers backend)")
    p.add_argument("--tag", default="local_eval", help="Output tag under data/runs/{jevbench,evalsafe}/<tag>")
    p.add_argument("--benchmark", choices=["jevbench", "evalsafe", "both"], default="both")
    p.add_argument("--jevbench-suite", choices=["jevbench-mini", "jevbench-240"], default="jevbench-240")
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit load for transformers backend")
    p.add_argument("--temperature-cal", type=float, default=1.0)
    p.add_argument("--max-model-len", type=int, default=2049)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--max-batch-tokens",
        type=int,
        default=8192,
        help="Max padded tokens per Transformers eval batch (auto-shrinks batch on long prompts; 0=disable)",
    )
    p.add_argument("--out-root", default="data/runs")
    # Offline 2/3-tier Cascade eval flags ($0 GPU)
    p.add_argument("--cascade-evalsafe", action="store_true", help="Run offline 2/3-tier Cascade on EvalSafe scores")
    p.add_argument("--tiny-scores", default="")
    p.add_argument("--std-scores", default="")
    p.add_argument("--pro-scores", default="")
    p.add_argument("--tiny-t", type=float, default=1.0)
    p.add_argument("--std-t", type=float, default=1.0)
    p.add_argument("--pro-t", type=float, default=1.0)
    return p.parse_args()


def _load_evalsafe_scores(path: Path) -> dict[str, ScoringResult]:
    out: dict[str, ScoringResult] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["question_instance_id"])] = ScoringResult(
                logp_vocab=np.asarray(r["logp_vocab"], dtype=np.float32),
                valid_mass=float(r["valid_mass"]),
            )
    return out


def run_offline_cascade_evalsafe(args: argparse.Namespace) -> None:
    p_q = hf_hub_download("typesafeAI/evalsafe-customer-service", "data/questions.parquet", repo_type="dataset")
    q_rows = pq.read_table(p_q).to_pylist()
    for r in q_rows:
        r["canonical_option_ids"] = evalsafe_row_to_rendered_prompt(r).canonical_option_ids

    tiny_s = _load_evalsafe_scores(Path(args.tiny_scores))
    std_s = _load_evalsafe_scores(Path(args.std_scores))
    pro_s = _load_evalsafe_scores(Path(args.pro_scores)) if args.pro_scores else None

    p_tiny = CascadePolicy(choice_threshold=0.92, noul_t_low=0.10, noul_t_high=0.90, score_threshold=0.75, min_valid_mass=0.80)
    p_std = CascadePolicy(choice_threshold=0.88, noul_t_low=0.12, noul_t_high=0.88, score_threshold=0.70, min_valid_mass=0.80)

    blended: dict[str, ScoringResult] = {}
    counts = {"tiny": 0, "standard": 0, "pro": 0}
    for r in q_rows:
        qid = str(r["question_instance_id"])
        kind = str(r["kind"])
        sr_t = tiny_s[qid]
        pt = softmax_from_logp(sr_t.logp_vocab, temperature=args.tiny_t)
        if p_tiny.accepts_tiny(kind, pt, sr_t.valid_mass):
            blended[qid] = ScoringResult(logp_vocab=sr_t.logp_vocab / args.tiny_t, valid_mass=sr_t.valid_mass)
            counts["tiny"] += 1
            continue
        sr_s = std_s[qid]
        ps = softmax_from_logp(sr_s.logp_vocab, temperature=args.std_t)
        if pro_s is None or p_std.accepts_tiny(kind, ps, sr_s.valid_mass):
            blended[qid] = ScoringResult(logp_vocab=sr_s.logp_vocab / args.std_t, valid_mass=sr_s.valid_mass)
            counts["standard"] += 1
        else:
            sr_p = pro_s[qid]
            blended[qid] = ScoringResult(logp_vocab=sr_p.logp_vocab / args.pro_t, valid_mass=sr_p.valid_mass)
            counts["pro"] += 1

    metrics = compute_evalsafe_metrics(q_rows, blended, temperature_cal=1.0)
    n_tot = len(q_rows)
    cov = {k: round(v / max(n_tot, 1), 4) for k, v in counts.items()}
    print(json.dumps({"coverage": cov, "counts": counts, "consensus": metrics["by_reference"]["consensus"]}, indent=2))


class _PortableScorer:
    """Unified vLLM or Transformers right-padded scorer returning canonical option logprobs."""

    def __init__(self, args: argparse.Namespace) -> None:
        from transformers import AutoTokenizer

        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.code_map = {c: int(self.tokenizer.encode(c, add_special_tokens=False)[0]) for c in EXTENDED_CODES}

        if args.backend == "vllm":
            if args.adapter_dir:
                raise ValueError("--adapter-dir requires --backend transformers (or merge to BF16 first for vLLM)")
            from vllm import LLM

            kw: dict[str, Any] = {
                "dtype": "bfloat16",
                "max_model_len": int(args.max_model_len),
                "max_num_seqs": int(args.max_num_seqs),
                "enable_prefix_caching": True,
                "logprobs_mode": "raw_logprobs",
            }
            try:
                self.llm = LLM(model=args.model, language_model_only=True, **kw)
            except TypeError:
                self.llm = LLM(model=args.model, **kw)
            self.model = None
        else:
            import torch
            from transformers import AutoModelForCausalLM

            load_kw: dict[str, Any] = {"device_map": "auto"}
            if args.load_in_4bit:
                from transformers import BitsAndBytesConfig

                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            try:
                from transformers import Qwen3_5ForCausalLM

                try:
                    base = Qwen3_5ForCausalLM.from_pretrained(args.model, use_kernels=False, **load_kw)
                except TypeError:
                    base = Qwen3_5ForCausalLM.from_pretrained(args.model, **load_kw)
            except Exception:
                base = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
            if args.adapter_dir:
                from peft import PeftModel

                base = PeftModel.from_pretrained(base, args.adapter_dir)
            base.eval()
            self.model = base
            self.llm = None
            self.device = next(base.parameters()).device

    def tokenize_prompts(self, user_prompts: list[str], codes_list: list[list[str]]) -> tuple[list[list[int]], list[list[int]]]:
        pids_list: list[list[int]] = []
        tids_list: list[list[int]] = []
        for up, codes in zip(user_prompts, codes_list, strict=True):
            try:
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": up}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": up}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            pids = list(self.tokenizer.encode(txt, add_special_tokens=False))[: self.args.max_model_len - 1]
            tids = [self.code_map[c] for c in codes]
            pids_list.append(pids)
            tids_list.append(tids)
        return pids_list, tids_list

    def score_all(self, pids_list: list[list[int]], tids_list: list[list[int]]) -> list[ScoringResult]:
        if self.llm is not None:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            out: list[ScoringResult] = []
            chunk_sz = 256
            for st in range(0, len(pids_list), chunk_sz):
                sub_p = pids_list[st : st + chunk_sz]
                sub_t = tids_list[st : st + chunk_sz]
                prompts = [TokensPrompt(prompt_token_ids=p) for p in sub_p]
                params = [SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=t) for t in sub_t]
                res = self.llm.generate(prompts, sampling_params=params, use_tqdm=False)
                for o, tids in zip(res, sub_t, strict=True):
                    step0 = o.outputs[0].logprobs[0]
                    raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                    lp = depermute_logprobs(raw_map, tids)
                    out.append(ScoringResult(logp_vocab=lp, valid_mass=valid_mass_from_logp(lp)))
            return out

        import torch

        assert self.model is not None
        inner = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        backbone = getattr(inner, "model", None)
        lm_head = getattr(inner, "lm_head", None)
        batches = plan_token_budgeted_batches(
            [len(p) for p in pids_list],
            max_batch_size=int(self.args.batch_size),
            max_batch_tokens=int(self.args.max_batch_tokens),
        )
        results: list[ScoringResult | None] = [None] * len(pids_list)

        def _score_subbatch(idxs: list[int]) -> None:
            sub_p = [pids_list[i] for i in idxs]
            sub_t = [tids_list[i] for i in idxs]
            mlen = max(len(p) for p in sub_p)
            try:
                inp = torch.tensor(
                    [p + [self.pad_id] * (mlen - len(p)) for p in sub_p],
                    dtype=torch.long,
                    device=self.device,
                )
                am = torch.tensor(
                    [[1] * len(p) + [0] * (mlen - len(p)) for p in sub_p],
                    dtype=torch.long,
                    device=self.device,
                )
                lpos = torch.tensor([len(p) - 1 for p in sub_p], dtype=torch.long, device=self.device)
                b_idx = torch.arange(len(sub_p), device=self.device)
                if backbone is not None and lm_head is not None:
                    h = backbone(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                    logits = lm_head(h[b_idx, lpos, :]).float()
                else:
                    logits = self.model(input_ids=inp, attention_mask=am, use_cache=False).logits[b_idx, lpos, :].float()
                lse = torch.logsumexp(logits, dim=-1)
                for row_i, (orig_i, tids) in enumerate(zip(idxs, sub_t, strict=True)):
                    t_t = torch.tensor(tids, dtype=torch.long, device=self.device)
                    ell = (logits[row_i, t_t] - lse[row_i]).cpu().numpy().astype(np.float32)
                    results[orig_i] = ScoringResult(logp_vocab=ell, valid_mass=valid_mass_from_logp(ell))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idxs) == 1:
                    raise
                mid = len(idxs) // 2
                print(
                    f"[eval_portable] OOM at batch={len(idxs)} mlen={mlen}; splitting into {mid}+{len(idxs) - mid}",
                    flush=True,
                )
                _score_subbatch(idxs[:mid])
                _score_subbatch(idxs[mid:])

        with torch.inference_mode():
            for idxs in batches:
                _score_subbatch(idxs)
        return [r for r in results if r is not None]


def main() -> None:
    args = parse_args()
    if args.cascade_evalsafe:
        run_offline_cascade_evalsafe(args)
        return
    if not args.model:
        raise ValueError("--model is required unless using --cascade-evalsafe")

    t0 = time.perf_counter()
    scorer = _PortableScorer(args)
    out_root = Path(args.out_root)

    if args.benchmark in ("evalsafe", "both"):
        p_q = hf_hub_download("typesafeAI/evalsafe-customer-service", "data/questions.parquet", repo_type="dataset")
        rows = pq.read_table(p_q).to_pylist()
        rows.sort(key=lambda r: (str(r["case_id"]), str(r["state_json"]), str(r["question_instance_id"])))
        rendered = [evalsafe_row_to_rendered_prompt(r) for r in rows]
        pids, tids = scorer.tokenize_prompts(
            [rp.user_prompt for rp in rendered], [rp.codes_by_option for rp in rendered]
        )
        scored = scorer.score_all(pids, tids)
        score_by_id = {str(r["question_instance_id"]): sr for r, sr in zip(rows, scored, strict=True)}
        enriched = [{**r, "canonical_option_ids": rp.canonical_option_ids} for r, rp in zip(rows, rendered, strict=True)]
        m_cal = compute_evalsafe_metrics(enriched, score_by_id, temperature_cal=args.temperature_cal)
        m_t1 = compute_evalsafe_metrics(enriched, score_by_id, temperature_cal=1.0)

        es_dir = out_root / "evalsafe" / args.tag
        es_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(es_dir / "question_scores.jsonl.gz", "wt", encoding="utf-8") as fh:
            for r, rp, sr in zip(rows, rendered, scored, strict=True):
                fh.write(
                    json.dumps(
                        {
                            "question_instance_id": str(r["question_instance_id"]),
                            "case_id": r["case_id"],
                            "node_id": r["node_id"],
                            "question_id": r["question_id"],
                            "kind": r["kind"],
                            "canonical_option_ids": rp.canonical_option_ids,
                            "logp_vocab": [round(float(x), 6) for x in sr.logp_vocab.tolist()],
                            "valid_mass": round(float(sr.valid_mass), 6),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        es_sum = {
            "tag": args.tag,
            "model": args.model,
            "adapter_dir": args.adapter_dir or None,
            "temperature_cal": args.temperature_cal,
            "metrics_calibrated": m_cal,
            "metrics_t1": m_t1,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        }
        (es_dir / "summary.json").write_text(json.dumps(es_sum, indent=2), encoding="utf-8")
        print(
            f"[evalsafe] {args.tag} T=1.0 consensus={m_t1['by_reference']['consensus']['agreement']*100:.2f}% "
            f"brier={m_t1['by_reference']['consensus']['brier_vs_ref_probs']:.4f}",
            flush=True,
        )

    if args.benchmark in ("jevbench", "both"):
        import jevbench as jb

        from piedecision.jevbench_eval import (
            collect_unique_jevbench_prompts,
            make_cached_jevbench_callable,
        )

        ups = collect_unique_jevbench_prompts(args.jevbench_suite)
        pids, tids = scorer.tokenize_prompts(
            [up.user_prompt for up in ups], [list(up.codes_by_option) for up in ups]
        )
        scored = scorer.score_all(pids, tids)
        lookup = {up.prompt_hash: sr for up, sr in zip(ups, scored, strict=True)}

        jb_dir = out_root / "jevbench" / args.tag
        jb_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(jb_dir / "prompt_scores.jsonl.gz", "wt", encoding="utf-8") as fh:
            for up, sr in zip(ups, scored, strict=True):
                fh.write(
                    json.dumps(
                        {
                            "prompt_hash": up.prompt_hash,
                            "state_hash": up.state_hash,
                            "question_type": up.question_type,
                            "canonical_option_ids": list(up.canonical_option_ids),
                            "logp_vocab": [round(float(x), 6) for x in sr.logp_vocab.tolist()],
                            "valid_mass": round(float(sr.valid_mass), 6),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        suites = ["jevbench-mini", "jevbench-240"] if args.jevbench_suite == "jevbench-240" else [args.jevbench_suite]
        fn = make_cached_jevbench_callable(lookup, temperature_cal=args.temperature_cal)
        suite_res: dict[str, Any] = {}
        for s_name in suites:
            rep = jb.evaluate(jb.from_callable(fn, name=f"piedecision-{args.tag}"), suite=s_name, cache=False, bootstrap=1000, progress=False)
            rep.save(jb_dir / f"{s_name}.json.gz")
            suite_res[s_name] = {"overall": rep.overall, "dimensions": dict(rep.dimensions)}
            print(f"[jevbench] {args.tag} {s_name}: overall={rep.overall*100:.2f} dims={rep.dimensions}", flush=True)
        (jb_dir / "summary.json").write_text(
            json.dumps({"tag": args.tag, "temperature_cal": args.temperature_cal, "suites": suite_res}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
