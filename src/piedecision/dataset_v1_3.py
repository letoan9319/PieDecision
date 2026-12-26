"""PieDecision v1.3 (b2+) dataset builder: System-2 nuanced base rows + full 7-family coupled pairs.

Strictly disjoint from all OOD evaluation benchmarks:
- JevBench/jevbench (240 cases)
- typesafeAI/evalsafe-* (all 5 suites)
- facebook/xnli, facebook/belebele
- v1/dev, v1/cal_fit, v1/policy, v1/test_locked
- v1_2/dev_ext, v1_2/cal_fit_ext
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence, Set
from pathlib import Path
from typing import Any

from piedecision.data import audit_split_leakage
from piedecision.dataset_v1_2 import V12ExternalSources, _normalize_text, _stratified_pick
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
    SplitName,
)


def _text_fingerprint(state: Any) -> str:
    raw = state if isinstance(state, str) else json.dumps(state, sort_keys=True, ensure_ascii=False)
    norm = " ".join(raw.lower().split())[:400]
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _make_multiturn_nuanced_score_samples(
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    """Generate rich bilingual multi-turn operational transcripts with 4/5-level nuanced rubrics.

    Uses gold_id=None so Qwen3.8-27B System-2 thinking marginals supply calibrated soft distributions.
    """
    rng = random.Random(seed)

    domains = [
        (
            "saas_billing_ops",
            "Rate the overall urgency for senior billing intervention.",
            "Đánh giá mức độ khẩn cấp cần đội thanh toán cấp cao can thiệp.",
            [
                (0, "Routine inquiry; no active billing impact"),
                (1, "Minor billing question; self-service or standard queue sufficient"),
                (2, "Moderate friction; single invoice error causing customer frustration"),
                (3, "High urgency; repeated failed charges or blocked workspace access"),
                (4, "Critical escalation; executive/legal threat or enterprise renewal at immediate risk"),
            ],
        ),
        (
            "clinic_triage_ops",
            "Rate the clinical triage urgency based on the patient intake conversation.",
            "Đánh giá mức độ ưu tiên phân luồng lâm sàng dựa trên hội thoại tiếp nhận.",
            [
                (0, "Administrative or prescription-refill query only"),
                (1, "Mild stable symptoms suitable for routine outpatient visit"),
                (2, "Moderate worsening symptoms needing same-day nurse/doctor callback"),
                (3, "Urgent acute symptoms requiring immediate urgent-care or ER evaluation"),
            ],
        ),
        (
            "freight_customs_ops",
            "Rate the supply-chain disruption severity from this shipment thread.",
            "Đánh giá mức độ nghiêm trọng của gián đoạn vận chuyển từ chuỗi trao đổi này.",
            [
                (0, "On schedule; informational tracking update only"),
                (1, "Minor delay (<24h) with no downstream SLA breach"),
                (2, "Material customs hold; requires broker documents within 48h"),
                (3, "Severe bottleneck; perishable cargo or production line at risk"),
                (4, "Critical breakdown; lost/seized shipment with contractual penalty triggered"),
            ],
        ),
        (
            "devops_incident_ops",
            "Rate the incident severity and customer frustration level in this thread.",
            "Đánh giá mức độ nghiêm trọng sự cố và bức xúc của khách hàng trong đoạn trao đổi.",
            [
                (0, "Informational alert; zero user-facing impact"),
                (1, "Low impact; cosmetic bug or single-user workaround available"),
                (2, "Degraded performance affecting a subset of accounts"),
                (3, "Major outage or data-sync failure blocking core workflows"),
            ],
        ),
        (
            "vendor_sla_ops",
            "Rate the likelihood of contract churn or formal escalation.",
            "Đánh giá mức độ rủi ro rời bỏ hợp đồng hoặc leo thang khiếu nại chính thức.",
            [
                (0, "Satisfied partner; constructive routine feedback"),
                (1, "Mild annoyance; isolated miss acknowledged amicably"),
                (2, "Growing dissatisfaction; repeated misses and skepticism toward promises"),
                (3, "High churn risk; explicitly evaluating competitors or demanding credits"),
                (4, "Imminent termination; formal breach notice or legal/procurement freeze"),
            ],
        ),
        (
            "fintech_dispute_ops",
            "Rate the customer frustration intensity across this multi-turn conversation.",
            "Đánh giá cường độ bức xúc của khách hàng xuyên suốt cuộc hội thoại nhiều lượt.",
            [
                (0, "Calm, polite, and cooperative throughout"),
                (1, "Slightly impatient but receptive to standard explanations"),
                (2, "Visibly frustrated by repetition or slow resolution"),
                (3, "Highly agitated; accusing support of neglect or demanding supervisor"),
                (4, "Hostile or threatening regulatory complaint / chargeback immediately"),
            ],
        ),
    ]

    en_openers = [
        "Hi, I noticed invoice #{ref} shows {issue}, could you take a quick look when you have time?",
        "This is the third time I'm writing about case #{ref}: {issue} and nobody followed up since Tuesday.",
        "Our team is completely blocked on account #{ref} because {issue}. We have a board demo in two hours!",
        "Following up calmly on ticket #{ref} — {issue}. Not urgent today, just want it reconciled before month-end.",
        "I've already sent screenshots twice for #{ref}. {issue} and your last agent gave me conflicting rules.",
        "Quick question on #{ref}: {issue}. Everything else is working great, appreciate your help.",
        "If {issue} on #{ref} isn't fixed by 5 PM today, our procurement lead is pulling the renewal and filing a dispute.",
        "Still waiting on #{ref}. {issue} — honestly losing patience here because we paid for priority support.",
    ]
    en_issues = [
        "the seat count billed 18 users instead of 14",
        "our primary webhook silently dropped 400 orders overnight",
        "customs flagged the commercial invoice mismatch at port",
        "the fever spiked again after starting the prescribed dosage",
        "the automated transfer debited our operating account twice",
        "regional latency jumped past 4 seconds during peak checkout",
        "the quarterly SLA credit never appeared on the statement",
        "access permissions reset for all finance approvers",
    ]
    en_followups = [
        "Agent: Thanks for flagging this, checking logs now. Customer: Appreciate it, no rush if it lands tomorrow.",
        "Agent: Could you re-upload the PDF? Customer: I already attached it on Monday—please read the thread before asking again.",
        "Agent: Our tier-1 queue estimates 3 business days. Customer: Three days is unacceptable; escalate this to a manager right now.",
        "Agent: We applied a temporary workaround. Customer: That helps for now, though we still need a root-cause report by Friday.",
        "Agent: I see the discrepancy and initiated a manual review. Customer: Okay, please send written confirmation once cleared.",
        "Agent: Policy prevents instant overrides. Customer: Then put me in touch with legal/compliance because this violates our MSA.",
    ]

    vi_openers = [
        "Chào bạn, mình thấy hóa đơn #{ref} đang bị {issue}, nhờ bên bạn kiểm tra giúp khi tiện nhé.",
        "Đây là lần thứ 3 mình nhắn về mã #{ref}: {issue} mà từ thứ Ba đến giờ không ai phản hồi.",
        "Cả đội mình đang bị chặn hoàn toàn trên tài khoản #{ref} vì {issue}. 2 tiếng nữa bọn mình họp ban giám đốc rồi!",
        "Mình nhắn nhẹ kiểm tra mã #{ref} — {issue}. Không quá gấp hôm nay, chỉ cần khớp sổ trước cuối tháng.",
        "Mình đã gửi ảnh chụp màn hình 2 lần cho mã #{ref} rồi. {issue} mà nhân viên trước lại báo quy định trái ngược.",
        "Nếu {issue} trên mã #{ref} không xử lý xong trước 17h hôm nay, bên mua hàng sẽ dừng gia hạn và khiếu nại chính thức.",
        "Vẫn đang chờ xử lý mã #{ref}. {issue} — thực sự rất mất kiên nhẫn vì bên mình trả phí gói ưu tiên.",
    ]
    vi_issues = [
        "tính phí 18 tài khoản trong khi thực tế chỉ dùng 14",
        "webhook chính âm thầm mất 400 đơn hàng trong đêm qua",
        "hải quan giữ lô hàng do lệch chứng từ thương mại",
        "triệu chứng sốt tái phát nặng hơn sau khi dùng thuốc",
        "hệ thống trích nợ tự động trừ hai lần trên tài khoản vận hành",
        "độ trễ khu vực tăng vọt trên 4 giây đúng giờ cao điểm",
        "khoản bù trừ SLA quý trước chưa được cộng vào sao kê",
        "quyền phê duyệt tài chính của cả nhóm bị đặt lại về mặc định",
    ]
    vi_followups = [
        "CSKH: Dạ em đang kiểm tra log ngay ạ. Khách: Cảm ơn em, xong trong ngày mai cũng được.",
        "CSKH: Anh gửi lại file PDF giúp em nhé. Khách: Anh đính kèm từ thứ Hai rồi, em đọc lại lịch sử trước khi hỏi lại.",
        "CSKH: Bộ phận xử lý dự kiến mất 3 ngày làm việc. Khách: Không thể chờ 3 ngày được, chuyển quản lý xử lý ngay.",
        "CSKH: Bên em đã bật phương án tạm thời. Khách: Tạm ổn trước mắt, nhưng thứ Sáu phải có báo cáo nguyên nhân gốc.",
        "CSKH: Chính sách hiện chưa cho duyệt ngoại lệ ngay. Khách: Vậy chuyển sang pháp chế/tuân thủ vì việc này vi phạm hợp đồng SLA.",
    ]

    samples: list[DecisionSample] = []
    for i in range(n):
        dom_name, en_q, vi_q, lvl_tuples = domains[i % len(domains)]
        lang = "vi" if i % 2 == 1 else "en"
        ref = 40000 + seed * 100 + i
        if lang == "en":
            turn1 = rng.choice(en_openers).format(ref=ref, issue=rng.choice(en_issues))
            turn2 = rng.choice(en_followups)
            transcript = f"Turn 1 (Customer): {turn1}\nTurn 2: {turn2}"
            inst = en_q
        else:
            turn1 = rng.choice(vi_openers).format(ref=ref, issue=rng.choice(vi_issues))
            turn2 = rng.choice(vi_followups)
            transcript = f"Lượt 1 (Khách hàng): {turn1}\nLượt 2: {turn2}"
            inst = vi_q

        levels = [ScoreLevel(value=v, description=d) for v, d in lvl_tuples]
        use_plain = (i % 2 == 0)
        state: Any = (
            transcript
            if use_plain
            else {
                "domain": dom_name,
                "case_ref": f"CASE-{ref}",
                "transcript": transcript,
                "prior_touches": rng.choice([0, 1, 2, 3, 4]),
            }
        )
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-mtscore-{i:04d}",
                group_id=f"{id_prefix}-mtscore-{dom_name}-{i:04d}",
                split=split,
                schema_family=f"v13_mtscore_{dom_name}",
                schema_id=f"v13-mtscore-{dom_name}-k{len(levels)}",
                state_lang=lang,
                question_lang="en" if lang == "en" else "vi",
                option_lang="en",
                state=state,
                question=ScoreQuestion(instructions=inst, levels=levels),
                gold_id=None,
                gold_source="v13_thinking_marginal_kd",
                metadata={
                    "source": "v13_multiturn_prose",
                    "domain": dom_name,
                    "teacher_mode": "thinking_marginal",
                },
            )
        )
    return samples


def _make_subtle_noul_samples(
    mnli_rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_mnli: int,
    n_dialogue: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    """Build 55%-positive subtle implicit-evidence/policy Noul rows attacking FN > FP bias."""
    rng = random.Random(seed)
    samples: list[DecisionSample] = []

    # 1. Disjoint MultiNLI rows (55% entailment=true, 45% neutral/contradiction=false)
    ent_rows = []
    non_rows = []
    for r in mnli_rows:
        prem = _normalize_text(r.get("premise", ""), max_chars=700)
        hyp = _normalize_text(r.get("hypothesis", ""), max_chars=300)
        if not prem or not hyp:
            continue
        fp = _text_fingerprint(prem)
        if fp in excluded_fps:
            continue
        lbl = int(r["label"])
        if lbl == 0:
            ent_rows.append((prem, hyp, lbl, fp))
        elif lbl in (1, 2):
            non_rows.append((prem, hyp, lbl, fp))
    rng.shuffle(ent_rows)
    rng.shuffle(non_rows)
    n_pos = int(round(n_mnli * 0.55))
    n_neg = n_mnli - n_pos
    chosen = ent_rows[:n_pos] + non_rows[:n_neg]
    rng.shuffle(chosen)

    for i, (prem, hyp, lbl, fp) in enumerate(chosen):
        excluded_fps.add(fp)
        gold = "true" if lbl == 0 else "false"
        use_plain = (i % 2 == 0)
        state: Any = prem if use_plain else {"context": prem, "claim_under_review": hyp}
        inst = (
            f"Does the provided text imply or confirm (even indirectly) that: \"{hyp}\"?"
            if i % 2 == 0
            else f"Is the statement \"{hyp}\" supported by the provided context?"
        )
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-mnlinoul-{i:04d}",
                group_id=f"{id_prefix}-mnlinoul-{i:04d}",
                split=split,
                schema_family="v13_mnli_subtle_noul",
                schema_id="v13-mnli-subtle-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold,
                gold_source="nyu_mll_multi_nli_v13",
                metadata={
                    "source": "multi_nli",
                    "teacher_mode": "thinking_marginal",
                },
            )
        )

    # 2. Bilingual subtle implicit-cue dialogue Noul (55% true / 45% hard-negative false)
    cue_specs = [
        (
            "offers_evidence",
            "Did the customer offer or reference concrete supporting evidence (such as receipts, screenshots, photos, logs, or reference numbers)?",
            "Khách hàng có cung cấp hoặc đề cập bằng chứng cụ thể (biên lai, ảnh chụp, log, mã giao dịch) không?",
            [
                ("I still have the bank SMS showing $84.50 posted at 09:14 and can forward the PDF anytime.", True),
                ("Attached the photo of the crushed corner box plus courier scan #TRK-8821.", True),
                ("Mình còn giữ ảnh chụp biên lai chuyển khoản lúc 14:20 và mã đối soát #FT9912, cần thì mình gửi ngay.", True),
                ("Bên mình đã xuất file log lỗi HTTP 502 từ server lúc 3h sáng, đính kèm trong email trước đó rồi.", True),
                ("I'm pretty sure I paid less last month, though I haven't checked my statements yet.", False),
                ("Everyone on our team feels the delivery was late, but nobody saved the tracking link.", False),
                ("Mình nhớ mang máng là đợt trước có giảm giá nhưng hiện chưa tìm thấy hóa đơn cũ.", False),
                ("Tôi chỉ muốn hỏi quy trình hoàn tiền nói chung thôi chứ chưa có đơn hàng cụ thể.", False),
            ],
        ),
        (
            "changes_terms",
            "Is the user requesting a change to existing agreement terms, scope, dates, or pricing rather than merely asking for status?",
            "Người dùng có đang yêu cầu thay đổi điều khoản, phạm vi, thời hạn hoặc mức giá đã thỏa thuận không?",
            [
                ("Instead of shipping to Hanoi on Friday, could we split half to Da Nang and push billing to Net-45?", True),
                ("We'd like to swap the annual seat plan to quarterly billing starting next cycle.", True),
                ("Bên mình muốn dời lịch giao sang tuần sau và đổi từ thanh toán trước sang công nợ 30 ngày.", True),
                ("Cho mình nâng gói thêm 5 người dùng nhưng giữ nguyên chiết khấu cũ được không?", True),
                ("Just checking whether our scheduled Friday delivery is still on track under the signed PO.", False),
                ("Can you resend a copy of our current contract terms for our auditor?", False),
                ("Mình chỉ xác nhận lại lịch giao hàng thứ Sáu này có đúng tiến độ hợp đồng không thôi.", False),
                ("Nhờ gửi lại bản sao điều khoản gói hiện tại để bộ phận kế toán lưu hồ sơ.", False),
            ],
        ),
        (
            "open_to_offer",
            "Does the customer signal openness to an alternative remedy (credit, partial discount, replacement, or rescheduled delivery)?",
            "Khách hàng có thể hiện thiện chí chấp nhận phương án thay thế (voucher, hoàn một phần, đổi mới hoặc dời lịch) không?",
            [
                ("A refund would be ideal, though if you can expedite a replacement by Thursday we can make that work.", True),
                ("I'm frustrated, but applying a 30% credit toward next month's invoice would settle this for us.", True),
                ("Hoàn tiền thì tốt nhất, nhưng nếu bên bạn đổi máy mới giao trước thứ Năm thì mình vẫn đồng ý.", True),
                ("Mình không thích chờ lâu, nhưng nếu trừ trực tiếp 25% vào kỳ cước tới thì coi như xong.", True),
                ("Do not offer me store credit or replacements—cancel the account immediately and refund every cent.", False),
                ("We have already switched providers; no discount or workaround will change our decision.", False),
                ("Đừng tặng voucher hay đổi sản phẩm nữa, hủy đơn ngay và hoàn đủ 100% tiền về thẻ cho tôi.", False),
                ("Công ty tôi đã ký với nhà cung cấp khác rồi, mọi ưu đãi giữ chân lúc này đều vô nghĩa.", False),
            ],
        ),
        (
            "claims_agent_error",
            "Does the user claim that a company representative gave wrong information, made a mistake, or broke an earlier promise?",
            "Người dùng có phản ánh rằng nhân viên trước đó tư vấn sai, thao tác nhầm hoặc không giữ đúng cam kết không?",
            [
                ("Yesterday's chat rep explicitly told me the cancellation fee would be waived, yet you billed me $50.", True),
                ("Your onboarding specialist configured the wrong tax region during setup, causing these failed invoices.", True),
                ("Hôm qua bạn tư vấn viên khẳng định với mình là miễn phí hủy, sao hôm nay vẫn trừ 500 nghìn?", True),
                ("Kỹ thuật viên bên bạn nhập sai địa chỉ kho lúc kích hoạt nên đơn bị hoàn về.", True),
                ("I accidentally selected the wrong shipping address at checkout and need help fixing my typo.", False),
                ("Our own finance clerk forgot to approve the wire transfer before the deadline.", False),
                ("Mình lỡ chọn nhầm địa chỉ giao hàng lúc đặt đơn, nhờ bên bạn sửa giúp mình.", False),
                ("Do kế toán bên mình quên duyệt lệnh chuyển khoản nên bị trễ hạn thanh toán.", False),
            ],
        ),
    ]

    for i in range(n_dialogue):
        cue_name, en_q, vi_q, examples = cue_specs[i % len(cue_specs)]
        # Pick subtle positives 55% of the time
        want_pos = (i % 20) < 11
        pool = [ex for ex in examples if ex[1] == want_pos]
        text_body, is_true = pool[(i // len(cue_specs)) % len(pool)]
        is_vi = any(ord(ch) > 127 for ch in text_body)
        lang = "vi" if is_vi else "en"
        case_id = 70000 + seed * 100 + i
        prefix_en = rng.choice([
            f"Ticket #{case_id} summary: Customer contacted support regarding account renewal.",
            f"Conversation log #{case_id}: Customer replied after initial automated acknowledgement.",
        ])
        prefix_vi = rng.choice([
            f"Hồ sơ #{case_id}: Khách hàng phản hồi tiếp sau email xác nhận tự động.",
            f"Nhật ký trao đổi #{case_id}: Khách hàng nhắn vào kênh hỗ trợ về đơn dịch vụ.",
        ])
        full_text = f"{prefix_vi if is_vi else prefix_en}\nMessage: {text_body}"
        use_plain = (i % 2 == 0)
        state = full_text if use_plain else {"ticket_id": case_id, "cue_context": full_text}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-subnoul-{i:04d}",
                group_id=f"{id_prefix}-subnoul-{cue_name}-{i:04d}",
                split=split,
                schema_family=f"v13_subtle_noul_{cue_name}",
                schema_id=f"v13-subtle-noul-{cue_name}",
                state_lang=lang,
                question_lang=lang,
                option_lang="en",
                state=state,
                question=NoulQuestion(instructions=vi_q if is_vi else en_q),
                gold_id="true" if is_true else "false",
                gold_source="v13_subtle_dialogue_noul",
                metadata={
                    "source": "v13_subtle_dialogue",
                    "cue_family": cue_name,
                    "teacher_mode": "thinking_marginal",
                },
            )
        )
    return samples


def _make_close_choice_samples(
    mnli_rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_mnli: int,
    n_policy: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    """Build close-pair (K=2) & dense multi-policy (K=4..6) Choice rows."""
    rng = random.Random(seed)
    samples: list[DecisionSample] = []

    # 1. Disjoint MultiNLI close 2-option (entailment vs neutral, neutral vs contradiction) and 3-option Choice
    mnli_pool = []
    for r in mnli_rows:
        prem = _normalize_text(r.get("premise", ""), max_chars=700)
        hyp = _normalize_text(r.get("hypothesis", ""), max_chars=300)
        if not prem or not hyp:
            continue
        fp = _text_fingerprint(prem + " || " + hyp)
        if fp in excluded_fps:
            continue
        lbl = int(r["label"])
        if lbl in (0, 1, 2):
            mnli_pool.append((prem, hyp, lbl, fp))
    rng.shuffle(mnli_pool)

    lbl_to_opt = {
        0: ChoiceOption(id="entails", description="Logically follows from or is confirmed by the premise"),
        1: ChoiceOption(id="neutral", description="Plausible or related, but neither proven nor contradicted by the premise"),
        2: ChoiceOption(id="contradicts", description="Directly conflicts with or is ruled out by the premise"),
    }
    picked_mnli = mnli_pool[:n_mnli]
    for i, (prem, hyp, lbl, fp) in enumerate(picked_mnli):
        excluded_fps.add(fp)
        # Half K=2 close binary pair (gold + most confusable neighbor), half K=3 full
        if i % 2 == 0:
            if lbl == 0:
                opts = [lbl_to_opt[0], lbl_to_opt[1]]
            elif lbl == 2:
                opts = [lbl_to_opt[1], lbl_to_opt[2]]
            else:
                opts = [lbl_to_opt[0], lbl_to_opt[1]] if (i % 4 == 0) else [lbl_to_opt[1], lbl_to_opt[2]]
            inst = "Between these two closely related interpretations, which accurately describes the relationship between premise and hypothesis?"
        else:
            opts = [lbl_to_opt[0], lbl_to_opt[1], lbl_to_opt[2]]
            inst = "Classify the exact logical relationship of the hypothesis to the premise."

        state: Any = (
            f"Premise: {prem}\nHypothesis: {hyp}"
            if i % 2 == 0
            else {"premise": prem, "hypothesis": hyp}
        )
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-mnlichoice-{i:04d}",
                group_id=f"{id_prefix}-mnlichoice-{i:04d}",
                split=split,
                schema_family="v13_mnli_close_choice",
                schema_id=f"v13-mnli-choice-k{len(opts)}",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ChoiceQuestion(instructions=inst, options=opts),
                gold_id=lbl_to_opt[lbl].id,
                gold_source="nyu_mll_multi_nli_v13",
                metadata={"source": "multi_nli", "teacher_mode": "thinking_marginal"},
            )
        )

    # 2. Bilingual close-pair (K=2) & dense multi-policy (K=5) operational routing scenarios
    policy_cases = [
        (
            "billing_remedy_k5",
            "Which primary outcome is the customer actually requesting?",
            "Khách hàng thực sự đang yêu cầu kết quả chính nào?",
            [
                ChoiceOption(id="full_refund", description="Full monetary refund returned to original payment method"),
                ChoiceOption(id="partial_credit", description="Partial invoice credit or discount while keeping active service"),
                ChoiceOption(id="replacement_fix", description="Replacement unit or immediate technical fix without canceling"),
                ChoiceOption(id="plan_change", description="Modify subscription tier, seats, or billing cadence going forward"),
                ChoiceOption(id="info_only", description="Clarification, receipt copy, or status confirmation only"),
            ],
            [
                ("Keep our account running, just credit 20% off next month's bill for the 6-hour downtime.", "partial_credit"),
                ("Cancel the order completely and put the full $290 back on my Visa card.", "full_refund"),
                ("We love the product—just ship a working replacement sensor ASAP so we can swap the defective one.", "replacement_fix"),
                ("Drop us from 25 seats to 15 seats starting next renewal date; no refund needed for this month.", "plan_change"),
                ("Could you confirm whether wire #8812 cleared and email the VAT invoice for accounting?", "info_only"),
                ("Giữ tài khoản hoạt động bình thường, chỉ cần trừ 20% vào kỳ cước tháng sau do sự cố gián đoạn.", "partial_credit"),
                ("Hủy toàn bộ đơn này và hoàn đủ 2,9 triệu về thẻ Visa gốc giúp mình.", "full_refund"),
                ("Hạ gói từ 25 xuống 15 tài khoản từ chu kỳ gia hạn tới, tháng này không cần hoàn tiền.", "plan_change"),
            ],
        ),
        (
            "close_intent_pair_k2",
            "Distinguish the customer's exact primary intent between these two similar categories.",
            "Phân biệt chính xác ý định chính của khách hàng giữa hai nhóm rất gần nhau này.",
            [
                ChoiceOption(id="cancel_service", description="Permanently terminate or close the subscription/contract"),
                ChoiceOption(id="pause_or_modify", description="Temporarily pause, downgrade, or adjust schedule without permanent cancellation"),
            ],
            [
                ("We're shutting down the branch next month, so please close the account permanently after this billing cycle.", "cancel_service"),
                ("Our project is on hold for 60 days—can we freeze billing until August and keep our workspace intact?", "pause_or_modify"),
                ("Chi nhánh bên mình giải thể tháng sau nên nhờ đóng vĩnh viễn tài khoản sau kỳ cước này.", "cancel_service"),
                ("Dự án tạm dừng 2 tháng, bên bạn cho mình bảo lưu tài khoản tới tháng 8 được không?", "pause_or_modify"),
            ],
        ),
        (
            "escalation_owner_k4",
            "Which specialist queue should own this case next?",
            "Đội chuyên trách nào nên tiếp nhận xử lý hồ sơ này tiếp theo?",
            [
                ChoiceOption(id="tier1_support", description="Standard front-line support for routine self-service or FAQ answers"),
                ChoiceOption(id="billing_finance", description="Billing & AR team for duplicate charges, tax invoices, or payment reversals"),
                ChoiceOption(id="engineering_oncall", description="Engineering on-call for reproducible API/webhook bugs or data corruption"),
                ChoiceOption(id="legal_compliance", description="Legal, privacy, or compliance team for GDPR deletion, regulatory threats, or MSA breach"),
            ],
            [
                ("Our webhook listener receives duplicate event IDs with corrupted UTF-8 payloads since release 4.2.", "engineering_oncall"),
                ("Under GDPR Article 17, we formally request certified deletion of all EU customer records within 30 days.", "legal_compliance"),
                ("You charged our corporate card twice for invoice INV-904; please reverse the duplicate posting.", "billing_finance"),
                ("How do I reset two-factor authentication for a new employee?", "tier1_support"),
                ("Từ bản cập nhật 4.2, webhook bên mình liên tục nhận trùng sự kiện và lỗi mã hóa UTF-8.", "engineering_oncall"),
                ("Thẻ công ty bị trừ trùng hai lần cho hóa đơn INV-904, nhờ hoàn giao dịch bị lặp.", "billing_finance"),
            ],
        ),
    ]

    for i in range(n_policy):
        fam, en_q, vi_q, opts, exs = policy_cases[i % len(policy_cases)]
        body, gold_id = exs[(i // len(policy_cases)) % len(exs)]
        is_vi = any(ord(ch) > 127 for ch in body)
        lang = "vi" if is_vi else "en"
        case_no = 80000 + seed * 100 + i
        header = f"Yêu cầu #{case_no}:" if is_vi else f"Case #{case_no}:"
        txt = f"{header} {body}"
        state = txt if i % 2 == 0 else {"case_id": f"C-{case_no}", "customer_message": body}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-polchoice-{i:04d}",
                group_id=f"{id_prefix}-polchoice-{fam}-{i:04d}",
                split=split,
                schema_family=f"v13_policy_{fam}",
                schema_id=f"v13-policy-{fam}",
                state_lang=lang,
                question_lang=lang,
                option_lang="en",
                state=state,
                question=ChoiceQuestion(instructions=vi_q if is_vi else en_q, options=opts),
                gold_id=gold_id,
                gold_source="v13_policy_close_choice",
                metadata={"source": "v13_policy_choice", "teacher_mode": "thinking_marginal"},
            )
        )
    return samples


def _make_disjoint_yelp_sst_stsb_score(
    sources: V12ExternalSources,
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_yelp: int,
    n_sst5: int,
    n_stsb: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    """Sample strictly disjoint Yelp/SST-5/STS-B rows with varied 3/4/5-level qualitative rubrics."""
    rng = random.Random(seed)
    samples: list[DecisionSample] = []

    # Yelp (4-level 0..3 & 5-level 0..4)
    yelp_clean = []
    for r in sources.yelp_train:
        txt = _normalize_text(r["text"], max_chars=950)
        if not txt:
            continue
        fp = _text_fingerprint(txt)
        if fp in excluded_fps:
            continue
        yelp_clean.append({"text": txt, "label": int(r["label"]), "fp": fp})
    picked_y = _stratified_pick(yelp_clean, lambda r: r["label"], n_yelp, rng)
    lvl4_risk = [
        ScoreLevel(value=0, description="No service issue; enthusiastic recommendation"),
        ScoreLevel(value=1, description="Minor nitpick; generally satisfied experience"),
        ScoreLevel(value=2, description="Notable frustration or service failure needing attention"),
        ScoreLevel(value=3, description="Severe breakdown; strong warning to avoid or demand refund"),
    ]
    lvl5_sat = [
        ScoreLevel(value=0, description="Extremely poor experience; major complaints"),
        ScoreLevel(value=1, description="Below expectations with recurring issues"),
        ScoreLevel(value=2, description="Average, mixed, or mediocre experience"),
        ScoreLevel(value=3, description="Good, enjoyable experience overall"),
        ScoreLevel(value=4, description="Outstanding, flawless experience"),
    ]
    for i, r in enumerate(picked_y):
        excluded_fps.add(r["fp"])
        lbl = r["label"]
        use_4 = (i % 2 == 0)
        if use_4:
            mapped = {4: 0, 3: 1, 2: 1, 1: 2, 0: 3}[lbl]
            q = ScoreQuestion(
                instructions="Rate the severity of customer dissatisfaction and service failure in this review.",
                levels=lvl4_risk,
            )
            gold = str(mapped)
        else:
            q = ScoreQuestion(
                instructions="Rate the overall customer satisfaction reflected in this review.",
                levels=lvl5_sat,
            )
            gold = str(lbl)
        state: Any = r["text"] if i % 2 == 0 else {"customer_review": r["text"]}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-yelp-{i:04d}",
                group_id=f"{id_prefix}-yelp-{i:04d}",
                split=split,
                schema_family="v13_yelp_score_4" if use_4 else "v13_yelp_score_5",
                schema_id=f"v13-yelp-k{4 if use_4 else 5}",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="yelp_review_full_v13",
                metadata={"source": "yelp_review_full", "teacher_mode": "thinking_marginal"},
            )
        )

    # SST-5 (3-level 0..2 and 5-level 0..4)
    sst_clean = []
    for r in sources.sst5_train:
        txt = _normalize_text(r["text"], max_chars=500)
        if not txt:
            continue
        fp = _text_fingerprint(txt)
        if fp in excluded_fps:
            continue
        sst_clean.append({"text": txt, "label": int(r["label"]), "fp": fp})
    picked_s = _stratified_pick(sst_clean, lambda r: r["label"], n_sst5, rng)
    lvl3 = [
        ScoreLevel(value=0, description="Negative or critical sentiment"),
        ScoreLevel(value=1, description="Neutral or mixed sentiment"),
        ScoreLevel(value=2, description="Positive or appreciative sentiment"),
    ]
    for i, r in enumerate(picked_s):
        excluded_fps.add(r["fp"])
        lbl = r["label"]
        use_3 = (i % 2 == 0)
        if use_3:
            mapped = 0 if lbl <= 1 else (1 if lbl == 2 else 2)
            q = ScoreQuestion(instructions="Rate the overall sentiment polarity on a 3-point scale.", levels=lvl3)
            gold = str(mapped)
        else:
            q = ScoreQuestion(instructions="Rate the overall tone positivity from 0 to 4.", levels=lvl5_sat)
            gold = str(lbl)
        state = r["text"] if i % 2 == 0 else {"excerpt": r["text"]}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-sst5-{i:04d}",
                group_id=f"{id_prefix}-sst5-{i:04d}",
                split=split,
                schema_family="v13_sst5_score_3" if use_3 else "v13_sst5_score_5",
                schema_id=f"v13-sst5-k{3 if use_3 else 5}",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="setfit_sst5_v13",
                metadata={"source": "sst5", "teacher_mode": "thinking_marginal"},
            )
        )

    # STS-B (4-level 0..3 similarity)
    stsb_clean = []
    for r in sources.stsb_train:
        s1 = _normalize_text(r["sentence1"], max_chars=400)
        s2 = _normalize_text(r["sentence2"], max_chars=400)
        if not s1 or not s2:
            continue
        raw = f"Sentence A: {s1}\nSentence B: {s2}"
        fp = _text_fingerprint(raw)
        if fp in excluded_fps:
            continue
        sc = float(r["score"])
        b4 = min(3, max(0, int(round(sc * 3.0))))
        stsb_clean.append({"s1": s1, "s2": s2, "raw": raw, "b4": b4, "fp": fp})
    picked_b = _stratified_pick(stsb_clean, lambda r: r["b4"], n_stsb, rng)
    lvl4_sim = [
        ScoreLevel(value=0, description="Unrelated topics or completely different meanings"),
        ScoreLevel(value=1, description="Loosely related topic with different key facts"),
        ScoreLevel(value=2, description="Substantially similar meaning with minor detail differences"),
        ScoreLevel(value=3, description="Equivalent or nearly identical meaning"),
    ]
    for i, r in enumerate(picked_b):
        excluded_fps.add(r["fp"])
        state = r["raw"] if i % 2 == 0 else {"sentence_a": r["s1"], "sentence_b": r["s2"]}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-stsb-{i:04d}",
                group_id=f"{id_prefix}-stsb-{i:04d}",
                split=split,
                schema_family="v13_stsb_score_4",
                schema_id="v13-stsb-k4",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ScoreQuestion(
                    instructions="Rate the semantic equivalence between Sentence A and Sentence B.",
                    levels=lvl4_sim,
                ),
                gold_id=str(r["b4"]),
                gold_source="stsb_v13",
                metadata={"source": "stsb", "teacher_mode": "thinking_marginal"},
            )
        )
    return samples


def build_b2_plus_coupled_partners(
    base_samples: Sequence[DecisionSample],
    *,
    n_permutation: int = 1000,
    n_option_closure: int = 900,
    n_remove_iia: int = 700,
    n_partition_merge: int = 800,
    n_choice_bridge: int = 1000,
    n_score_bridge: int = 1200,
    n_noul_neg: int = 800,
    seed: int = 131,
) -> list[DecisionSample]:
    """Generate 7-family b2+ coupled partners with 100% unique base_sample_id (zero orphan pairs)."""
    rng = random.Random(seed)
    used_base: set[str] = set()
    partners: list[DecisionSample] = []

    noul_pool = [s for s in base_samples if isinstance(s.question, NoulQuestion)]
    choice_k2plus = [s for s in base_samples if isinstance(s.question, ChoiceQuestion) and len(s.question.options) >= 2]
    choice_k3plus = [s for s in base_samples if isinstance(s.question, ChoiceQuestion) and len(s.question.options) >= 3]
    choice_k4plus = [s for s in base_samples if isinstance(s.question, ChoiceQuestion) and len(s.question.options) >= 4]
    score_pool = [s for s in base_samples if isinstance(s.question, ScoreQuestion) and len(s.question.levels) >= 3]
    score_k4plus = [s for s in score_pool if len(s.question.levels) >= 4]

    for pool in (noul_pool, choice_k2plus, choice_k3plus, choice_k4plus, score_pool, score_k4plus):
        rng.shuffle(pool)

    # 1. option_permutation (Choice K>=3 & Score K>=3, 60% Choice / 40% Score)
    perm_candidates = choice_k3plus[: int(n_permutation * 0.65)] + score_pool[: int(n_permutation * 0.5)]
    rng.shuffle(perm_candidates)
    cnt = 0
    for s in perm_candidates:
        if cnt >= n_permutation:
            break
        if s.sample_id in used_base:
            continue
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2perm",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_perm",
                schema_id=f"{s.schema_id}-perm",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=s.question,
                gold_id=s.gold_id,
                gold_source=f"{s.gold_source}_b2_perm",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "permutation_equivariant",
                        "permutation_offset": 1,
                        "relation_family": "option_permutation",
                    },
                },
            )
        )
        cnt += 1

    # 2. option_closure / pairwise_iia (reduce Choice K>=3 down to K=2!)
    cnt = 0
    for s in choice_k3plus:
        if cnt >= n_option_closure:
            break
        if s.sample_id in used_base:
            continue
        assert isinstance(s.question, ChoiceQuestion)
        k = len(s.question.options)
        gold_idxs = [i for i, o in enumerate(s.question.options) if o.id == s.gold_id]
        non_gold = [i for i, o in enumerate(s.question.options) if o.id != s.gold_id]
        if gold_idxs and non_gold:
            pair_idxs = sorted([gold_idxs[0], rng.choice(non_gold)])
        else:
            pair_idxs = sorted(rng.sample(range(k), 2))
        sub_opts = [s.question.options[i] for i in pair_idxs]
        kept_gold = s.gold_id if any(o.id == s.gold_id for o in sub_opts) else None
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2clos",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_closure",
                schema_id=f"{s.schema_id}-closure",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=ChoiceQuestion(instructions=s.question.instructions, options=sub_opts),
                gold_id=kept_gold,
                gold_source=f"{s.gold_source}_b2_closure",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "subset_renorm",
                        "keep_indices": pair_idxs,
                        "relation_family": "option_closure",
                    },
                },
            )
        )
        cnt += 1

    # 3. remove_option_iia (drop 1 non-gold option from Choice K>=4)
    cnt = 0
    for s in choice_k4plus:
        if cnt >= n_remove_iia:
            break
        if s.sample_id in used_base:
            continue
        assert isinstance(s.question, ChoiceQuestion)
        k = len(s.question.options)
        non_gold = [i for i, o in enumerate(s.question.options) if o.id != s.gold_id]
        drop_i = rng.choice(non_gold) if non_gold else rng.randrange(k)
        keep = [i for i in range(k) if i != drop_i]
        sub_opts = [s.question.options[i] for i in keep]
        kept_gold = s.gold_id if any(o.id == s.gold_id for o in sub_opts) else None
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2iia",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_iia",
                schema_id=f"{s.schema_id}-iia",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=ChoiceQuestion(instructions=s.question.instructions, options=sub_opts),
                gold_id=kept_gold,
                gold_source=f"{s.gold_source}_b2_iia",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "subset_renorm",
                        "keep_indices": keep,
                        "relation_family": "remove_option_iia",
                    },
                },
            )
        )
        cnt += 1

    # 4. partition_merge (merge 2 options into 1 combined option on Choice K>=4 and Score K>=4)
    merge_pool = choice_k4plus + score_k4plus
    rng.shuffle(merge_pool)
    cnt = 0
    for s in merge_pool:
        if cnt >= n_partition_merge:
            break
        if s.sample_id in used_base:
            continue
        if isinstance(s.question, ChoiceQuestion):
            opts = s.question.options
            k = len(opts)
            m_i = rng.randrange(k - 1)
            m_j = m_i + 1
            groups: list[list[int]] = []
            new_opts: list[ChoiceOption] = []
            gold_new: str | None = None
            idx = 0
            while idx < k:
                if idx == m_i:
                    groups.append([m_i, m_j])
                    comb_id = f"{opts[m_i].id}_or_{opts[m_j].id}"[:48]
                    comb_desc = f"Either ({opts[m_i].description}) OR ({opts[m_j].description})"
                    new_opts.append(ChoiceOption(id=comb_id, description=comb_desc))
                    if s.gold_id in (opts[m_i].id, opts[m_j].id):
                        gold_new = comb_id
                    idx += 2
                else:
                    groups.append([idx])
                    new_opts.append(opts[idx])
                    if s.gold_id == opts[idx].id:
                        gold_new = opts[idx].id
                    idx += 1
            new_q: Any = ChoiceQuestion(instructions=s.question.instructions, options=new_opts)
        else:
            assert isinstance(s.question, ScoreQuestion)
            lvls = s.question.levels
            k = len(lvls)
            m_i = rng.randrange(k - 1)
            m_j = m_i + 1
            groups = []
            new_lvls: list[ScoreLevel] = []
            gold_new = None
            canon = s.question.canonical_option_ids()
            gold_pos = canon.index(s.gold_id) if (s.gold_id in canon) else -1
            idx = 0
            new_val = 0
            while idx < k:
                if idx == m_i:
                    groups.append([m_i, m_j])
                    comb_desc = f"Either {lvls[m_i].description} OR {lvls[m_j].description}"
                    new_lvls.append(ScoreLevel(value=new_val, description=comb_desc))
                    if gold_pos in (m_i, m_j):
                        gold_new = str(new_val)
                    idx += 2
                else:
                    groups.append([idx])
                    new_lvls.append(ScoreLevel(value=new_val, description=lvls[idx].description))
                    if gold_pos == idx:
                        gold_new = str(new_val)
                    idx += 1
                new_val += 1
            new_q = ScoreQuestion(instructions=s.question.instructions, levels=new_lvls)

        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2mrg",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_merge",
                schema_id=f"{s.schema_id}-merge",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=new_q,
                gold_id=gold_new,
                gold_source=f"{s.gold_source}_b2_merge",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "partition_merge",
                        "merge_groups": groups,
                        "relation_family": "partition_merge",
                    },
                },
            )
        )
        cnt += 1

    # 5. choice_indicator & choice_complement (diverse EN/VI templates)
    en_ind_tpls = [
        "For the question '{q}', is '{opt}' the best answer?",
        "Does the option '{opt}' correctly answer: {q}",
        "Would you select '{opt}' when asked: {q}",
    ]
    en_comp_tpls = [
        "For the question '{q}', is the best answer something OTHER than '{opt}'?",
        "Is '{opt}' NOT the right choice for: {q}",
        "Should an option different from '{opt}' be chosen for: {q}",
    ]
    vi_ind_tpls = [
        "Với câu hỏi '{q}', lựa chọn '{opt}' có phải đáp án đúng nhất không?",
        "Đáp án '{opt}' có đúng cho câu hỏi: {q}",
    ]
    vi_comp_tpls = [
        "Với câu hỏi '{q}', đáp án đúng có phải là lựa chọn KHÁC '{opt}' không?",
        "Lựa chọn '{opt}' có KHÔNG phải là đáp án đúng cho câu hỏi: {q}",
    ]
    cnt = 0
    for idx, s in enumerate(choice_k2plus):
        if cnt >= n_choice_bridge:
            break
        if s.sample_id in used_base:
            continue
        assert isinstance(s.question, ChoiceQuestion)
        k = len(s.question.options)
        gold_idxs = [i for i, o in enumerate(s.question.options) if o.id == s.gold_id]
        non_gold = [i for i, o in enumerate(s.question.options) if o.id != s.gold_id]
        target_i = gold_idxs[0] if (idx % 2 == 0 and gold_idxs) else (rng.choice(non_gold) if non_gold else rng.randrange(k))
        opt = s.question.options[target_i]
        is_comp = (cnt % 2 == 1)
        if is_comp:
            ev_mask = [j != target_i for j in range(k)]
            rel = "choice_complement"
            tpl = rng.choice(vi_comp_tpls if s.question_lang == "vi" else en_comp_tpls)
        else:
            ev_mask = [j == target_i for j in range(k)]
            rel = "choice_indicator"
            tpl = rng.choice(vi_ind_tpls if s.question_lang == "vi" else en_ind_tpls)
        inst = tpl.format(q=s.question.instructions, opt=opt.description)
        gold_noul: str | None = None
        if s.gold_id is not None:
            g_match = (opt.id == s.gold_id)
            gold_noul = ("false" if g_match else "true") if is_comp else ("true" if g_match else "false")
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2{rel[:4]}",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_{rel}",
                schema_id=f"{s.schema_id}-{rel}",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold_noul,
                gold_source=f"{s.gold_source}_b2_{rel}",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": ev_mask,
                        "relation_family": rel,
                    },
                },
            )
        )
        cnt += 1

    # 6. score_cumulative (>= t and < t) & score_complement (!= t) with diverse templates
    en_ge_tpls = [
        "On the scale '{q}', is the score at least {v} ({desc})?",
        "For '{q}', does the rating reach level {v} ({desc}) or higher?",
        "Is the appropriate level for '{q}' greater than or equal to {v} ({desc})?",
    ]
    en_lt_tpls = [
        "On the scale '{q}', is the score strictly below level {v} ({desc})?",
        "For '{q}', is the appropriate level lower than {v} ({desc})?",
    ]
    en_ne_tpls = [
        "On the scale '{q}', is the score anything OTHER than level {v} ({desc})?",
        "For '{q}', is level {v} ({desc}) NOT the exact rating?",
    ]
    vi_ge_tpls = [
        "Trên thang '{q}', mức điểm có đạt từ {v} ({desc}) trở lên không?",
        "Với tiêu chí '{q}', đánh giá có ở mức {v} ({desc}) hoặc cao hơn không?",
    ]
    vi_ne_tpls = [
        "Trên thang '{q}', mức điểm có khác mức {v} ({desc}) không?",
    ]
    cnt = 0
    for s in score_pool:
        if cnt >= n_score_bridge:
            break
        if s.sample_id in used_base:
            continue
        assert isinstance(s.question, ScoreQuestion)
        k = len(s.question.levels)
        mode_mod = cnt % 20
        if mode_mod < 9:
            t = rng.randrange(1, k)
            lvl = s.question.levels[t]
            ev_mask = [j >= t for j in range(k)]
            rel = "score_cumulative"
            tpl = rng.choice(vi_ge_tpls if s.question_lang == "vi" else en_ge_tpls)
        elif mode_mod < 13:
            t = rng.randrange(1, k)
            lvl = s.question.levels[t]
            ev_mask = [j < t for j in range(k)]
            rel = "score_cumulative_below"
            tpl = (
                "Trên thang '{q}', mức điểm có thấp hơn mức {v} ({desc}) không?"
                if s.question_lang == "vi"
                else rng.choice(en_lt_tpls)
            )
        else:
            t = rng.randrange(k)
            lvl = s.question.levels[t]
            ev_mask = [j != t for j in range(k)]
            rel = "score_complement"
            tpl = rng.choice(vi_ne_tpls if s.question_lang == "vi" else en_ne_tpls)
        inst = tpl.format(q=s.question.instructions, v=lvl.value, desc=lvl.description)
        gold_noul = None
        if s.gold_id is not None:
            canon = s.question.canonical_option_ids()
            if s.gold_id in canon:
                gold_noul = "true" if ev_mask[canon.index(s.gold_id)] else "false"
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2sc{cnt % 10}",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_{rel}",
                schema_id=f"{s.schema_id}-{rel}",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold_noul,
                gold_source=f"{s.gold_source}_b2_{rel}",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": ev_mask,
                        "relation_family": rel,
                    },
                },
            )
        )
        cnt += 1

    # 7. noul_negation (both explicit wrapper & natural negation)
    en_neg_tpls = [
        "Is the following statement FALSE: {q}",
        "Is it NOT the case that: {q}",
        "Does the provided state fail to confirm (or contradict): {q}",
    ]
    vi_neg_tpls = [
        "Nhận định sau có SAI hoặc KHÔNG được xác nhận không: {q}",
        "Có phải điều sau KHÔNG đúng: {q}",
    ]
    cnt = 0
    for s in noul_pool:
        if cnt >= n_noul_neg:
            break
        if s.sample_id in used_base:
            continue
        assert isinstance(s.question, NoulQuestion)
        tpl = rng.choice(vi_neg_tpls if s.question_lang == "vi" else en_neg_tpls)
        inst = tpl.format(q=s.question.instructions)
        gold_neg = None
        if s.gold_id == "true":
            gold_neg = "false"
        elif s.gold_id == "false":
            gold_neg = "true"
        used_base.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2neg",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_neg",
                schema_id=f"{s.schema_id}-neg",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold_neg,
                gold_source=f"{s.gold_source}_b2_neg",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": [False, True],
                        "relation_family": "noul_negation",
                    },
                },
            )
        )
        cnt += 1

    return partners


def build_v1_3_dataset_suite(
    *,
    v1_train_gold: Sequence[DecisionSample],
    v1_2_base_new: Sequence[DecisionSample],
    v1_cal_fit: Sequence[DecisionSample],
    sources: V12ExternalSources,
    seed: int = 131,
    n_new_score_mt: int = 300,
    n_new_score_yelp: int = 300,
    n_new_score_sst5: int = 100,
    n_new_score_stsb: int = 100,
    n_new_noul_mnli: int = 300,
    n_new_noul_dialogue: int = 300,
    n_new_choice_mnli: int = 300,
    n_new_choice_policy: int = 300,
    pair_counts: dict[str, int] | None = None,
) -> tuple[dict[str, list[DecisionSample]], dict[str, Any]]:
    """Build complete v1.3 (b2+) dataset splits with leakage audit and deterministic manifest."""
    existing_base = list(v1_train_gold) + list(v1_2_base_new)
    excluded_fps = {_text_fingerprint(s.state) for s in existing_base}
    excluded_fps.update(_text_fingerprint(s.state) for s in v1_cal_fit)

    # 1. Build 2,000 new hard/nuanced base samples for System-2 thinking marginals
    new_mt_score = _make_multiturn_nuanced_score_samples(
        split="train_pilot", n=n_new_score_mt, seed=seed + 1, id_prefix="v13tr"
    )
    new_ext_score = _make_disjoint_yelp_sst_stsb_score(
        sources,
        excluded_fps=excluded_fps,
        split="train_pilot",
        n_yelp=n_new_score_yelp,
        n_sst5=n_new_score_sst5,
        n_stsb=n_new_score_stsb,
        seed=seed + 2,
        id_prefix="v13tr",
    )
    new_noul = _make_subtle_noul_samples(
        sources.mnli_train,
        excluded_fps=excluded_fps,
        split="train_pilot",
        n_mnli=n_new_noul_mnli,
        n_dialogue=n_new_noul_dialogue,
        seed=seed + 3,
        id_prefix="v13tr",
    )
    new_choice = _make_close_choice_samples(
        sources.mnli_train,
        excluded_fps=excluded_fps,
        split="train_pilot",
        n_mnli=n_new_choice_mnli,
        n_policy=n_new_choice_policy,
        seed=seed + 4,
        id_prefix="v13tr",
    )
    train_base_v13_new = new_mt_score + new_ext_score + new_noul + new_choice
    all_base = existing_base + train_base_v13_new

    # 2. Build 6,400 coupled b2+ metamorphic partner rows (100% unique base_sample_id)
    pc = pair_counts or {}
    train_pairs_v13 = build_b2_plus_coupled_partners(
        all_base,
        n_permutation=pc.get("option_permutation", 1000),
        n_option_closure=pc.get("option_closure", 900),
        n_remove_iia=pc.get("remove_option_iia", 700),
        n_partition_merge=pc.get("partition_merge", 800),
        n_choice_bridge=pc.get("choice_bridge", 1000),
        n_score_bridge=pc.get("score_bridge", 1200),
        n_noul_neg=pc.get("noul_negation", 800),
        seed=seed + 10,
    )
    train_full_b2_plus = all_base + train_pairs_v13

    # 3. Held-out dev_ext_v13 (500 rows, completely disjoint group_ids & text fingerprints)
    dev_ext_score = _make_disjoint_yelp_sst_stsb_score(
        V12ExternalSources(
            sst5_train=sources.sst5_val,
            sst5_val=sources.sst5_val,
            stsb_train=sources.stsb_val,
            stsb_val=sources.stsb_val,
            yelp_train=sources.yelp_train,
            mnli_train=sources.mnli_val,
            mnli_val=sources.mnli_val,
            provenance=sources.provenance,
        ),
        excluded_fps=excluded_fps,
        split="dev",
        n_yelp=min(100, max(10, n_new_score_yelp // 3)),
        n_sst5=min(50, max(5, n_new_score_sst5 // 2)),
        n_stsb=min(50, max(5, n_new_score_stsb // 2)),
        seed=seed + 20,
        id_prefix="v13dev",
    )
    dev_ext_noul = _make_subtle_noul_samples(
        sources.mnli_val,
        excluded_fps=excluded_fps,
        split="dev",
        n_mnli=min(75, max(5, n_new_noul_mnli // 4)),
        n_dialogue=min(75, max(5, n_new_noul_dialogue // 4)),
        seed=seed + 21,
        id_prefix="v13dev",
    )
    dev_ext_choice = _make_close_choice_samples(
        sources.mnli_val,
        excluded_fps=excluded_fps,
        split="dev",
        n_mnli=min(75, max(5, n_new_choice_mnli // 4)),
        n_policy=min(75, max(5, n_new_choice_policy // 4)),
        seed=seed + 22,
        id_prefix="v13dev",
    )
    dev_ext_v13 = dev_ext_score + dev_ext_noul + dev_ext_choice

    # 4. Held-out cal_fit_v13 (v1/cal_fit + 400 disjoint v1.3 nuanced samples)
    cal_extra_score = _make_disjoint_yelp_sst_stsb_score(
        V12ExternalSources(
            sst5_train=sources.sst5_val,
            sst5_val=sources.sst5_val,
            stsb_train=sources.stsb_val,
            stsb_val=sources.stsb_val,
            yelp_train=sources.yelp_train,
            mnli_train=sources.mnli_val,
            mnli_val=sources.mnli_val,
            provenance=sources.provenance,
        ),
        excluded_fps=excluded_fps,
        split="cal_fit",
        n_yelp=min(100, max(6, n_new_score_yelp // 3)),
        n_sst5=min(50, max(4, n_new_score_sst5 // 2)),
        n_stsb=min(50, max(4, n_new_score_stsb // 2)),
        seed=seed + 30,
        id_prefix="v13cal",
    )
    cal_extra_noul = _make_subtle_noul_samples(
        sources.mnli_val,
        excluded_fps=excluded_fps,
        split="cal_fit",
        n_mnli=min(50, max(4, n_new_noul_mnli // 6)),
        n_dialogue=min(50, max(4, n_new_noul_dialogue // 6)),
        seed=seed + 31,
        id_prefix="v13cal",
    )
    cal_extra_choice = _make_close_choice_samples(
        sources.mnli_val,
        excluded_fps=excluded_fps,
        split="cal_fit",
        n_mnli=min(50, max(4, n_new_choice_mnli // 6)),
        n_policy=min(50, max(4, n_new_choice_policy // 6)),
        seed=seed + 32,
        id_prefix="v13cal",
    )
    cal_fit_v13 = list(v1_cal_fit) + cal_extra_score + cal_extra_noul + cal_extra_choice

    # 5. Strict cross-split leakage audit
    leakage = audit_split_leakage(train_full_b2_plus + dev_ext_v13 + cal_fit_v13)
    if not leakage.ok:
        raise RuntimeError(
            f"v1_3 leakage audit failed: dup_samples={leakage.duplicate_sample_ids[:5]}, "
            f"overlap_groups={leakage.overlapping_group_ids[:5]}"
        )

    rel_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    for p in train_pairs_v13:
        b2m = p.metadata["b2_pair"]
        rel_counts[b2m["relation_family"]] = rel_counts.get(b2m["relation_family"], 0) + 1
        kind_counts[b2m["pair_kind"]] = kind_counts.get(b2m["pair_kind"], 0) + 1

    pure10k_rows, pure10k_stats = build_pure_10k_b2_plus_split(
        train_full_b2_plus,
        {s.sample_id for s in existing_base},
    )

    splits = {
        "train_base_v13_reused_10k": list(existing_base),
        "train_base_v13_new": train_base_v13_new,
        "train_pairs_v13": train_pairs_v13,
        "train_full_b2_plus": train_full_b2_plus,
        "train_full_b2_plus_pure10k": pure10k_rows,
        "dev_ext_v13": dev_ext_v13,
        "cal_fit_v13": cal_fit_v13,
    }
    manifest = {
        "version": "v1_3",
        "seed": seed,
        "counts": {k: len(v) for k, v in splits.items()},
        "reused_base_count": len(existing_base),
        "new_thinking_marginal_base_count": len(train_base_v13_new),
        "pair_relation_counts": rel_counts,
        "pair_kind_counts": kind_counts,
        "pure10k_stats": pure10k_stats,
        "leakage_ok": leakage.ok,
        "sources": sources.provenance,
    }
    return splits, manifest


def build_pure_10k_b2_plus_split(
    full_b2_plus: Sequence[DecisionSample],
    allowed_base_ids: Set[str],
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Filter a v1_3 b2+ dataset strictly to pre-labeled base IDs and their coupled partners.

    Guarantees 100% teacher soft-label coverage (zero orphan pairs, zero unlabeled rows)
    while keeping all 4 b2+ metamorphic families intact for immediate L4 training.
    """
    base_rows: list[DecisionSample] = []
    pair_rows: list[DecisionSample] = []
    for sample in full_b2_plus:
        b2m = (sample.metadata or {}).get("b2_pair")
        if isinstance(b2m, dict):
            if str(b2m.get("base_sample_id", "")) in allowed_base_ids:
                pair_rows.append(sample)
        elif sample.sample_id in allowed_base_ids:
            base_rows.append(sample)

    kept_base_ids = {s.sample_id for s in base_rows}
    pair_rows = [p for p in pair_rows if str(p.metadata["b2_pair"]["base_sample_id"]) in kept_base_ids]

    rel_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    for p in pair_rows:
        b2m = p.metadata["b2_pair"]
        rel_counts[b2m["relation_family"]] = rel_counts.get(b2m["relation_family"], 0) + 1
        kind_counts[b2m["pair_kind"]] = kind_counts.get(b2m["pair_kind"], 0) + 1

    rows = base_rows + pair_rows
    stats = {
        "base_count": len(base_rows),
        "pair_count": len(pair_rows),
        "total_count": len(rows),
        "pair_kind_counts": kind_counts,
        "pair_relation_counts": rel_counts,
    }
    return rows, stats


def write_v1_3_suite(out_dir: Path, splits: dict[str, list[DecisionSample]], manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(row.model_dump_json() + "\n")
    (out_dir / "manifest_v1_3.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
