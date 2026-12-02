"""Operator-owned role prompts; user questions remain in the human channel."""

import json

from researchflow.collaboration.contracts import (
    DelegationPlan,
    FullTextReport,
    LiteratureReport,
)
from researchflow.collaboration.control import Synthesis, answer_policy_schema
from researchflow.collaboration.native import (
    LEAD_PROMPT,
    LITERATURE_PROMPT,
    FULLTEXT_PROMPT,
)


def lead_prompt(session):
    return (
        LEAD_PROMPT
        + "\n宿主关联标识request_id="
        + session.boundary.request_id
        + "；唯一library_id="
        + session.boundary.library_id
        + "。两份任务的request_id必须与此一致，subtask_id各不相同。"
        "第一次响应实际调用两个原生task；计划只用于组织，不单独输出计划后结束。"
        "任务prompt是下述任务schema中的独立角色对象JSON字符串，不能发送整个计划；"
        "subagent_type分别使用researchflow-literature和researchflow-fulltext。"
        "每份prompt JSON必须显式包含role：文献为literature，全文为fulltext；不能因subagent_type已指定而省略role。"
        "收到两份回传后不再委派。最终只输出一个Synthesis JSON对象，不带代码围栏或尾随说明。"
        "最终answer原样复制已验收全文报告的answer，不改写、不拆分、不增加事实；"
        "全文报告失败时answer必须insufficient_evidence、claims=[]并说明缺口。"
        "题录事实只写summary及metadata_evidence_ids，不冒充PDF页码引用；"
        "任何子项未completed都不能整体completed，缺口写gaps。claim_support_verified=false。"
        + f"answer最多{session.answer_claim_limit}条claims。任务schema："
        + json.dumps(DelegationPlan.model_json_schema(), ensure_ascii=False)
        + "\n最终schema："
        + json.dumps(
            answer_policy_schema(Synthesis, session.answer_claim_limit),
            ensure_ascii=False,
        )
    )


def specialist_prompt(role, claim_limit=3):
    prompt, model = (
        (LITERATURE_PROMPT, LiteratureReport)
        if role == "literature"
        else (FULLTEXT_PROMPT, FullTextReport)
    )
    return (
        prompt
        + (
            f"\n本次宿主要求answer.claims最多{claim_limit}条，超过会整份拒收，不自动截断。"
            if role == "fulltext"
            else ""
        )
        + (
            "\n仅返回一个JSON对象，禁止代码围栏、前后说明、尾随文本。"
            "claim_support_verified必须false。全文answer.status仅answered/insufficient_evidence；"
            "answered时answer.reason=null；partial的缺失理由放报告顶层reason。"
            "引用quote_index须为工具提供的整数，不能为null。schema："
        )
        + json.dumps(
            answer_policy_schema(model, claim_limit)
            if role == "fulltext"
            else model.model_json_schema(),
            ensure_ascii=False,
        )
    )
