"""Deterministic reader view of accepted research data; no additional model call."""

import html
import re
from urllib.parse import urlsplit

from researchflow.retrieval.evidence import FullTextEvidence
from researchflow.schemas import Paper


def _text(value):
    # Provider/PDF strings are data, never active Markdown/HTML.
    text = html.escape(" ".join(str(value).split()), quote=False)
    # Escaped ordinary parentheses would activate the UI's LaTeX preprocessor.
    # Escaped brackets already prevent source-created Markdown links.
    return re.sub(r"([\\`*_{}\[\]#!|~$])", r"\\\1", text)


def _link(label, url):
    if url is None:
        return label
    raw = str(url)
    parsed = urlsplit(raw)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or any(c in raw for c in "<>\r\n")
    ):
        return label
    return f"[{label}](<{raw}>)"


def render_report(synthesis, metadata, evidence):
    """Caller must run validate_synthesis first; missing backing data fails closed."""
    statuses = {
        "completed": "本题研究已完成",
        "partial": "部分完成",
        "insufficient_evidence": "证据不足",
    }
    lines = [
        "# 科研文献分析",
        "",
        f"**状态：{statuses[synthesis.status]}**",
        "",
        "## 文献信息",
        "",
    ]
    for key in synthesis.metadata_evidence_ids:
        paper = Paper.model_validate(metadata[key])
        lines += [
            f"- **{_link(_text(paper.title), paper.url)}**",
            f"  作者：{_text('、'.join(paper.authors)) if paper.authors else '来源未提供'}；题录来源：{_text(paper.source)}。",
        ]
        label = "首次提交日期" if paper.source == "arxiv" else "出版日期"
        lines.append(
            f"  {label}：{paper.published_at.isoformat() if paper.published_at else '来源未提供完整日期'}；DOI：{_text(paper.doi) if paper.doi else '来源未提供'}。"
        )
    if not synthesis.metadata_evidence_ids:
        lines.append("本轮未取得可用题录。")
    lines += ["", "## 正文结论", ""]
    refs = {}
    for number, claim in enumerate(synthesis.answer.claims, 1):
        markers = []
        for citation in claim.citations:
            item = FullTextEvidence.model_validate(evidence[citation.evidence_id])
            if item.chunk.page_number != citation.page_number:
                raise ValueError("presentation_page_mismatch")
            quote = (
                citation.quote
                if citation.quote is not None
                else item.quote_candidates[citation.quote_index]
            )
            if quote not in item.chunk.text:
                raise ValueError("presentation_quote_mismatch")
            key = (item.evidence_id, quote)
            if key not in refs:
                refs[key] = (len(refs) + 1, item, quote)
            markers.append(f"[{refs[key][0]}]")
        lines.append(f"{number}. {_text(claim.text)} {' '.join(markers)}")
    if not synthesis.answer.claims:
        lines.append(_text(synthesis.answer.reason or "当前没有足够的相关正文证据。"))
    if refs:
        lines += ["", "## 原文依据", ""]
        for number, item, quote in refs.values():
            lines += [
                f"**[{number}] PDF 物理第 {item.chunk.page_number} 页** · {_link('来源页面', item.chunk.source_url)}",
                "",
                f"> {_text(quote)}",
                "",
            ]
    if synthesis.gaps:
        lines += ["", "## 尚缺证据", ""]
        lines += [f"- {_text(gap)}" for gap in synthesis.gaps]
    if any("(cid:" in quote for _, _, quote in refs.values()):
        lines += ["", "部分原文片段含字体编码噪声，公式与符号请核对 PDF 原页。"]
    lines += [
        "",
        "引用来源与页码已通过程序核对，结论仍需结合原文复核。"
        if refs
        else "本轮没有可核对的正文结论；题录或工具执行成功不等于已完成全文研究。",
        "",
    ]
    return "\n".join(lines)
