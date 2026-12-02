"""Group matching identifiers while keeping every supplied source record."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from researchflow.research.identifiers import ArxivIdentity, normalize_arxiv_id, normalize_doi, title_key
from researchflow.schemas import ContractModel, Paper

MAX_DEDUP_RECORDS = 500
IssueReason = Literal["doi_conflict", "arxiv_conflict", "arxiv_versions"]


class PaperGroup(ContractModel):
    """First-seen member is representative; raw members retain all provenance."""

    input_indices: list[int] = Field(min_length=1)
    members: list[Paper] = Field(min_length=1)
    matched_by: list[Literal["doi", "arxiv", "source_id"]] = Field(default_factory=list)


class DedupIssue(ContractModel):
    input_indices: list[int]
    reasons: list[IssueReason]


class DedupReport(ContractModel):
    input_count: int
    groups: list[PaperGroup]
    issues: list[DedupIssue] = Field(default_factory=list)
    title_candidates: list[list[int]] = Field(default_factory=list)

    @property
    def removed_count(self) -> int:
        return self.input_count - len(self.groups)


@dataclass
class _Facts:
    keys: set[tuple[str, ...]]
    dois: set[str]
    arxiv: set[ArxivIdentity]


def _facts(paper: Paper) -> _Facts:
    dois = {key for value in (paper.doi, str(paper.url) if paper.url else None) if (key := normalize_doi(value)) is not None}
    arxiv_values = [str(url) for url in (paper.url, paper.pdf_url) if url is not None]
    if paper.source == "arxiv":
        arxiv_values.append(paper.paper_id)
    arxiv = {key for value in arxiv_values if (key := normalize_arxiv_id(value)) is not None}
    keys = {("doi", key) for key in dois} | {("arxiv", key.work_id) for key in arxiv}
    # Opaque provider IDs are meaningful only inside their original source.
    # Known arXiv IDs must be recognized instead of falling back to bad text.
    if paper.source != "arxiv":
        keys.add(("source_id", paper.source, paper.paper_id))
    return _Facts(keys=keys, dois=dois, arxiv=arxiv)


def _issues(indices: list[int], facts: list[_Facts]) -> list[IssueReason]:
    dois = set().union(*(facts[index].dois for index in indices))
    arxiv = set().union(*(facts[index].arxiv for index in indices))
    reasons: list[IssueReason] = []
    if len(dois) > 1:
        reasons.append("doi_conflict")
    if len({identity.work_id for identity in arxiv}) > 1:
        reasons.append("arxiv_conflict")
    versions: dict[str, set[int | None]] = defaultdict(set)
    for identity in arxiv:
        versions[identity.work_id].add(identity.version)
    if any(len(values) > 1 for values in versions.values()):
        reasons.append("arxiv_versions")
    return reasons


def deduplicate_papers(papers: Sequence[Paper]) -> DedupReport:
    """Use identifier components; quarantine conflicts without order-based guesses.

    Different/unspecified arXiv versions remain separate. Titles produce hints
    only. All inputs are revalidated/copied, never modified or field-spliced.
    """
    if len(papers) > MAX_DEDUP_RECORDS:
        raise ValueError("Deduplication batch exceeds record limit")
    records = [Paper.model_validate(paper.model_dump(mode="python", warnings="error")) for paper in papers]
    facts = [_facts(paper) for paper in records]
    parents = list(range(len(records)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners: dict[tuple[str, ...], int] = {}
    for index, item in enumerate(facts):
        for key in sorted(item.keys):
            if key in owners:
                parents[root(index)] = root(owners[key])
            else:
                owners[key] = index
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[root(index)].append(index)

    groups: list[PaperGroup] = []
    issues: list[DedupIssue] = []
    for indices in components.values():
        reasons = _issues(indices, facts)
        if reasons:
            issues.append(DedupIssue(input_indices=indices, reasons=reasons))
            partitions = [[index] for index in indices]
        else:
            partitions = [indices]
        for members in partitions:
            counts = Counter(key for index in members for key in facts[index].keys)
            matched = sorted({key[0] for key, count in counts.items() if count > 1})
            groups.append(PaperGroup(input_indices=members, members=[records[index] for index in members], matched_by=matched))
    groups.sort(key=lambda group: group.input_indices[0])
    titles: dict[str, set[int]] = defaultdict(set)
    for group_index, group in enumerate(groups):
        for paper in group.members:
            if key := title_key(paper.title):
                titles[key].add(group_index)
    candidates = sorted({tuple(sorted(indices)) for indices in titles.values() if len(indices) > 1})
    return DedupReport(input_count=len(records), groups=groups, issues=issues, title_candidates=[list(indices) for indices in candidates])
