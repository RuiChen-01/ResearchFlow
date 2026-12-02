"""Conservative comparison keys; never rewrite supplied metadata or resolve URLs."""

import re
import string
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

MAX_IDENTIFIER_LENGTH = 2048
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_DOI = re.compile(r"10\.[0-9]{4,}/[^\s]+")
_MODERN = re.compile(r"(?P<date>[0-9]{4})\.(?P<number>[0-9]{4,5})(?:v(?P<version>[1-9][0-9]*))?")
_LEGACY = re.compile(r"(?P<archive>[A-Za-z][A-Za-z-]*)(?:\.(?P<class>[A-Za-z]{2}))?/(?P<date>[0-9]{4})(?P<number>[0-9]{3})(?:v(?P<version>[1-9][0-9]*))?")


def _resolver_path(value: str, hosts: set[str]) -> str | None:
    """Decode an allowlisted HTTP(S) path once; reject ambiguous URL components."""
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or parts.hostname not in hosts or parts.username is not None or parts.password is not None or "?" in value or "#" in value:
            return None
        if parts.port not in {None, 443 if parts.scheme == "https" else 80}:
            return None
        if re.search(r"%(?![0-9a-fA-F]{2})", parts.path):
            return None
        return unquote(parts.path, encoding="utf-8", errors="strict")
    except (ValueError, UnicodeError):
        return None


def normalize_doi(value: str | None) -> str | None:
    """Recognize common DOI forms and fold ASCII letters only, not Unicode."""
    if value is None or len(value) > MAX_IDENTIFIER_LENGTH:
        return None
    value = value.strip()
    if value[:4].lower() == "doi:":
        value = value[4:].strip()
    if "://" in value:
        path = _resolver_path(value, {"doi.org", "dx.doi.org"})
        if path is None:
            return None
        value = path.removeprefix("/")
    if _DOI.fullmatch(value) is None or any(not character.isprintable() or character.isspace() for character in value):
        return None
    # DOI equivalence does not apply Unicode normalization/casefolding.
    return value.translate(_ASCII_FOLD)


@dataclass(frozen=True)
class ArxivIdentity:
    work_id: str
    version: int | None


def normalize_arxiv_id(value: str | None) -> ArxivIdentity | None:
    """Recognize bare/prefixed/abs/PDF IDs, preserving an explicit version."""
    if value is None or len(value) > MAX_IDENTIFIER_LENGTH:
        return None
    value = value.strip()
    if value[:6].lower() == "arxiv:":
        value = value[6:].strip()
    if "://" in value:
        path = _resolver_path(value, {"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
        if path is None:
            return None
        if path.startswith("/abs/"):
            value = path.removeprefix("/abs/")
        elif path.startswith("/pdf/"):
            value = path.removeprefix("/pdf/").removesuffix(".pdf")
        else:
            return None
    match = _MODERN.fullmatch(value)
    if match is not None:
        date, number = match["date"], match["number"]
        year, month = int(date[:2]), int(date[2:])
        year += 2000 if year >= 7 else 2100
        if not 1 <= month <= 12 or (year, month) < (2007, 4) or len(number) != (4 if year < 2015 else 5) or int(number) == 0:
            return None
        work = f"{date}.{number}"
    else:
        match = _LEGACY.fullmatch(value)
        if match is None:
            return None
        date = match["date"]
        year, month = int(date[:2]), int(date[2:])
        year += 1900 if year >= 91 else 2000
        if not 1 <= month <= 12 or not (1991, 7) <= (year, month) <= (2007, 3) or int(match["number"]) == 0:
            return None
        archive = match["archive"].lower()
        if match["class"] is not None:
            archive += "." + match["class"].upper()
        work = f"{archive}/{date}{match['number']}"
    return ArxivIdentity(work_id=work, version=int(match["version"]) if match["version"] else None)


def title_key(title: str) -> str:
    """Normalize titles for candidate hints only; never establish identity."""
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())
