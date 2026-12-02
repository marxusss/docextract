"""Conservative heading hierarchy and exact section-reference routing."""

from dataclasses import dataclass, asdict
import re

_IDENTIFIER = r"(?:[A-Z]?\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])"
_KIND = r"(?:section|chapter|article|appendix|part)"
_MARKDOWN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NAMED = re.compile(rf"^({_KIND})\s+({_IDENTIFIER})(?:\s*[:.\-–—]\s*|\s+)(.+)$", re.IGNORECASE)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)+)(?:\s*[:.\-–—]\s*|\s+)(.+)$")
_REFERENCE = re.compile(
    rf"(?:(?<!\w)({_KIND})\s+|(?<!§)§\s*)({_IDENTIFIER})(?![\w.])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Section:
    title: str
    reference: str | None
    level: int
    first_page: str
    last_page: str
    parents: tuple[str, ...]


def _heading(line):
    line = line.strip()
    markdown = _MARKDOWN.fullmatch(line)
    title = markdown.group(2).strip() if markdown else line
    named = _NAMED.fullmatch(title)
    numbered = _NUMBERED.fullmatch(title)
    reference = None
    if named:
        kind, number, _ = named.groups()
        reference = kind.casefold() + " " + number.casefold()
        depth = number.count(".") + 1
    elif numbered:
        number, _ = numbered.groups()
        reference = "section " + number
        depth = number.count(".") + 1
    elif not markdown:
        return None
    return title, reference, len(markdown.group(1)) if markdown else depth


class SectionIndex:
    """Index heading ranges without changing physical page text or citations.

    Duplicate identifiers are ambiguous and are not used for direct routing.
    Plain-text headings are heuristic; Markdown headings preserve parser structure.
    """

    def __init__(self, pages):
        self.pages = tuple(sorted(pages, key=int))
        headings = [
            (*heading, page)
            for page in self.pages
            for line in pages[page].splitlines()
            if (heading := _heading(line)) is not None
        ]
        stack, sections = [], []
        for i, (title, reference, level, first) in enumerate(headings):
            while stack and stack[-1][0] >= level:
                stack.pop()
            last = next((row[3] for row in headings[i + 1 :] if row[2] <= level), self.pages[-1])
            sections.append(
                Section(title, reference, level, first, last, tuple(row[1] for row in stack))
            )
            stack.append((level, title))
        self.sections = tuple(sections)
        by_reference = {}
        for section in sections:
            if section.reference:
                by_reference.setdefault(section.reference, []).append(section)
        self.references = {
            key: matches[0] for key, matches in by_reference.items() if len(matches) == 1
        }

    def resolve(self, query):
        references = dict.fromkeys(
            (kind or "section").casefold() + " " + number.casefold()
            for kind, number in _REFERENCE.findall(query)
        )
        return [self.references[key] for key in references if key in self.references]

    def route(self, query, ranking):
        sections = self.resolve(query)
        if not sections:
            return ranking, []
        hits = {hit["page"]: hit for hit in ranking}
        anchors = [section.first_page for section in sections]
        inside = {
            page
            for section in sections
            for page in self.pages
            if int(section.first_page) <= int(page) <= int(section.last_page)
        }
        order = dict.fromkeys(
            [
                *anchors,
                *(page for page in hits if page in inside),
                *(page for page in self.pages if page in inside),
                *hits,
            ]
        )
        return [hits.get(page, {"page": page, "score": None}) for page in order], [
            asdict(section) for section in sections
        ]
