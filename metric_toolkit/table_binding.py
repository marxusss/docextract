"""Explicit deterministic binding to an unambiguous Markdown table cell."""

import re


def _cells(line):
    if not line.strip().startswith("|") or "\\|" in line:
        return None
    return [part.strip() for part in line.strip().removeprefix("|").removesuffix("|").split("|")]


def _label(text):
    return " ".join(text.split()).casefold()


def matching_cells(text, row_label, column_label):
    lines = text.splitlines()
    result = []
    for index in range(len(lines) - 1):
        header, divider = _cells(lines[index]), _cells(lines[index + 1])
        if not header or not divider or len(header) != len(divider):
            continue
        if not all(re.fullmatch(r":?-{3,}:?", part) for part in divider):
            continue
        columns = [i for i, name in enumerate(header) if _label(name) == _label(column_label)]
        if len(columns) != 1 or columns[0] == 0:
            continue
        for line in lines[index + 2 :]:
            cells = _cells(line)
            if not cells or len(cells) != len(header):
                break
            if _label(cells[0]) == _label(row_label):
                result.append((cells[columns[0]], line))
    return result
