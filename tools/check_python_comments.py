"""Reject real Python comment tokens on added application-source lines."""

from collections import defaultdict
import io
from pathlib import Path, PurePosixPath
import re
import sys
import tokenize

_HUNK = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def is_application_source(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if not path.endswith(".py") or not parts:
        return False
    if parts[0] in {"tests", "tools"}:
        return False
    if parts[0] in {"metric_toolkit"}:
        return not parts[-1].startswith("test_") and not parts[-1].endswith("_test.py")
    return len(parts) == 1 and not parts[0].startswith("test_")


def added_application_lines(diff: str) -> dict[str, set[int]]:
    added = defaultdict(set)
    path = None
    new_line = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            path = None
            new_line = None
        elif line.startswith("+++ ") and new_line is None:
            header_path = line[4:]
            if header_path == "/dev/null":
                path = None
            else:
                path = header_path[2:] if header_path.startswith("b/") else header_path
                if not is_application_source(path):
                    path = None
        elif line.startswith("@@ "):
            match = _HUNK.match(line)
            if match is None:
                raise ValueError(f"invalid unified diff hunk: {line}")
            new_line = int(match.group(1))
        elif line.startswith("+"):
            if path is not None and new_line is not None:
                added[path].add(new_line)
            if new_line is not None:
                new_line += 1
        elif line.startswith("-"):
            continue
        elif line.startswith(" ") and new_line is not None:
            new_line += 1
    return dict(added)


def comments_on_lines(source: str, line_numbers: set[int]) -> list[tuple[int, str]]:
    return [
        (token.start[0], token.string)
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and token.start[0] in line_numbers
    ]


def check_diff(diff: str, root: Path) -> list[tuple[str, int, str]]:
    findings = []
    root = root.resolve()
    for relative, line_numbers in sorted(added_application_lines(diff).items()):
        source_path = (root / relative).resolve()
        if root not in source_path.parents:
            raise ValueError(f"diff path escapes repository: {relative}")
        source = source_path.read_text(encoding="utf-8")
        findings.extend(
            (relative, line, token) for line, token in comments_on_lines(source, line_numbers)
        )
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        findings = check_diff(sys.stdin.read(), root)
    except (OSError, UnicodeError, ValueError, tokenize.TokenError, IndentationError) as exc:
        print(f"Python comment check could not inspect changed source: {exc}", file=sys.stderr)
        return 2
    if findings:
        for path, line, token in findings:
            print(f"{path}:{line}: comment token is not allowed: {token}", file=sys.stderr)
        return 1
    print("No Python comment tokens on added application-source lines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
