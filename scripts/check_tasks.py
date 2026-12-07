"""Validate the public exercise collection without imports from the exercises."""

from pathlib import Path
import re
import sys


def main() -> int:
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    numbers = []
    errors = []

    for path in sorted(tasks.glob("*.md")):
        name = re.fullmatch(r"([0-9]{2})_[a-z0-9_]+\.md", path.name)
        if path.is_symlink() or not name:
            errors.append(f"{path.name}: expected a regular, numbered Markdown file")
            continue
        number = int(name.group(1))
        numbers.append(number)
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith(f"# Task {number:02}: "):
            errors.append(f"{path.name}: heading must match the exercise number")
        if "Requirements:" not in lines or not any(line.startswith("- ") for line in lines):
            errors.append(f"{path.name}: missing requirements")

    if numbers != list(range(1, 13)):
        errors.append("expected exactly one numbered exercise for each index 01–12")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"OK: {len(numbers)} Ascend migration exercise specifications")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
