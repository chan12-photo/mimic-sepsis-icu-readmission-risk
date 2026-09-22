from __future__ import annotations

import argparse
import re
from pathlib import Path


BLOCKED_SUFFIXES = {
    ".zip",
    ".parquet",
    ".feather",
    ".pkl",
    ".joblib",
}

BLOCKED_PATTERNS = [
    re.compile(re.escape(str(Path.home()))),
    re.compile("starry" + "-tracker", re.IGNORECASE),
    re.compile(r"password\s*=", re.IGNORECASE),
    re.compile(r"secret\s*=", re.IGNORECASE),
    re.compile(r"token\s*=", re.IGNORECASE),
]

ALLOWED_CSV_DIRS = {
    Path("data/schema"),
    Path("reports/tables"),
}


def is_allowed_csv(path: Path) -> bool:
    return any(path.parent == allowed for allowed in ALLOWED_CSV_DIRS)


def should_scan(path: Path) -> bool:
    if ".git" in path.parts:
        return False
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
        return False
    return path.is_file()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that the public repo contains no raw data or local secrets.")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1], type=Path)
    args = parser.parse_args()
    root = args.repo_root.resolve()

    issues: list[str] = []
    for path in root.rglob("*"):
        if not should_scan(path):
            continue
        rel = path.relative_to(root)
        suffix = path.suffix.lower()
        if suffix in BLOCKED_SUFFIXES:
            issues.append(f"blocked file suffix: {rel}")
        if suffix == ".csv" and not is_allowed_csv(rel):
            issues.append(f"csv outside public aggregate/schema dirs: {rel}")

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in BLOCKED_PATTERNS:
            if pattern.search(text):
                issues.append(f"blocked text pattern `{pattern.pattern}` in {rel}")

    if issues:
        print("Repository safety check failed:")
        for issue in issues:
            print(f"- {issue}")
        raise SystemExit(1)
    print("Repository safety check passed.")


if __name__ == "__main__":
    main()
