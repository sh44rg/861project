#!/usr/bin/env python3
"""Compare simulated token IDs against integer-reference output."""

from __future__ import annotations

import argparse
from pathlib import Path


def read_tokens(path: Path) -> list[int]:
    tokens = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        value = line.split("#", 1)[0].strip()
        if not value:
            continue
        try:
            tokens.append(int(value.split()[0], 0))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid token line") from exc
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    args = parser.parse_args()
    golden = read_tokens(args.golden)
    actual = read_tokens(args.actual)
    if golden != actual:
        limit = max(len(golden), len(actual))
        for index in range(limit):
            expected = golden[index] if index < len(golden) else "<missing>"
            observed = actual[index] if index < len(actual) else "<missing>"
            if expected != observed:
                raise SystemExit(
                    f"FAIL token {index}: expected {expected}, observed {observed}"
                )
        raise SystemExit("FAIL token streams differ")
    print(f"PASS: {len(golden)} token IDs match bit-exactly")


if __name__ == "__main__":
    main()

