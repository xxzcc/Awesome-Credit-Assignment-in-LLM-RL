#!/usr/bin/env python3
"""Validate the paper catalog and export its CSV representation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
JSON_PATH = ROOT / "data" / "papers.json"
CSV_PATH = ROOT / "data" / "papers.csv"

CSV_FIELDS = [
    "id",
    "title",
    "year",
    "collection",
    "update_batch",
    "scope",
    "setting",
    "category",
    "granularity",
    "methodology",
    "paper_url",
    "source",
    "code_url",
    "code_status",
    "venue",
    "publication_status",
    "description",
]

REQUIRED_TEXT_FIELDS = {
    "id",
    "title",
    "collection",
    "update_batch",
    "scope",
    "setting",
    "category",
    "granularity",
    "methodology",
    "paper_url",
    "source",
    "code_status",
    "publication_status",
    "description",
}

README_PAPER_LINK_PATTERN = re.compile(
    r"\[\[(?:Paper|OpenReview)\]\]\((?P<url>https://[^)]+)\)"
)
ALLOWED_PAPER_HOSTS = {
    "aclanthology.org",
    "arxiv.org",
    "openreview.net",
    "proceedings.mlr.press",
    "proceedings.neurips.cc",
}


def load_catalog() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    document = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    papers = document.get("papers")
    if not isinstance(papers, list):
        raise ValueError("data/papers.json must contain a papers array")
    return document, papers


def check_readme(papers, errors):
    readme = README_PATH.read_text(encoding="utf-8")
    recent = readme[
        readme.index("## Recent Additions") : readme.index("## Foundational & Background")
    ]
    methods = readme[
        readme.index("## Credit Assignment in Reasoning RL") : readme.index(
            "## Benchmarks"
        )
    ]
    if f"**{len(papers)} catalog entries**" not in readme:
        errors.append("README catalog total is stale")
    guide = (ROOT / "data/README.md").read_text(encoding="utf-8")
    if f"{len(papers)} entries" not in guide:
        errors.append("data/README.md catalog total is stale")
    by_url = {p["paper_url"]: p for p in papers}
    seen = Counter()
    section = heading = ""
    for line in (recent + methods).splitlines():
        if line.startswith(("## ", "### ", "#### ")):
            section = line.split(" ", 1)[1]
        if re.match(r"^\d+\. \*\*", line):
            heading = line.replace(r"\*", "*")
        for url in README_PAPER_LINK_PATTERN.findall(line):
            seen[url] += 1
            paper = by_url.get(url)
            if not paper:
                continue
            label = paper["id"]
            code = re.search(r"\[\[Code\]\]\(([^)]+)\)", line)
            if code and code[1] != paper.get("code_url"):
                errors.append(f"{label}: README code URL differs")
            if line.startswith("|"):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                expected = [str(paper[k]) for k in ("year", "scope", "granularity")]
                if cells[1:4] != expected:
                    errors.append(f"{label}: README year, scope or granularity differs")
                if section != paper["category"]:
                    errors.append(f"{label}: README category differs from {section}")
            elif paper["collection"] == "survey_snapshot":
                if section != paper["category"] or f"`{paper['granularity']}`" not in heading:
                    errors.append(f"{label}: README category or granularity differs")
                if str(paper["year"]) not in heading:
                    errors.append(f"{label}: README year differs")
            source = heading if paper["collection"] == "survey_snapshot" else line
            # Display titles can append a parenthesized method alias.
            title = re.escape(paper["title"])
            if not re.search(r"\*\*" + title + r"(?: \([^()]+\))?\*\*", source):
                errors.append(f"{label}: README title differs")
    errors.extend(f"Repeated README URL: {u}" for u, n in seen.items() if n > 1)
    return set(seen)


def check_inventory(ids, errors):
    with (ROOT / "data/survey-v3.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {r["id"] for r in rows}
    if len(keys) != 69 or not keys.issubset(ids):
        errors.append("v3 must join to 69 distinct living catalog IDs")
    if [r["row"] for r in rows] != list(map(str, range(1, 70))):
        errors.append("v3 row order must be 1 through 69")
    if Counter(r["type"] for r in rows) != {"C": 56, "E": 13}:
        errors.append("v3 requires 56 core and 13 boundary entries")
    subset = [i for i, r in enumerate(rows, 1) if i <= 50 and r["type"] == "C"]
    declared = [i for i, r in enumerate(rows, 1) if r["full_text_subset"] == "yes"]
    if declared != subset or len(subset) != 42:
        errors.append("v3 full-text subset differs from the published 42 rows")


def valid_paper_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in ALLOWED_PAPER_HOSTS


def validate_catalog(document: dict[str, Any], papers: list[dict[str, Any]]) -> None:
    errors: list[str] = []
    ids: list[str] = []
    urls: list[str] = []

    if document.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if document.get("entry_count") != len(papers):
        errors.append(
            f"entry_count is {document.get('entry_count')}, but papers has {len(papers)} entries"
        )

    for index, paper in enumerate(papers, start=1):
        label = paper.get("id", f"row-{index}")
        missing = sorted(
            field for field in REQUIRED_TEXT_FIELDS if not isinstance(paper.get(field), str) or not paper[field].strip()
        )
        if missing:
            errors.append(f"{label}: missing required fields: {', '.join(missing)}")

        if paper.get("collection") not in {"survey_snapshot", "recent_addition"}:
            errors.append(f"{label}: unsupported collection")
        if type(paper.get("year")) is not int:
            errors.append(f"{label}: year must be an integer")

        paper_url = str(paper.get("paper_url", ""))
        if not valid_paper_url(paper_url):
            errors.append(f"{label}: unsupported paper_url: {paper_url}")

        if paper.get("code_status") not in {"official", "not_checked", "none_announced"}:
            errors.append(f"{label}: unsupported code_status")
        code = paper.get("code_url", "")
        if (paper.get("code_status") == "official") != bool(code):
            errors.append(f"{label}: code_status disagrees with code_url")
        if code and (not isinstance(code, str) or not code.startswith("https://")):
            errors.append(f"{label}: invalid code_url")
        if urlparse(paper_url).hostname == "arxiv.org":
            match = re.fullmatch(r"/abs/(\d{4}\.\d{4,5})(?:v\d+)?", urlparse(paper_url).path)
            if not match or match[1] != label:
                errors.append(f"{label}: ID and arXiv URL differ")

        ids.append(str(paper.get("id", "")))
        urls.append(paper_url)

    duplicate_ids = sorted({value for value in ids if ids.count(value) > 1})
    duplicate_urls = sorted({value for value in urls if urls.count(value) > 1})
    if duplicate_ids:
        errors.append(f"duplicate IDs: {', '.join(duplicate_ids)}")
    if duplicate_urls:
        errors.append(f"duplicate paper URLs: {', '.join(duplicate_urls)}")

    catalog_urls = set(urls)
    if errors:
        raise ValueError("\n".join(errors))
    check_inventory(set(ids), errors)
    readme_urls = check_readme(papers, errors)
    missing_from_readme = sorted(catalog_urls - readme_urls)
    missing_from_catalog = sorted(readme_urls - catalog_urls)
    if missing_from_readme:
        errors.append("catalog URLs missing from README: " + ", ".join(missing_from_readme))
    if missing_from_catalog:
        errors.append("README URLs missing from catalog: " + ", ".join(missing_from_catalog))

    if errors:
        raise ValueError("Catalog validation failed:\n- " + "\n- ".join(errors))


def render_csv(papers: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=CSV_FIELDS,
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(papers)
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the catalog and verify that data/papers.csv is current.",
    )
    args = parser.parse_args()

    try:
        document, papers = load_catalog()
        validate_catalog(document, papers)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    csv_output = render_csv(papers)
    if args.check:
        if not CSV_PATH.exists() or CSV_PATH.read_text(encoding="utf-8") != csv_output:
            print("data/papers.csv is stale; run python3 scripts/build_catalog.py", file=sys.stderr)
            return 1
        print(f"Catalog is valid and current: {len(papers)} entries")
        return 0

    CSV_PATH.write_text(csv_output, encoding="utf-8")
    print(f"Validated {len(papers)} entries and wrote data/papers.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
