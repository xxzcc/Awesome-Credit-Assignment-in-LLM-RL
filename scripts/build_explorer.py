#!/usr/bin/env python3
"""Refresh the JSON data block in the standalone, offline library."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/index.html"


def csv_rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def catalog():
    inventory = {r["id"]: r for r in csv_rows("data/survey-v3.csv")}
    records = []
    for p in json.loads((ROOT / "data/papers.json").read_text(encoding="utf-8"))["papers"]:
        row = inventory.get(p["id"])
        snapshot = "Living catalog only"
        groups = [snapshot]
        tags = [p["setting"], p["granularity"], p["scope"]]
        if row:
            snapshot = "v3 core" if row["type"] == "C" else "v3 boundary"
            groups = ["Survey v3", snapshot]
            if row["full_text_subset"] == "yes":
                groups.append("Full-text subset")
                tags.append("Full-text subset")
        tags.append(snapshot)
        data = dict(p, **{"v3_" + k: v for k, v in (row or {}).items()})
        filters = dict(setting=[p["setting"]], unit=p["granularity"].split("/"),
                       scope=[p["scope"]], corpus=groups, code=[p["code_status"]],
                       year=[str(p["year"])])
        records.append(dict(source="CA", data=data, summary=p["description"], url=p["paper_url"],
                            code=p["code_url"], snapshot=snapshot, tags=tags, filters=filters))
    return dict(title="Credit assignment in LLM RL", records=records,
                intro="Find a method by setting, credit unit or survey membership.",
                note="The 42 audited papers are a subset of the 69 in survey v3. Editorial scope may differ from the published classification. Unchecked code status does not imply missing code.",
                facets=dict(setting="Setting", unit="Credit unit", scope="Editorial scope",
                            corpus="Corpus", code="Code status", year="Year"))



def render():
    data = catalog()
    data["records"].sort(key=lambda r: (-int(r["data"]["year"]), r["data"]["title"].lower()))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    start = '<script id="catalog" type="application/json">'
    before, rest = PAGE.read_text(encoding="utf-8").split(start)
    _, after = rest.split("</script>", 1)
    return before + start + payload + "</script>" + after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = render()
    if args.check:
        if PAGE.read_text(encoding="utf-8") != output:
            parser.error("Stale explorer. Run python scripts/build_explorer.py")
    else:
        PAGE.write_text(output, encoding="utf-8")
