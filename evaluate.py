"""Offline evaluation of a Liberty index.

    python evaluate.py --index v2_baseline
    python evaluate.py --index v3_structured --llm 3
    python evaluate.py --compare reports/eval_v2_baseline.json \
                                 reports/eval_v3_structured.json

Metrics (no network unless --llm is given):
  retrieval   Hit@1/3/5 and MRR on tests/eval_queries.json
  chunks      count and token statistics
  syntax      Syntax/Example blocks that sit whole inside a chunk
  artifacts   lone type-token lines left in syntax blocks
  citations   anchor/page/name checked against libref.html
  context     syntax present in the LLM context, fixed vs adaptive
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import config
import structure

BASE = Path(__file__).resolve().parent
QUERIES = BASE / "tests" / "eval_queries.json"
REPORTS = BASE / "reports"

_TYPE_LINE = re.compile(
    r"^(" + "|".join(sorted(structure.TYPE_TOKENS)) + r")$",
    re.MULTILINE,
)


def load_jsonl(path):

    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(x) for x in file if x.strip()]


def body_of(chunk_text):
    """Chunk text after the metadata header."""

    head, sep, body = chunk_text.partition("\n\n")

    return body if sep else chunk_text


# ------------------------------------------------------------------

def chunk_stats(chunks):

    tokens = sorted(c["metadata"]["token_count"] for c in chunks)

    per_entry = {}

    for c in chunks:
        per_entry[c["metadata"]["entry_id"]] = (
            per_entry.get(c["metadata"]["entry_id"], 0) + 1
        )

    return {
        "chunks": len(chunks),
        "entries": len(per_entry),
        "tokens_mean": round(statistics.mean(tokens), 1),
        "tokens_median": statistics.median(tokens),
        "tokens_p95": tokens[int(len(tokens) * 0.95)],
        "tokens_max": tokens[-1],
        "entries_multi_chunk": sum(
            v > 1 for v in per_entry.values()
        ),
    }


def code_completeness(entries, chunks):
    """Share of Syntax/Example blocks whole inside one chunk."""

    by_entry = {}

    for c in chunks:
        by_entry.setdefault(
            c["metadata"]["entry_id"], []
        ).append(structure.canonical(body_of(c["text"])))

    totals = {"syntax": [0, 0], "example": [0, 0]}
    first_syntax = [0, 0]

    for entry in entries:

        bodies = by_entry.get(entry["entry_id"], [])

        seen_first = False

        for block in structure.segment(entry["text"]):

            kind = block["kind"]

            if kind not in totals:
                continue

            code = structure.canonical(
                "\n".join(block["lines"][1:])
            )

            if not code:
                continue

            whole = any(code in body for body in bodies)

            totals[kind][0] += whole
            totals[kind][1] += 1

            if kind == "syntax" and not seen_first:
                seen_first = True
                first_syntax[0] += whole
                first_syntax[1] += 1

    def pct(pair):
        return round(100 * pair[0] / pair[1], 1) if pair[1] else None

    return {
        "syntax_blocks": totals["syntax"][1],
        "syntax_whole_pct": pct(totals["syntax"]),
        "example_blocks": totals["example"][1],
        "example_whole_pct": pct(totals["example"]),
        "first_syntax_whole_pct": pct(first_syntax),
    }


def syntax_region_type_lines(body):
    """Type-token lines that are split declaration fragments.

    Counts a lone type token only inside a Syntax region and only
    when the next line is not a description (a type word followed
    by prose is a definition term, which is legitimate).
    """

    lines = body.split("\n")
    in_syntax = False
    count = 0

    for i, line in enumerate(lines):

        s = line.strip()

        if s == "Syntax" or s.startswith("[Syntax, continued]"):
            in_syntax = True
        elif s in structure.EXAMPLE_HEADERS or structure.is_prose(s):
            in_syntax = False

        if in_syntax and s in structure.TYPE_TOKENS:

            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""

            if nxt and not structure.is_prose(nxt):
                count += 1

    return count


def artifact_stats(entries, chunks):

    return {
        "entry_syntax_artifact_lines": sum(
            structure.count_type_artifacts(e["text"])
            for e in entries
        ),
        "chunk_syntax_artifact_lines": sum(
            syntax_region_type_lines(body_of(c["text"]))
            for c in chunks
        ),
    }


# ------------------------------------------------------------------

_HEADING = re.compile(
    r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+"
    r"(Simple Attribute|Complex Attribute|Group Statement|Group)",
    re.IGNORECASE,
)


def html_anchor_text():

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(
        config.MANUAL_PATH.read_text(encoding="utf-8"), "lxml"
    )

    return {
        el.get("id"): re.sub(r"\s+", " ", el.get_text()).strip()
        for el in soup.select("div.t[id]")
        if re.fullmatch(r"\d+\.\d+", el.get("id", ""))
    }


def citation_stats(entries, chunks, anchors):

    ok = {"anchor_exists": 0, "heading_matches_name": 0,
          "page_matches_anchor": 0, "range_valid": 0,
          "chunk_meta_matches": 0}

    entry_map = {e["entry_id"]: e for e in entries}

    for e in entries:

        text = anchors.get(e["anchor"], "")

        ok["anchor_exists"] += bool(text)

        m = _HEADING.match(text)
        ok["heading_matches_name"] += bool(
            m and m.group("name") == e["name"]
        )

        ok["page_matches_anchor"] += (
            int(e["anchor"].split(".")[0]) == e["page"]
        )

        ok["range_valid"] += e["end_page"] >= e["page"]

    for c in chunks:

        md, e = c["metadata"], entry_map.get(
            c["metadata"]["entry_id"]
        )

        ok["chunk_meta_matches"] += bool(
            e and md["anchor"] == e["anchor"]
            and md["page"] == e["page"]
            and md["name"] == e["name"]
        )

    n, k = len(entries), len(chunks)

    return {
        "entries": n,
        **{key: round(100 * v / (k if key == "chunk_meta_matches"
                                 else n), 1)
           for key, v in ok.items()},
    }


# ------------------------------------------------------------------

def legacy_context(entries, max_tokens=6000):
    """The pre-change context builder: fixed budget, head cut."""

    budget = max_tokens * 4
    used, blocks, sources = 0, [], []

    for number, entry in enumerate(entries, 1):

        header = f"[S{number}] {entry['name']}\n"

        text = entry["text"]
        remaining = budget - used - len(header)

        if remaining < 500 and blocks:
            break

        if len(text) > remaining:
            text = text[:max(remaining, 500)]

        block = header + text
        blocks.append(block)
        used += len(block)
        sources.append(entry)

    return "\n\n".join(blocks), sources


def retrieval_and_context(index):

    import rag

    retriever = rag.LibertyRetriever(index)

    queries = json.loads(QUERIES.read_text(encoding="utf-8"))

    ranks, rows = [], []

    ctx = {"legacy": [], "adaptive": []}
    tok = {"legacy": [], "adaptive": []}

    for item in queries:

        expected = set(item["expect_anchors"])

        results = retriever.retrieve(item["q"], top_k=5)

        anchors = [e["anchor"] for e in results]

        rank = next(
            (i for i, a in enumerate(anchors, 1) if a in expected),
            None
        )

        ranks.append(rank)

        names, ids = rag.detect_named_constructs(
            retriever, item["q"]
        )
        plan = rag.plan_budget(item["q"], len(names), len(ids))

        planned = retriever.retrieve(item["q"], top_k=plan.top_k)

        planned_rank = next(
            (i for i, e in enumerate(planned, 1)
             if e["anchor"] in expected), None
        )

        # Is the gold entry's first syntax block fully in the
        # context sent to the LLM?
        gold = next(
            (e for e in planned if e["anchor"] in expected), None
        )

        syntax_in = {"legacy": None, "adaptive": None}

        if gold:

            blocks = [
                b for b in structure.segment(gold["text"])
                if b["kind"] == "syntax"
            ]

            code = (
                structure.canonical("\n".join(blocks[0]["lines"][1:]))
                if blocks else ""
            )

            if code:

                text_l, srcs_l = legacy_context(planned, 6000)
                text_a, srcs_a = rag.build_context(
                    planned, plan.tokens
                )

                for key, text in (("legacy", text_l),
                                  ("adaptive", text_a)):
                    syntax_in[key] = code in structure.canonical(text)
                    ctx[key].append(syntax_in[key])
                    tok[key].append(len(text) // 4)

        rows.append({
            "q": item["q"],
            "rank": rank,
            "planned_rank": planned_rank,
            "plan_tokens": plan.tokens,
            "plan_top_k": plan.top_k,
            "top": anchors[:3],
            "syntax_in_context": syntax_in,
        })

    def hit(k, values):
        return round(
            100 * sum(1 for r in values if r and r <= k)
            / len(values), 1
        )

    mrr = round(
        sum(1 / r for r in ranks if r) / len(ranks), 3
    )

    def pct(values):
        return round(
            100 * sum(values) / len(values), 1
        ) if values else None

    planned_ranks = [r["planned_rank"] for r in rows]

    return {
        "queries": len(rows),
        "hit@1": hit(1, ranks),
        "hit@3": hit(3, ranks),
        "hit@5": hit(5, ranks),
        "mrr": mrr,
        "hit@planned_top_k": hit(10, planned_ranks),
        "syntax_in_context_fixed6000_pct": pct(ctx["legacy"]),
        "syntax_in_context_adaptive_pct": pct(ctx["adaptive"]),
        "avg_context_tokens_fixed6000": round(
            statistics.mean(tok["legacy"])) if tok["legacy"] else None,
        "avg_context_tokens_adaptive": round(
            statistics.mean(tok["adaptive"])) if tok["adaptive"] else None,
        "max_context_tokens_fixed6000": max(tok["legacy"], default=None),
        "max_context_tokens_adaptive": max(tok["adaptive"], default=None),
        "misses": [r["q"] for r in rows if not r["rank"]],
        "rows": rows,
    }


# ------------------------------------------------------------------

def llm_citation_check(index, count):
    """Optional: do generated answers cite only real sources?"""

    import time
    import rag
    from llm_errors import LLMServiceError

    system = rag.LibertyRAG(index)

    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    queries = [q for q in queries][:count]

    results = []

    for item in queries:

        try:
            answer, sources = system.ask(item["q"])
        except LLMServiceError as error:
            results.append({"q": item["q"], "error": error.kind})
            continue

        tags = set(re.findall(r"[\[\u3010]S(\d+)[\]\u3011]", answer))
        valid_tags = {s["id"][1:] for s in sources}

        anchors = set(re.findall(
            r"anchor[:\s`*]*([0-9]+\.[0-9]+)", answer,
            re.IGNORECASE
        ))
        valid_anchors = {s["anchor"] for s in sources}

        # Anchors that appear in the context only inside a
        # "listed as a member in" line are grounded, but are not
        # numbered sources.
        listed = set(re.findall(
            r"anchor ([0-9]+\.[0-9]+)",
            " ".join(s["member_of"] for s in sources)
        ))

        results.append({
            "q": item["q"],
            "has_tags": bool(tags),
            "bad_tags": sorted(tags - valid_tags),
            "bad_anchors": sorted(anchors - valid_anchors - listed),
            "non_source_grounded_anchors": sorted(
                (anchors - valid_anchors) & listed
            ),
            "gold_cited": any(
                s["anchor"] in item["expect_anchors"]
                and s["id"][1:] in tags
                for s in sources
            ),
        })

        time.sleep(15)

    done = [r for r in results if "error" not in r]

    return {
        "asked": len(results),
        "answered": len(done),
        "answers_with_tags": sum(r["has_tags"] for r in done),
        "answers_with_invalid_tags": sum(bool(r["bad_tags"]) for r in done),
        "answers_with_invalid_anchors": sum(bool(r["bad_anchors"]) for r in done),
        "answers_citing_listed_group_anchor": sum(
            bool(r["non_source_grounded_anchors"]) for r in done),
        "gold_entry_cited": sum(r["gold_cited"] for r in done),
        "details": results,
    }


# ------------------------------------------------------------------

def evaluate(index, llm=0):

    paths = config.index_paths(index)

    entries = load_jsonl(paths.entries)
    chunks = load_jsonl(paths.chunks)

    print(f"Evaluating index '{paths.name}' "
          f"({len(entries)} entries, {len(chunks)} chunks)")

    report = {
        "index": paths.name,
        "chunks": chunk_stats(chunks),
        "code_completeness": code_completeness(entries, chunks),
        "artifacts": artifact_stats(entries, chunks),
        "citations_static": citation_stats(
            entries, chunks, html_anchor_text()
        ),
        "retrieval": retrieval_and_context(index),
    }

    if llm:
        report["llm_citations"] = llm_citation_check(index, llm)

    REPORTS.mkdir(exist_ok=True)

    out = REPORTS / f"eval_{paths.name}.json"
    out.write_text(
        json.dumps(report, indent=1, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Saved {out}")

    return report


SUMMARY = [
    ("chunks", "chunks", "chunks"),
    ("chunks", "tokens_mean", "mean chunk tokens"),
    ("chunks", "tokens_max", "max chunk tokens"),
    ("chunks", "entries_multi_chunk", "entries split in >1 chunk"),
    ("code_completeness", "syntax_whole_pct", "Syntax blocks whole in a chunk %"),
    ("code_completeness", "first_syntax_whole_pct", "primary Syntax whole %"),
    ("code_completeness", "example_whole_pct", "Example blocks whole in a chunk %"),
    ("artifacts", "entry_syntax_artifact_lines", "split-type lines in entries"),
    ("artifacts", "chunk_syntax_artifact_lines", "split-type lines in chunks"),
    ("retrieval", "hit@1", "Hit@1 %"),
    ("retrieval", "hit@3", "Hit@3 %"),
    ("retrieval", "hit@5", "Hit@5 %"),
    ("retrieval", "mrr", "MRR"),
    ("retrieval", "hit@planned_top_k", "Hit @ planned top-k %"),
    ("retrieval", "syntax_in_context_fixed6000_pct", "syntax in LLM context, fixed 6000 %"),
    ("retrieval", "syntax_in_context_adaptive_pct", "syntax in LLM context, adaptive %"),
    ("retrieval", "avg_context_tokens_fixed6000", "avg context tokens, fixed"),
    ("retrieval", "avg_context_tokens_adaptive", "avg context tokens, adaptive"),
    ("retrieval", "max_context_tokens_fixed6000", "max context tokens, fixed"),
    ("retrieval", "max_context_tokens_adaptive", "max context tokens, adaptive"),
    ("citations_static", "anchor_exists", "citation anchor exists in HTML %"),
    ("citations_static", "heading_matches_name", "anchor heading == entry name %"),
    ("citations_static", "page_matches_anchor", "page == anchor page %"),
    ("citations_static", "chunk_meta_matches", "chunk metadata == entry %"),
]


def compare(paths):

    reports = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in paths
    ]

    width = max(len(label) for _, _, label in SUMMARY) + 2

    print("\n" + " " * width + "".join(
        f"{r['index']:>22}" for r in reports
    ))

    for section, key, label in SUMMARY:
        print(label.ljust(width) + "".join(
            f"{str(r.get(section, {}).get(key)):>22}" for r in reports
        ))

    for r in reports:
        if "llm_citations" in r:
            c = r["llm_citations"]
            print(f"\nLLM citations [{r['index']}]: "
                  f"answered {c['answered']}/{c['asked']}, "
                  f"with tags {c['answers_with_tags']}, "
                  f"invalid tags {c['answers_with_invalid_tags']}, "
                  f"invalid anchors {c['answers_with_invalid_anchors']}, "
                  f"gold cited {c['gold_entry_cited']}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--index")
    parser.add_argument("--llm", type=int, default=0,
                        help="also check N generated answers")
    parser.add_argument("--compare", nargs="+", metavar="REPORT")

    args = parser.parse_args()

    if args.compare:
        compare(args.compare)

    elif args.index:
        report = evaluate(args.index, args.llm)
        compare([REPORTS / f"eval_{report['index']}.json"])

    else:
        parser.error("give --index or --compare")


if __name__ == "__main__":
    sys.exit(main())
