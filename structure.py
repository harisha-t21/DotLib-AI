"""Structure-aware handling of Liberty manual entry text.

Pure Python (no ML dependencies) so it can be shared by the
ingestion pipeline, the retriever and the unit tests.

An entry's text is a flat list of lines extracted from HTML.
This module recovers its structure:

    prose    - explanatory text
    syntax   - a 'Syntax' declaration block
    example  - an 'Example' / 'Examples' code block

and provides:
    * normalize_syntax_lines : repair declarations that the
      HTML extraction split across lines (type annotations and
      closing punctuation on separate lines)
    * split_code_lines       : split an oversized code block only
      at balanced statement boundaries
    * pack_blocks            : chunk blocks without cutting code
    * trim_blocks            : shrink an entry to a budget while
      keeping complete blocks (used for adaptive context)
"""

import re


# ==========================================
# CLASSIFICATION
# ==========================================

# Lone-line tokens that the manual typesets under a parameter
# name to show its data type, e.g.  area : value / float / ;
TYPE_TOKENS = {
    "string", "float", "int", "integer", "enum",
    "Boolean", "boolean", "id", "double",
}

SYNTAX_HEADERS = {"Syntax"}
EXAMPLE_HEADERS = {"Example", "Examples"}

_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*\s*:\s")
_TERM = re.compile(r"^[A-Za-z_][\w\-]*$")
_CLOSERS = re.compile(r"^(\)\s*\{?|\)\s*;|;|\{)$")


def is_prose(line):
    """True when a line reads as an explanatory sentence."""

    s = line.strip()

    if not s:
        return False

    if (
        re.search(r"[;{}|]", s)
        or s.startswith(("/*", "...", "//"))
        or _ASSIGNMENT.match(s)
    ):
        return False

    words = s.split()

    if len(words) >= 4 and s.endswith((".", ",", ":")):
        return True

    return len(words) >= 8


def _is_term(line):

    return bool(_TERM.match(line.strip()))


# ==========================================
# SEGMENTATION
# ==========================================

def segment(text):
    """Split entry text into ordered blocks.

    Returns a list of {"kind": prose|syntax|example,
    "lines": [...]}. Joining all block lines with newlines
    reproduces the input text.
    """

    blocks = []
    cur = None

    def close():
        nonlocal cur
        if cur and cur["lines"]:
            blocks.append(cur)
        cur = None

    for line in text.split("\n"):

        s = line.strip()

        if s in SYNTAX_HEADERS:
            close()
            cur = {"kind": "syntax", "lines": [line]}
            continue

        if s in EXAMPLE_HEADERS:
            close()
            cur = {"kind": "example", "lines": [line]}
            continue

        if cur is None:
            cur = {"kind": "prose", "lines": [line]}
            continue

        if cur["kind"] in ("syntax", "example") and is_prose(s):

            # A definition term (lone identifier) directly above
            # a prose line belongs with that prose, not the code.
            moved = []

            if len(cur["lines"]) > 1 and _is_term(cur["lines"][-1]):
                moved.append(cur["lines"].pop())

            close()
            cur = {"kind": "prose", "lines": moved + [line]}
            continue

        cur["lines"].append(line)

    close()

    return blocks


def join_blocks(blocks):

    return "\n".join(
        line for block in blocks for line in block["lines"]
    )


# ==========================================
# SYNTAX NORMALIZATION
# ==========================================

def _unbalanced(line):

    return line.count("(") > line.count(")")


def _open_declaration(line):
    """Previous line looks like an unfinished declaration."""

    s = line.strip()

    if not s or s.endswith((";", "{", "}", ",")):
        return False

    return ("(" in s or ":" in s) and not s.startswith(
        ("/*", "...")
    )


def normalize_syntax_lines(lines):
    """Repair a syntax block split across lines.

    Before:   area : value        pin (name
              float                string
              ;                    ) {
    After:    area : value /* float */ ;
              pin (name /* string */) {

    The type token is preserved as a comment; nothing is
    invented and no token is dropped.
    """

    out = []
    annotated = False

    for line in lines:

        s = line.strip()

        balance = sum(x.count("(") - x.count(")") for x in out)

        if (
            out
            and s in TYPE_TOKENS
            and (_open_declaration(out[-1])
                 or (balance > 0
                     and not out[-1].strip().endswith(
                         (";", "{", "}"))))
        ):
            out[-1] = f"{out[-1].rstrip()} /* {s} */"
            annotated = True
            continue

        if (
            out
            and _CLOSERS.match(s)
            and (annotated or _unbalanced(out[-1]))
            and not out[-1].strip().endswith((";", "{", "}"))
        ):
            prev = out[-1].rstrip()

            if s.startswith(")"):
                out[-1] = prev + s
            else:
                out[-1] = f"{prev} {s}"

            annotated = False
            continue

        annotated = False
        out.append(line)

    return out


def normalize_entry_text(text):
    """Normalize every syntax block of an entry.

    Returns (normalized_text, repaired_declaration_count).
    """

    blocks = segment(text)
    repaired = 0

    for block in blocks:

        if block["kind"] != "syntax":
            continue

        header, body = block["lines"][0], block["lines"][1:]

        fixed = normalize_syntax_lines(body)

        repaired += len(body) - len(fixed)

        block["lines"] = [header] + fixed

    return join_blocks(blocks), repaired


def canonical(text):
    """Whitespace/annotation-insensitive form for comparisons.

    Drops comments and lone type-token lines so that raw and
    normalized syntax compare equal.
    """

    kept = [
        line for line in text.split("\n")
        if line.strip() not in TYPE_TOKENS
    ]

    joined = re.sub(r"/\*.*?\*/", "", "".join(kept))

    return re.sub(r"\s+", "", joined)


def count_type_artifacts(text):
    """Lone type-token lines inside syntax blocks."""

    total = 0

    for block in segment(text):
        if block["kind"] == "syntax":
            total += sum(
                1 for line in block["lines"][1:]
                if line.strip() in TYPE_TOKENS
            )

    return total


# ==========================================
# CODE SPLITTING
# ==========================================

def _depth(line):

    return (
        line.count("{") - line.count("}"),
        line.count("(") - line.count(")"),
    )


def split_code_lines(lines, budget, token_count, label):
    """Split an oversized code block at balanced boundaries.

    Prefers cutting where brace and parenthesis depth are zero
    so each piece is a set of complete statements. Falls back to
    the last line boundary that fits. Continuation pieces start
    with a '[label, continued]' marker.
    """

    pieces = []
    current = []
    used = 0
    brace = paren = 0
    last_safe = None

    marker = f"[{label}, continued]"
    marker_cost = token_count(marker) + 1

    def flush(upto):
        nonlocal current, used, brace, paren, last_safe

        piece = current[:upto]
        rest = current[upto:]

        pieces.append(piece)

        current = rest
        used = sum(token_count(x) + 1 for x in current)
        brace = paren = 0

        for x in current:
            b, p = _depth(x)
            brace += b
            paren += p

        last_safe = None

    for line in lines:

        cost = token_count(line) + 1
        limit = budget - (marker_cost if pieces else 0)

        if current and used + cost > limit:

            cut = last_safe if last_safe else len(current)

            flush(cut)

        current.append(line)
        used += cost

        b, p = _depth(line)
        brace += b
        paren += p

        if brace <= 0 and paren <= 0:
            last_safe = len(current)

    if current:
        pieces.append(current)

    return [
        ([marker] + piece) if i else piece
        for i, piece in enumerate(pieces)
    ]


def split_prose_lines(lines, budget, token_count, overlap):
    """Split prose at line boundaries with line-level overlap."""

    pieces = []
    current = []
    used = 0

    for line in lines:

        cost = token_count(line) + 1

        if current and used + cost > budget:

            pieces.append(current)

            carry = []
            carried = 0

            for prev in reversed(current):
                c = token_count(prev) + 1
                if carried + c > overlap:
                    break
                carry.insert(0, prev)
                carried += c

            current = carry
            used = carried

        current.append(line)
        used += cost

    if current:
        pieces.append(current)

    return pieces


# ==========================================
# CHUNK PACKING
# ==========================================

def pack_blocks(blocks, budget, token_count, overlap=0):
    """Pack blocks into chunks of at most `budget` tokens.

    Returns a list of chunks; each chunk is a dict:
        text   - chunk body
        kinds  - list of block kinds present
        whole  - list of kinds whose complete block is present
        split  - list of kinds that were split across chunks

    Code blocks are never cut mid-statement unless a single
    statement exceeds the budget.
    """

    units = []

    for block in blocks:

        text = "\n".join(block["lines"])
        cost = token_count(text)

        if cost <= budget:
            units.append(
                {"kind": block["kind"], "text": text,
                 "cost": cost, "whole": True}
            )
            continue

        if block["kind"] == "prose":
            pieces = split_prose_lines(
                block["lines"], budget, token_count, overlap
            )
        else:
            pieces = split_code_lines(
                block["lines"], budget, token_count,
                block["kind"].capitalize()
            )

        for piece in pieces:
            body = "\n".join(piece)
            units.append(
                {"kind": block["kind"], "text": body,
                 "cost": token_count(body), "whole": False}
            )

    chunks = []
    cur = []
    used = 0

    def flush():
        nonlocal cur, used

        if not cur:
            return

        chunks.append({
            "text": "\n".join(u["text"] for u in cur),
            "kinds": sorted({u["kind"] for u in cur}),
            "whole": sorted({u["kind"] for u in cur if u["whole"]}),
            "split": sorted(
                {u["kind"] for u in cur if not u["whole"]}
            ),
        })

        cur = []
        used = 0

    for unit in units:

        if cur and used + unit["cost"] + 1 > budget:
            flush()

        cur.append(unit)
        used += unit["cost"] + 1

    flush()

    return chunks


# ==========================================
# CONTEXT TRIMMING
# ==========================================

OMISSION = "[... portion of this entry omitted for length ...]"


def trim_blocks(text, max_chars):
    """Shrink entry text to ~max_chars keeping whole blocks.

    Priority: first prose paragraph (definition), syntax blocks,
    remaining prose, examples. The result keeps original order
    and marks omissions. A single block larger than the budget
    is cut at a balanced boundary (code) or line boundary.

    Returns (text, truncated_flag).
    """

    if len(text) <= max_chars:
        return text, False

    blocks = segment(text)

    sizes = ["\n".join(b["lines"]) for b in blocks]

    first_prose = next(
        (i for i, b in enumerate(blocks) if b["kind"] == "prose"),
        None
    )

    order = []

    if first_prose is not None:
        order.append(first_prose)

    order += [
        i for i, b in enumerate(blocks)
        if b["kind"] == "syntax" and i not in order
    ]
    order += [
        i for i, b in enumerate(blocks)
        if b["kind"] == "prose" and i not in order
    ]
    order += [
        i for i, b in enumerate(blocks)
        if b["kind"] == "example" and i not in order
    ]

    keep = {}
    used = 0

    for i in order:

        size = len(sizes[i]) + 1

        if used + size <= max_chars:
            keep[i] = sizes[i]
            used += size
            continue

        # Partial block only when nothing else was kept yet or
        # it is the definition/syntax that must not vanish.
        room = max_chars - used

        if blocks[i]["kind"] in ("syntax",) or not keep:

            if room > 200:
                lines = blocks[i]["lines"]
                piece = (
                    split_code_lines(
                        lines, max(room // 4, 20),
                        lambda x: len(x) // 4 + 1,
                        blocks[i]["kind"].capitalize()
                    )[0]
                    if blocks[i]["kind"] != "prose"
                    else lines[:max(room // 80, 1)]
                )
                keep[i] = "\n".join(piece)
                used += len(keep[i]) + 1

    pieces = []
    previous = -1

    for i in sorted(keep):

        if i != previous + 1:
            pieces.append(OMISSION)

        pieces.append(keep[i])
        previous = i

    if previous != len(blocks) - 1:
        pieces.append(OMISSION)

    return "\n".join(pieces), True
