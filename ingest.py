
import argparse
import hashlib
import json
import re
import subprocess
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

import structure

from config import (
    BASE_DIR,
    DATA_DIR,
    MANUAL_PATH,
    INDEX_ROOT,
    ACTIVE_INDEX_FILE,
    LEGACY_INDEX,
    index_paths,
    active_index_name,
    MANUAL_VERSION,
    MANUAL_SOURCE,
    SCHEMA_VERSION,
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    NORMALIZE_EMBEDDINGS,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    INDEX_BATCH_SIZE,
    validate_config,
)


# ==========================================
# 1. HEADING RECOGNITION
# ==========================================

IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"

CHAPTER_PATTERN = re.compile(
    r"^Chapter\s+\d+\s*:",
    re.IGNORECASE
)

HEADING_PATTERN = re.compile(
    rf"^(?P<name>{IDENTIFIER})\s+"
    r"(?P<kind>Simple Attribute|Complex Attribute|"
    r"Group Statement|Group)"
    rf"(?:\s+in\s+(?:a|an|the)\s+"
    rf"(?P<parent>{IDENTIFIER})\s+Group)?$",
    re.IGNORECASE
)

SECTION_NAMES = {
    "Simple Attribute",
    "Simple Attributes",
    "Complex Attribute",
    "Complex Attributes",
    "Group Statement",
    "Group Statements",
}

# Source-specific, manually reviewed scope mappings.
# These mappings are specific to R-2020.09.

VERIFIED_SCOPES = {
    "94.30": "wire_load",
    "101.11": "cell | model",
    "293.2": "electromigration",
    "301.6": "internal_power",
    "326.2": "timing",
    "328.31": "timing",
    "330.7": "timing",
}


# ==========================================
# 2. UTILITY FUNCTIONS
# ==========================================

def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def save_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


# ==========================================
# 3. HTML EXTRACTION
# ==========================================

def extract_lines():

    print("Reading Liberty Reference Manual...")

    soup = BeautifulSoup(
        MANUAL_PATH.read_text(encoding="utf-8"),
        "lxml"
    )

    lines = []

    for element in soup.select("div.t[id]"):

        anchor = element.get("id", "")

        if not re.fullmatch(r"\d+\.\d+", anchor):
            continue

        text = element.get_text(
            separator="",
            strip=False
        )

        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            continue

        lines.append({
            "text": text,
            "page": int(anchor.split(".")[0]),
            "anchor": anchor,
            "classes": element.get("class", [])
        })

    if not lines:

        raise ValueError(
            "No technical text extracted from manual."
        )

    print(f"Extracted {len(lines)} text lines")

    return lines


# ==========================================
# 4. CLEANING
# ==========================================

def clean_lines(lines):

    cleaned = []

    ignored = {
        "Liberty Reference Manual",
        MANUAL_VERSION,
        "Contents",
        "Table of Contents",
    }

    for line in lines:

        text = line["text"]
        classes = set(line["classes"])

        running_header = {
            "h6", "fs5"
        }.issubset(classes)

        # Preserve chapter metadata.
        if CHAPTER_PATTERN.match(text):

            cleaned.append(line)
            continue

        if text in ignored:
            continue

        if text == str(line["page"]):
            continue

        # Remove repeated page furniture.
        if running_header:
            continue

        cleaned.append(line)

    print(f"Retained {len(cleaned)} cleaned lines")

    return cleaned


# ==========================================
# 5. SCOPE-AWARE STRUCTURAL PARSING
# ==========================================

def parse_entries(lines):

    entries = []

    chapter = ""
    section = ""
    current = None

    def flush():

        nonlocal current

        if current is None:
            return

        entry = current.copy()

        entry["text"] = "\n".join(
            entry.pop("body")
        ).strip()

        # Retain headings even when no body exists.
        entry["has_body"] = bool(entry["text"])

        entries.append(entry)

        current = None

    for line in lines:

        text = line["text"]
        classes = set(line["classes"])

        # Chapter transitions
        if CHAPTER_PATTERN.match(text):

            if text != chapter:

                flush()

                chapter = text
                section = ""

            continue

        # Real section headings
        if text in SECTION_NAMES and "ff3" in classes:

            section = text

            # Do not terminate the current entry.
            # Some section labels occur within
            # a group's description.

            continue

        match = HEADING_PATTERN.fullmatch(text)

        if match and "ff3" in classes:

            flush()

            name = match.group("name")

            kind = (
                match.group("kind")
                .lower()
                .replace(" ", "_")
            )

            parent = match.group("parent") or ""

            scope_status = (
                "explicit_heading"
                if parent
                else "unknown"
            )

            # Apply reviewed source-specific mappings.
            if line["anchor"] in VERIFIED_SCOPES:

                parent = VERIFIED_SCOPES[
                    line["anchor"]
                ]

                scope_status = "reviewed"

            current = {
                "entry_id": line["anchor"],
                "name": name,
                "kind": kind,
                "chapter": chapter,
                "section": section,
                "parent_group": parent,
                "scope_status": scope_status,
                "page": line["page"],
                "end_page": line["page"],
                "anchor": line["anchor"],
                "end_anchor": line["anchor"],
                "manual_version": MANUAL_VERSION,
                "source": MANUAL_SOURCE,
                "body": [],
            }

        elif current is not None:

            current["body"].append(text)

            current["end_page"] = line["page"]

            current["end_anchor"] = line["anchor"]

    flush()

    print(f"Parsed {len(entries)} technical entries")

    return entries


# ==========================================
# 5b. GROUP MEMBERSHIP (EVIDENCE-BASED SCOPE)
# ==========================================

MEMBER_LINE = re.compile(
    rf"^(?P<name>{IDENTIFIER})\s*(?::|\(|$)"
)


def annotate_membership(entries):
    """Record which group entries list each construct.

    Group entries in the manual enumerate their member
    attributes and sub-groups. A construct listed in a
    group entry is stored as 'member_of' evidence (a
    string, because Chroma metadata must be scalar).
    This is listing evidence, not an inferred parent.
    """

    known = {entry["name"] for entry in entries}

    membership = {}

    for entry in entries:

        if entry["kind"] != "group":
            continue

        for line in entry["text"].split("\n"):

            # Member listings precede examples; example
            # code would otherwise yield false positives.
            if re.match(r"^Examples?\b", line.strip()):
                break

            match = MEMBER_LINE.match(line.strip())

            if not match:
                continue

            name = match.group("name")

            if name == entry["name"] or name not in known:
                continue

            ref = (
                f"{entry['name']} "
                f"(page {entry['page']}, "
                f"anchor {entry['anchor']})"
            )

            membership.setdefault(name, [])

            if ref not in membership[name]:
                membership[name].append(ref)

    count = 0

    for entry in entries:

        refs = [
            ref for ref in membership.get(entry["name"], [])
            if not ref.startswith(
                f"{entry['name']} ("
            )
        ]

        entry["member_of"] = "; ".join(refs)

        count += bool(refs)

    print(
        f"Entries with group-listing evidence: {count}"
    )

    return entries


# ==========================================
# 5c. SYNTAX NORMALIZATION
# ==========================================

def normalize_entries(entries):
    """Repair declarations split across lines by extraction.

    Lossless: the token stream is verified unchanged.
    """

    repaired = 0

    for entry in entries:

        before = entry["text"]

        text, count = structure.normalize_entry_text(before)

        if structure.canonical(text) != structure.canonical(
            before
        ):
            raise ValueError(
                f"Syntax normalization altered tokens: "
                f"{entry['entry_id']}"
            )

        entry["text"] = text
        entry["syntax_repairs"] = count

        blocks = structure.segment(text)

        entry["syntax_blocks"] = sum(
            b["kind"] == "syntax" for b in blocks
        )
        entry["example_blocks"] = sum(
            b["kind"] == "example" for b in blocks
        )

        repaired += count

    print(
        f"Normalized syntax declarations: {repaired} "
        f"split lines merged"
    )

    return entries


# ==========================================
# 6. PARSER VALIDATION
# ==========================================

def validate_entries(entries):

    if not entries:

        raise ValueError("Parser returned no entries.")

    ids = [entry["entry_id"] for entry in entries]

    if len(ids) != len(set(ids)):

        raise ValueError("Duplicate entry IDs detected.")

    missing_chapters = [
        entry["entry_id"]
        for entry in entries
        if not entry["chapter"]
    ]

    if missing_chapters:

        raise ValueError(
            f"Missing chapter metadata: "
            f"{missing_chapters[:10]}"
        )

    required_names = {
        "timing_sense",
        "timing_type",
        "area",
        "define_cell_area",
        "related_pin",
        "cell_rise",
        "cell_fall",
    }

    extracted_names = {
        entry["name"] for entry in entries
    }

    missing = required_names - extracted_names

    if missing:

        raise ValueError(
            f"Missing required constructs: {missing}"
        )

    by_anchor = {
        entry["anchor"]: entry
        for entry in entries
    }

    timing_sense = by_anchor.get("328.31")

    if not timing_sense:

        raise ValueError(
            "Expected timing_sense anchor missing."
        )

    if timing_sense["end_page"] < 329:

        raise ValueError(
            "Cross-page timing_sense content lost."
        )

    if "Syntax" not in timing_sense["text"]:

        raise ValueError(
            "timing_sense syntax missing."
        )

    area_entries = [
        entry for entry in entries
        if entry["name"] == "area"
    ]

    if len(area_entries) < 2:

        raise ValueError(
            "Distinct area definitions lost."
        )

    for entry in entries:

        if entry["end_page"] < entry["page"]:

            raise ValueError(
                f"Invalid page range: "
                f"{entry['entry_id']}"
            )

    print("\nPARSER VALIDATION")
    print("=" * 50)

    print("Required constructs: PASSED")
    print("Unique entry IDs: PASSED")
    print("Chapter metadata: PASSED")
    print("Cross-page content: PASSED")
    print("Duplicate-name preservation: PASSED")

    print("\nEntry distribution:")

    for kind, count in Counter(
        entry["kind"] for entry in entries
    ).items():

        print(f"  {kind}: {count}")

    print("\nScope metadata:")

    for status, count in Counter(
        entry["scope_status"]
        for entry in entries
    ).items():

        print(f"  {status}: {count}")

    print("\nEntries without body:", sum(
        not entry["has_body"]
        for entry in entries
    ))

    print("\nSelected entries:")

    for entry in entries:

        if entry["name"] in required_names:

            print(
                f"{entry['name']} | "
                f"{entry['kind']} | "
                f"Pages {entry['page']}-"
                f"{entry['end_page']} | "
                f"Scope: "
                f"{entry['parent_group'] or 'Unknown'}"
            )




# ==========================================
# 7. STRUCTURE-AWARE CHUNKING
# ==========================================

def chunk_header(entry):

    refs = "; ".join(
        entry.get("member_of", "").split("; ")[:4]
    ) or "None found"

    return (
        f"Name: {entry['name']}\n"
        f"Type: {entry['kind']}\n"
        f"Chapter: {entry['chapter']}\n"
        f"Parent group: "
        f"{entry['parent_group'] or 'Unknown'}\n"
        f"Listed in groups: {refs}\n"
        f"Source: Liberty Reference Manual "
        f"{entry['manual_version']}, "
        f"page {entry['page']}, anchor {entry['anchor']}\n\n"
    )


def create_chunks(entries):
    """Chunk entries without cutting code blocks.

    Syntax and Example blocks stay whole whenever they fit the
    chunk budget; oversized ones are split only at balanced
    statement boundaries and marked as continued.
    """

    from transformers import AutoTokenizer
    from langchain_core.documents import Document

    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    def token_count(text):

        return len(tokenizer.encode(
            text, add_special_tokens=False
        ))

    documents = []
    records = []

    model_limit = tokenizer.model_max_length

    for entry in entries:

        header = chunk_header(entry)

        available = (
            min(CHUNK_SIZE, model_limit - 2)
            - token_count(header)
            - 8
        )

        if available <= CHUNK_OVERLAP:
            raise ValueError(
                f"Insufficient chunk budget for {entry['name']}"
            )

        blocks = structure.segment(entry["text"])

        packed = structure.pack_blocks(
            blocks, available, token_count, CHUNK_OVERLAP
        ) or [{"text": "", "kinds": [], "whole": [], "split": []}]

        entry["chunk_count"] = len(packed)

        for index, part in enumerate(packed):

            chunk_id = f"{entry['entry_id']}_{index}"

            content = header + part["text"]

            actual = token_count(content)

            if actual > CHUNK_SIZE:
                raise ValueError(
                    f"Chunk token limit exceeded: {chunk_id} "
                    f"({actual} > {CHUNK_SIZE})"
                )

            metadata = {
                key: value
                for key, value in entry.items()
                if key != "text"
            }

            metadata.update({
                "chunk_id": chunk_id,
                "chunk_index": index,
                "chunk_count": len(packed),
                "token_count": actual,
                "has_syntax": "syntax" in part["kinds"],
                "has_example": "example" in part["kinds"],
                "syntax_whole": "syntax" in part["whole"],
                "code_split": bool(
                    {"syntax", "example"} & set(part["split"])
                ),
            })

            documents.append(
                Document(
                    page_content=content, metadata=metadata
                )
            )

            records.append({
                "chunk_id": chunk_id,
                "text": content,
                "metadata": metadata,
            })

    print(f"Generated {len(documents)} chunks")

    return documents, records


# ==========================================
# 8. VECTOR DATABASE BUILDING
# ==========================================

def build_vectorstore(documents, output_path):
    """Build Chroma directly at its final location.

    No directory is moved afterwards, so Windows file locks on
    the SQLite/HNSW files cannot break the build.
    """

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={
            "normalize_embeddings": NORMALIZE_EMBEDDINGS
        },
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(output_path),
        collection_metadata={"hnsw:space": "cosine"},
    )

    total = len(documents)

    for start in range(0, total, INDEX_BATCH_SIZE):

        batch = documents[start:start + INDEX_BATCH_SIZE]

        vectorstore.add_documents(
            batch,
            ids=[doc.metadata["chunk_id"] for doc in batch],
        )

        print(f"Indexed {min(start + len(batch), total)}/{total}")

    indexed = set(vectorstore.get(include=[])["ids"])

    if indexed != {d.metadata["chunk_id"] for d in documents}:
        raise RuntimeError("Vector database ID validation failed.")

    print("Vector database ID validation: PASSED")

    try:
        vectorstore._client._system.stop()
    except Exception:
        pass


# ==========================================
# 9. MANIFEST
# ==========================================

def create_manifest(name, entries, chunks, paths):

    return {
        "schema_version": SCHEMA_VERSION,
        "index_name": name,
        "manual_version": MANUAL_VERSION,
        "manual_source": MANUAL_SOURCE,
        "manual_sha256": file_hash(MANUAL_PATH),
        "embedding_model": EMBEDDING_MODEL,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "collection_name": COLLECTION_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "entry_count": len(entries),
        "chunk_count": len(chunks),
        "entries_sha256": file_hash(paths.entries),
        "chunks_sha256": file_hash(paths.chunks),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation": "built",
    }


# ==========================================
# 10. INDEPENDENT BUILD / VERIFY / ACTIVATE
# ==========================================

def build_index(name):
    """Build a new index in indexes/<name>/ and verify it.

    The active index is never touched. The manifest is written
    last; a directory without one is an incomplete build.
    """

    if name == LEGACY_INDEX:
        raise ValueError("'legacy' is reserved for the original index.")

    paths = index_paths(name)

    if paths.root.exists():
        raise FileExistsError(
            f"Index '{name}' already exists. Choose another "
            f"name; existing indexes are never overwritten."
        )

    validate_config(require_manual=True)

    print("=" * 50)
    print(f"LIBERTY REFERENCE AI - BUILD INDEX '{name}'")
    print("=" * 50)

    lines = clean_lines(extract_lines())
    entries = parse_entries(lines)
    entries = annotate_membership(entries)
    entries = normalize_entries(entries)

    validate_entries(entries)

    paths.root.mkdir(parents=True)

    try:

        documents, chunks = create_chunks(entries)

        save_jsonl(paths.entries, entries)
        save_jsonl(paths.chunks, chunks)

        build_vectorstore(documents, paths.chroma)

        save_json(
            paths.meta,
            create_manifest(name, entries, chunks, paths)
        )

    except Exception:

        print(
            f"\nBuild failed. Partial directory kept for "
            f"inspection (never active): {paths.root}"
        )

        raise

    print(f"\nBuilt index '{name}': {len(entries)} entries, "
          f"{len(chunks)} chunks")

    verify_index(name)


def verify_child(name):
    """Runs in a fresh process: open the index and query it."""

    import chromadb

    paths = index_paths(name)

    meta = json.loads(paths.meta.read_text(encoding="utf-8"))

    client = chromadb.PersistentClient(path=str(paths.chroma))

    collection = client.get_collection(COLLECTION_NAME)

    count = collection.count()

    if count != meta["chunk_count"]:
        raise SystemExit(
            f"chunk count mismatch: {count} != "
            f"{meta['chunk_count']}"
        )

    entries = [
        json.loads(x)
        for x in paths.entries.read_text(
            encoding="utf-8"
        ).splitlines() if x.strip()
    ]

    if len(entries) != meta["entry_count"]:
        raise SystemExit("entry count mismatch")

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={
                "normalize_embeddings": NORMALIZE_EMBEDDINGS
            },
        ),
        persist_directory=str(paths.chroma),
    )

    for query, expected in (
        ("timing_sense attribute", "timing_sense"),
        ("define_cell_area", "define_cell_area"),
    ):
        hits = store.similarity_search(query, k=5)

        if not any(
            d.metadata["name"] == expected for d in hits
        ):
            raise SystemExit(f"smoke test failed: {query}")

    print(f"verified: {count} chunks, {len(entries)} entries")


def verify_index(name):
    """Verify in a separate process (no handles held here)."""

    print(f"\nVerifying '{name}' in a fresh process...")

    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
         "--verify-child", name],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
    )

    tail = (result.stdout or "").strip().splitlines()[-1:]

    if result.returncode != 0:
        raise RuntimeError(
            f"Verification failed for '{name}': "
            f"{(result.stderr or result.stdout)[-500:]}"
        )

    print("  " + (tail[0] if tail else "ok"))

    paths = index_paths(name)

    meta = json.loads(paths.meta.read_text(encoding="utf-8"))

    meta["validation"] = "passed"

    save_json(paths.meta, meta)

    print(f"Index '{name}' validated. Not active yet.")


def activate_index(name):

    paths = index_paths(name)

    if name != LEGACY_INDEX:

        if not paths.meta.is_file():
            raise FileNotFoundError(
                f"Index '{name}' is missing or incomplete."
            )

        meta = json.loads(paths.meta.read_text(encoding="utf-8"))

        if meta.get("validation") != "passed":
            raise RuntimeError(
                f"Index '{name}' has not passed verification "
                f"(--verify {name})."
            )

    INDEX_ROOT.mkdir(exist_ok=True)

    ACTIVE_INDEX_FILE.write_text(name, encoding="utf-8")

    print(f"Active index: {name}")


def list_indexes():

    active = active_index_name()

    names = [LEGACY_INDEX] + sorted(
        p.name for p in INDEX_ROOT.iterdir() if p.is_dir()
    ) if INDEX_ROOT.is_dir() else [LEGACY_INDEX]

    for name in names:

        paths = index_paths(name)

        status = "missing"

        if paths.meta.is_file():
            meta = json.loads(
                paths.meta.read_text(encoding="utf-8")
            )
            status = (
                f"{meta.get('validation', '?')}, "
                f"{meta.get('entry_count')} entries, "
                f"{meta.get('chunk_count')} chunks"
            )

        marker = "*" if name == active else " "

        print(f"{marker} {name:<20} {status}")


# ==========================================
# 11. COMMAND LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Liberty Reference AI ingestion pipeline"
    )

    modes = parser.add_mutually_exclusive_group(required=True)

    modes.add_argument(
        "--validate", action="store_true",
        help="Parse and validate only; writes nothing."
    )
    modes.add_argument(
        "--build", action="store_true",
        help="Build a NEW index (see --name); never overwrites "
             "or activates anything."
    )
    modes.add_argument(
        "--rebuild", action="store_true",
        help="Alias of --build (indexes are never replaced "
             "in place)."
    )
    modes.add_argument("--verify", metavar="NAME")
    modes.add_argument("--activate", metavar="NAME")
    modes.add_argument("--list", action="store_true")
    modes.add_argument("--verify-child", metavar="NAME",
                       help=argparse.SUPPRESS)

    parser.add_argument(
        "--name",
        help="Index name for --build "
             "(default: build_<timestamp>)."
    )

    args = parser.parse_args()

    if args.verify_child:
        verify_child(args.verify_child)

    elif args.validate:
        validate_config(require_manual=True)
        entries = normalize_entries(annotate_membership(
            parse_entries(clean_lines(extract_lines()))
        ))
        validate_entries(entries)
        print("\nValidation completed. No index files modified.")

    elif args.build or args.rebuild:
        build_index(
            args.name
            or datetime.now().strftime("build_%Y%m%d_%H%M%S")
        )

    elif args.verify:
        verify_index(args.verify)

    elif args.activate:
        activate_index(args.activate)

    else:
        list_indexes()


if __name__ == "__main__":

    main()
