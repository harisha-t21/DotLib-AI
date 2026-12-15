"""Make an index usable on a fresh machine (e.g. Streamlit Cloud).

Answering questions needs only the index files, never the manual
itself. The vector database is a binary cache of ``chunks.jsonl``
and is not portable between chromadb versions or operating
systems, so a deployment only needs to ship the two JSONL files and
rebuild the vectors on first start.
"""

import dataclasses
import json
import tempfile
from pathlib import Path

import config


def _writable(path):
    """True if a directory can be created and written at path."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _load_documents(chunks_path):
    from langchain_core.documents import Document

    documents = []
    with open(chunks_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                documents.append(Document(
                    page_content=record["text"],
                    metadata=record["metadata"],
                ))
    return documents


def rebuild_vectors(paths, status=print):
    """Rebuild the Chroma store from chunks.jsonl.

    Returns the IndexPaths to use. If the index directory is not
    writable, the vectors go to a temporary directory instead.
    """

    if not paths.chunks.is_file():
        raise FileNotFoundError(
            f"{paths.chunks} not found (index '{paths.name}')."
        )

    target = paths.chroma

    if not _writable(target.parent):
        target = Path(tempfile.gettempdir()) / (
            f"liberty_chroma_{paths.name}"
        )

    # A previous attempt that died half-way must not be reused.
    if target.exists() and not (target / "chroma.sqlite3").exists():
        import shutil
        shutil.rmtree(target, ignore_errors=True)

    if (target / "chroma.sqlite3").exists():
        return dataclasses.replace(paths, chroma=target)

    status("Building the vector index (first start only)...")

    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    documents = _load_documents(paths.chunks)

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.EMBEDDING_DEVICE},
        encode_kwargs={
            "normalize_embeddings": config.NORMALIZE_EMBEDDINGS
        },
    )

    store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(target),
        collection_metadata={"hnsw:space": "cosine"},
    )

    batch = config.INDEX_BATCH_SIZE

    for start in range(0, len(documents), batch):
        part = documents[start:start + batch]
        store.add_documents(
            part, ids=[d.metadata["chunk_id"] for d in part]
        )

    indexed = set(store.get(include=[])["ids"])

    if indexed != {d.metadata["chunk_id"] for d in documents}:
        raise RuntimeError("Vector index validation failed.")

    status(f"Vector index ready ({len(documents)} chunks).")

    return dataclasses.replace(paths, chroma=target)
