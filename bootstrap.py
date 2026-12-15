"""Chunk embeddings for semantic search.

The index holds only 721 chunks of 384 numbers each (about 1 MB),
so exact cosine search over an in-memory matrix is faster than a
vector database and needs no extra service or dependency at query
time. The matrix is stored next to chunks.jsonl as embeddings.npz
and is rebuilt only if it is missing or does not match the chunks
and the embedding model.
"""

import numpy as np

import config

FILE_NAME = "embeddings.npz"


def matrix_path(paths):
    return paths.root / FILE_NAME


def _valid(data, chunk_ids):
    return (
        str(data["model"]) == config.EMBEDDING_MODEL
        and bool(data["normalized"]) == config.NORMALIZE_EMBEDDINGS
        and data["chunk_ids"].tolist() == chunk_ids
        and data["matrix"].shape[0] == len(chunk_ids)
    )


def load_matrix(paths, chunk_ids):
    """Return the stored matrix, or None if absent or stale."""

    path = matrix_path(paths)

    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as data:
            if _valid(data, chunk_ids):
                return data["matrix"].astype("float32")
    except (OSError, ValueError, KeyError):
        pass

    return None


def build_matrix(paths, chunks, embeddings, status=print, save=True):
    """Embed every chunk in order and (optionally) store the result."""

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    status(f"Embedding {len(chunks)} chunks (one-time)...")

    matrix = np.array(
        embeddings.embed_documents(
            [chunk["text"] for chunk in chunks]
        ),
        dtype="float32",
    )

    if save:
        try:
            np.savez_compressed(
                matrix_path(paths),
                matrix=matrix,
                chunk_ids=np.array(chunk_ids),
                model=np.array(config.EMBEDDING_MODEL),
                normalized=np.array(config.NORMALIZE_EMBEDDINGS),
            )
        except OSError:
            status("Could not save embeddings; kept in memory.")

    return matrix


def get_matrix(paths, chunks, embeddings, status=print):
    """Stored matrix if it matches, otherwise build it."""

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    matrix = load_matrix(paths, chunk_ids)

    if matrix is None:
        matrix = build_matrix(paths, chunks, embeddings, status)

    return matrix
