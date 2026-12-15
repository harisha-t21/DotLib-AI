
from pathlib import Path
from dotenv import load_dotenv
import os


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"

MANUAL_PATH = DATA_DIR / "libref.html"
ENTRIES_PATH = DATA_DIR / "entries.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
INDEX_META_PATH = DATA_DIR / "index_meta.json"

CHROMA_PATH = BASE_DIR / "chroma_db"


# ==========================================
# INDEX LOCATIONS
# ==========================================
# Each index is a self-contained directory under indexes/.
# The pre-existing layout (data/ + chroma_db/) is the
# "legacy" index and is never modified by new builds.
# The active index is chosen by the LIBERTY_INDEX environment
# variable, else by indexes/ACTIVE, else "legacy".

from dataclasses import dataclass

INDEX_ROOT = BASE_DIR / "indexes"
ACTIVE_INDEX_FILE = INDEX_ROOT / "ACTIVE"
LEGACY_INDEX = "legacy"


@dataclass(frozen=True)
class IndexPaths:
    name: str
    root: Path
    entries: Path
    chunks: Path
    chroma: Path
    meta: Path


def index_paths(name=None):

    name = (name or active_index_name()).strip()

    if name == LEGACY_INDEX:
        return IndexPaths(
            name, DATA_DIR, ENTRIES_PATH, CHUNKS_PATH,
            CHROMA_PATH, INDEX_META_PATH
        )

    root = INDEX_ROOT / name

    return IndexPaths(
        name, root, root / "entries.jsonl",
        root / "chunks.jsonl", root / "chroma_db",
        root / "index_meta.json"
    )


def active_index_name():

    override = os.getenv("LIBERTY_INDEX", "").strip()

    if override:
        return override

    if ACTIVE_INDEX_FILE.is_file():
        value = ACTIVE_INDEX_FILE.read_text(
            encoding="utf-8"
        ).strip()
        if value:
            return value

    return LEGACY_INDEX


# ==========================================
# MANUAL CONFIGURATION
# ==========================================

MANUAL_VERSION = "R-2020.09"

MANUAL_SOURCE = "libref.html"

SCHEMA_VERSION = 3


# ==========================================
# EMBEDDING CONFIGURATION
# ==========================================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

EMBEDDING_DEVICE = "cpu"

NORMALIZE_EMBEDDINGS = True

COLLECTION_NAME = "liberty_reference"

CHUNK_SIZE = 420

CHUNK_OVERLAP = 40

INDEX_BATCH_SIZE = 64


# ==========================================
# RETRIEVAL CONFIGURATION
# ==========================================

SEMANTIC_TOP_K = 15

KEYWORD_TOP_K = 15

FINAL_TOP_K = 5

RRF_CONSTANT = 60

SEMANTIC_WEIGHT = 1.0

KEYWORD_WEIGHT = 1.0

EXACT_WEIGHT = 3.0

# Adaptive context budget: each query gets between MIN and MAX
# tokens depending on its complexity (see rag.plan_budget).
MIN_CONTEXT_TOKENS = 2000

MAX_CONTEXT_TOKENS = 6000


# ==========================================
# LLM CONFIGURATION
# ==========================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER", "gemini"
).strip().lower()

# Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()

# Anthropic (Claude)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "").strip()

# OpenAI-compatible (OpenAI, Groq, local Ollama, ...)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip()

LLM_TEMPERATURE = 0.0

LLM_TIMEOUT = 60

LLM_MAX_RETRIES = 1

# Application-level handling of rate limits / outages
LLM_MAX_ATTEMPTS = 5

LLM_MAX_WAIT_SECONDS = 30

LLM_BACKOFF_SECONDS = (2, 5, 10, 20)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

APP_NAME = "Liberty Reference AI"

APP_VERSION = "1.0.0"

MAX_QUERY_LENGTH = 4000


# ==========================================
# CONFIGURATION VALIDATION
# ==========================================

def validate_config(require_llm=False, require_manual=False):
    """Check settings.

    The manual is needed only to build an index (ingest.py passes
    require_manual=True). Answering questions needs just the index,
    so a deployment can run without the copyrighted manual.
    """

    if require_manual and not MANUAL_PATH.is_file():
        raise FileNotFoundError(
            f"Manual not found: {MANUAL_PATH}"
        )

    if CHUNK_SIZE <= CHUNK_OVERLAP:
        raise ValueError(
            "Chunk size must exceed chunk overlap."
        )

    if require_llm:

        required = {
            "gemini": [
                ("GOOGLE_API_KEY", GOOGLE_API_KEY),
                ("GEMINI_MODEL", GEMINI_MODEL),
            ],
            "anthropic": [
                ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY),
                ("ANTHROPIC_MODEL", ANTHROPIC_MODEL),
            ],
            "openai": [
                ("OPENAI_MODEL", OPENAI_MODEL),
            ],
        }

        if LLM_PROVIDER not in required:
            raise ValueError(
                "LLM_PROVIDER must be gemini, anthropic "
                "or openai"
            )

        for name, value in required[LLM_PROVIDER]:
            if not value:
                raise ValueError(
                    f"{name} is missing from .env"
                )

        # Hosted OpenAI-compatible services need a key;
        # a local Ollama server does not.
        if (
            LLM_PROVIDER == "openai"
            and not OPENAI_API_KEY
            and not OPENAI_BASE_URL
        ):
            raise ValueError(
                "OPENAI_API_KEY is missing from .env"
            )
