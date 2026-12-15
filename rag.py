import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

import config
import structure
from llm_errors import LLMServiceError, classify_error, format_wait
from prompts import SYSTEM_PROMPT, USER_PROMPT


# ==========================================
# DATA LOADING
# ==========================================

def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def tokenize(text):

    return re.findall(
        r"[a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?",
        text.lower()
    )


# ==========================================
# HYBRID RETRIEVER
# ==========================================

class LibertyRetriever:

    def __init__(self, index=None):
        """Open an index by name (default: the active index)."""

        self.paths = config.index_paths(index)

        self.index_name = self.paths.name

        for path in (self.paths.entries, self.paths.chunks):
            if not path.exists():
                raise FileNotFoundError(
                    f"Knowledge base files are missing for index "
                    f"'{self.index_name}' ({path.name}). "
                    f"Build one with: python ingest.py --build "
                    f"--name <name>, or deploy the index's "
                    f"entries.jsonl and chunks.jsonl."
                )


        self.entries = load_jsonl(self.paths.entries)
        self.chunks = load_jsonl(self.paths.chunks)

        self.entry_map = {
            entry["entry_id"]: entry
            for entry in self.entries
        }

        # Exact identifier index
        self.name_index = defaultdict(list)

        for entry in self.entries:
            self.name_index[
                entry["name"].lower()
            ].append(entry["entry_id"])

        # BM25 keyword index
        self.bm25 = BM25Okapi([
            tokenize(chunk["text"])
            for chunk in self.chunks
        ])

        # Imported lazily so ingestion-only use stays light.
        from langchain_huggingface import HuggingFaceEmbeddings
        from bootstrap import get_matrix

        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": config.EMBEDDING_DEVICE},
            encode_kwargs={
                "normalize_embeddings":
                    config.NORMALIZE_EMBEDDINGS
            }
        )

        # Exact cosine search over an in-memory matrix: 721 x 384
        # floats, so no vector database is needed at query time.
        self.matrix = get_matrix(
            self.paths, self.chunks, self.embeddings
        )

        self.chunk_entry_ids = [
            chunk["metadata"]["entry_id"]
            for chunk in self.chunks
        ]

    # --------------------------------------

    def semantic_search(self, query, k):

        vector = np.asarray(
            self.embeddings.embed_query(query), dtype="float32"
        )

        scores = self.matrix @ vector

        order = np.argsort(-scores, kind="stable")[:k]

        return list(dict.fromkeys(
            self.chunk_entry_ids[i] for i in order
        ))

    def keyword_search(self, query, k):

        scores = self.bm25.get_scores(tokenize(query))

        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        entry_ids = []

        for i in ranked:

            if scores[i] <= 0:
                break

            entry_id = self.chunks[i]["metadata"]["entry_id"]

            if entry_id not in entry_ids:
                entry_ids.append(entry_id)

            if len(entry_ids) >= k:
                break

        return entry_ids

    def exact_search(self, query):

        entry_ids = []

        for token in tokenize(query):
            entry_ids.extend(self.name_index.get(token, []))

        return list(dict.fromkeys(entry_ids))

    @staticmethod
    def rank_fusion(ranked_lists, k):

        scores = defaultdict(float)

        for ranked_ids, weight in ranked_lists:
            for rank, entry_id in enumerate(ranked_ids, 1):
                scores[entry_id] += weight / (k + rank)

        return sorted(scores, key=scores.get, reverse=True)

    # --------------------------------------

    def retrieve(self, query, top_k=None):

        top_k = top_k or config.FINAL_TOP_K

        semantic = self.semantic_search(
            query, config.SEMANTIC_TOP_K
        )
        keyword = self.keyword_search(
            query, config.KEYWORD_TOP_K
        )
        exact = self.exact_search(query)

        ranked = self.rank_fusion(
            [
                (semantic, config.SEMANTIC_WEIGHT),
                (keyword, config.KEYWORD_WEIGHT),
                (exact, config.EXACT_WEIGHT),
            ],
            config.RRF_CONSTANT
        )

        # Explicitly named constructs first; keeps every
        # distinct definition that shares the name
        # (e.g. several 'area' or 'related_pin' entries).
        exact_set = set(exact)

        ranked.sort(key=lambda entry_id: entry_id not in exact_set)

        # Allow all exact matches, otherwise top_k.
        limit = max(top_k, min(len(exact_set), 8))

        return [self.entry_map[i] for i in ranked[:limit]]


# ==========================================
# CONTEXT ASSEMBLY
# ==========================================

KIND_LABELS = {
    "simple_attribute": "Simple Attribute",
    "complex_attribute": "Complex Attribute",
    "group": "Group",
    "group_statement": "Group Statement",
}


def describe_scope(entry):

    parent = entry.get("parent_group")
    status = entry.get("scope_status")

    if parent and status == "explicit_heading":
        return f"{parent} (stated in the manual heading)"

    if parent and status == "reviewed":
        return f"{parent} (manually reviewed against the manual)"

    return "not stated in the entry heading"


def format_page(entry):

    if entry["end_page"] != entry["page"]:
        return f"{entry['page']}-{entry['end_page']}"

    return str(entry["page"])


# ==========================================
# ADAPTIVE CONTEXT BUDGET
# ==========================================

_COMPARE = re.compile(
    r"\b(compar\w*|differen\w*|versus|vs\.?|between|contrast|"
    r"distinguish)\b", re.IGNORECASE
)
_ENUMERATE = re.compile(
    r"\b(all|every|each|list|enumerate|which (?:values|attributes|"
    r"groups))\b", re.IGNORECASE
)
_CODE = re.compile(
    r"\b(syntax|example|sample|how (?:do|to|can)|write|define)\b",
    re.IGNORECASE
)


@dataclass
class ContextPlan:
    tokens: int
    top_k: int
    reasons: list = field(default_factory=list)


_QUALIFIER = re.compile(
    r"\b(attribute|attributes|group|groups|statement)\b",
    re.IGNORECASE
)


def detect_named_constructs(retriever, question):
    """Constructs the user clearly names (for budgeting only).

    Plain words such as 'timing', 'pin' or 'type' are also entry
    names, so a token counts only if it contains an underscore or
    is adjacent to 'attribute' / 'group' / 'statement'. Retrieval
    ranking itself is unchanged.

    Returns (names, entry_ids).
    """

    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", question)

    names = set()
    ids = []

    for i, word in enumerate(words):

        key = word.lower()

        if key not in retriever.name_index:
            continue

        near = any(
            _QUALIFIER.fullmatch(words[j])
            for j in (i - 1, i + 1)
            if 0 <= j < len(words)
        )

        if "_" in word or near:
            names.add(key)
            ids.extend(retriever.name_index[key])

    return names, list(dict.fromkeys(ids))


def plan_budget(question, named_names, matched_entries):
    """Choose a context budget from query complexity.

    named_names     distinct construct names found in the query
    matched_entries entries those names resolve to (duplicate
                    names, e.g. two 'area' definitions, each need
                    room)

    Always within [MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS].
    """

    tokens = 2500
    top_k = config.FINAL_TOP_K
    reasons = ["base 2500"]

    if named_names > 1:
        tokens += 900 * (named_names - 1)
        reasons.append(f"{named_names} named constructs")

    if matched_entries > max(named_names, 1):
        tokens += 600 * (matched_entries - max(named_names, 1))
        reasons.append("duplicate-name definitions")

    if _COMPARE.search(question):
        tokens += 1500
        top_k += 1
        reasons.append("comparison")

    if _ENUMERATE.search(question):
        tokens += 1200
        top_k += 2
        reasons.append("enumeration")

    if _CODE.search(question):
        tokens += 400
        reasons.append("syntax/example")

    if named_names == 0:
        tokens += 1500
        reasons.append("no named construct (conceptual)")

    if len(question.split()) > 40:
        tokens += 500
        reasons.append("long query")

    tokens = max(
        config.MIN_CONTEXT_TOKENS,
        min(tokens, config.MAX_CONTEXT_TOKENS)
    )

    return ContextPlan(tokens, top_k, reasons)


# ==========================================
# CONTEXT ASSEMBLY (BLOCK-AWARE)
# ==========================================

def _fair_shares(sizes, budget):
    """Water-filling: small entries keep all, big ones share."""

    shares = [0] * len(sizes)
    remaining = budget
    pending = list(range(len(sizes)))

    while pending:

        fair = remaining // len(pending)

        small = [i for i in pending if sizes[i] <= fair]

        if not small:
            for i in pending:
                shares[i] = fair
            break

        for i in small:
            shares[i] = sizes[i]
            remaining -= sizes[i]
            pending.remove(i)

    return shares


def build_context(entries, max_tokens=None):
    """Return (context_text, sources) with [S#] labels.

    Entries that fit are sent whole. When the budget is short,
    entries share it fairly and each is trimmed by whole blocks
    (definition, then Syntax, then prose, then Examples) so a
    syntax declaration or example is never cut mid-statement.
    """

    budget_chars = (max_tokens or config.MAX_CONTEXT_TOKENS) * 4

    headers = []

    for number, entry in enumerate(entries, 1):

        headers.append(
            f"[S{number}] {entry['name']} "
            f"({KIND_LABELS.get(entry['kind'], entry['kind'])})\n"
            f"Manual: Liberty Reference Manual "
            f"{entry['manual_version']}\n"
            f"Chapter: {entry['chapter']}\n"
            f"Page: {format_page(entry)}\n"
            f"Source anchor: {entry['anchor']}\n"
            f"Parent group (heading): {describe_scope(entry)}\n"
            f"Listed as a member in group entries: "
            f"{entry.get('member_of') or 'none found'}\n"
        )

    # Keep as many entries as can each get a useful minimum.
    minimum = 900
    keep = len(entries)

    while keep > 2 and (
        sum(len(h) for h in headers[:keep]) + minimum * keep
        > budget_chars
    ):
        keep -= 1

    entries = entries[:keep]
    headers = headers[:keep]

    text_budget = budget_chars - sum(len(h) + 2 for h in headers)

    shares = _fair_shares(
        [len(e["text"]) for e in entries], max(text_budget, 0)
    )

    blocks = []
    sources = []

    for number, (entry, header, share) in enumerate(
        zip(entries, headers, shares), 1
    ):

        text, truncated = structure.trim_blocks(
            entry["text"], max(share, 300)
        )

        blocks.append(f"{header}\n{text}")

        sources.append({
            "id": f"S{number}",
            "name": entry["name"],
            "kind": KIND_LABELS.get(entry["kind"], entry["kind"]),
            "manual_version": entry["manual_version"],
            "chapter": entry["chapter"],
            "page": format_page(entry),
            "anchor": entry["anchor"],
            "parent_group": describe_scope(entry),
            "member_of": entry.get("member_of", ""),
            "text": entry["text"],
            "truncated": truncated,
        })

    return "\n\n---\n\n".join(blocks), sources


_FULLWIDTH_TAG = re.compile(r"[\u3010\[]\s*(S\d+)\s*[\u3011\]]")


def normalize_citations(text):
    """Some models emit 【S1】 instead of [S1]; make them uniform."""

    return _FULLWIDTH_TAG.sub(r"[\1]", text)


# ==========================================
# ANSWER GENERATION
# ==========================================

class LibertyRAG:

    def __init__(self, index=None):

        config.validate_config(require_llm=True)

        self.retriever = LibertyRetriever(index)

        self.llm = self._build_llm()

    @staticmethod
    def _build_llm():

        common = dict(
            temperature=config.LLM_TEMPERATURE,
            timeout=config.LLM_TIMEOUT,
            max_retries=config.LLM_MAX_RETRIES,
        )

        if config.LLM_PROVIDER == "anthropic":

            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=config.ANTHROPIC_MODEL,
                api_key=config.ANTHROPIC_API_KEY,
                max_tokens=4096,
                **common
            )

        if config.LLM_PROVIDER == "openai":

            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=config.OPENAI_MODEL,
                api_key=config.OPENAI_API_KEY or "not-needed",
                base_url=config.OPENAI_BASE_URL or None,
                **common
            )

        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            **common
        )

    _sleep = staticmethod(time.sleep)

    def prepare(self, question):
        """Retrieve and assemble context for a question."""

        question = question.strip()[:config.MAX_QUERY_LENGTH]

        names, ids = detect_named_constructs(
            self.retriever, question
        )

        plan = plan_budget(question, len(names), len(ids))

        entries = self.retriever.retrieve(
            question, top_k=plan.top_k
        )

        return question, entries, plan

    @staticmethod
    def _messages(question, context):

        return [
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT.format(
                question=question, context=context
            )),
        ]

    def ask(self, question, on_status=None):
        """Answer a question. Returns (answer, sources).

        Rate limits and outages are handled here:
          - per-minute rate limits: wait the time the provider
            asks for (up to LLM_MAX_WAIT_SECONDS), then retry;
          - oversized requests: retry with a smaller context;
          - overload / timeouts: exponential backoff;
          - quota, auth, bad model: stop immediately.
        Failures raise LLMServiceError, which carries the
        retrieved sources so they can still be shown.
        """

        question, entries, plan = self.prepare(question)

        tokens = plan.tokens
        context, sources = build_context(entries, tokens)

        self.last_plan = plan

        notify = on_status or (lambda message: None)

        shrinks = 0
        info = None

        for attempt in range(1, config.LLM_MAX_ATTEMPTS + 1):

            try:
                response = self.llm.invoke(
                    self._messages(question, context)
                )
                break

            except Exception as error:

                info = classify_error(error)

                final = (
                    not info.retryable
                    or attempt == config.LLM_MAX_ATTEMPTS
                )

                if info.kind == "too_large":

                    smaller = int(tokens * 0.6)

                    if shrinks >= 2 or smaller < 1200:
                        raise LLMServiceError(
                            info, sources, attempt
                        ) from error

                    shrinks += 1
                    tokens = smaller

                    context, sources = build_context(
                        entries, tokens
                    )

                    notify(
                        f"Request too large; retrying with a "
                        f"smaller context ({tokens} tokens)..."
                    )

                    continue

                if final:
                    raise LLMServiceError(
                        info, sources, attempt
                    ) from error

                delays = config.LLM_BACKOFF_SECONDS

                wait = (
                    info.retry_after + 0.5
                    if info.retry_after is not None
                    else delays[min(attempt - 1, len(delays) - 1)]
                )

                wait = min(wait, config.LLM_MAX_WAIT_SECONDS)

                notify(
                    f"{info.message} Retrying in "
                    f"{format_wait(wait)} "
                    f"(attempt {attempt}/"
                    f"{config.LLM_MAX_ATTEMPTS})..."
                )

                self._sleep(wait)

        content = response.content

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict)
                else str(part)
                for part in content
            )

        self.last_context_tokens = tokens

        return normalize_citations(content), sources


# ==========================================
# COMMAND LINE TEST
# ==========================================

if __name__ == "__main__":

    import sys

    if "--retrieval-only" in sys.argv:

        retriever = LibertyRetriever()

        while True:

            question = input("\nQuestion (exit to quit): ").strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            for rank, entry in enumerate(
                retriever.retrieve(question), 1
            ):
                print(
                    f"{rank}. {entry['name']} | {entry['kind']} | "
                    f"p.{format_page(entry)} | {entry['anchor']} | "
                    f"{entry['chapter']}"
                )

    else:

        rag = LibertyRAG()

        while True:

            question = input("\nQuestion (exit to quit): ").strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            try:
                answer, _ = rag.ask(question, on_status=print)
            except LLMServiceError as error:
                print(f"\n[{error.kind}] {error.user_message}")
                continue

            print("\n" + answer)
