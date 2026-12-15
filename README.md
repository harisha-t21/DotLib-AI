# DotLib AI

**Understand Liberty. One question at a time.**

DotLib AI is a Retrieval-Augmented Generation (RAG) chatbot that helps engineers, researchers and students explore the Liberty Reference Manual R-2020.09 using natural-language questions.

## 1. Project overview and problem statement

Liberty (`.lib`) is a semiconductor library format used in electronic design automation (EDA) to describe cell functionality, timing and power characteristics. Its reference manual contains detailed definitions, syntax, examples and group relationships.

**The problem:** Finding the correct definition in a lengthy technical manual is time-consuming. Identical attribute names can occur in different parent groups, and a general-purpose chatbot may confuse their meanings or generate unsupported syntax.

**The solution:** DotLib AI retrieves relevant documentation before asking an LLM to generate an answer. It presents explanations, syntax, allowed values, scope and source references where applicable. Users can inspect the original excerpts instead of relying on the generated answer alone.

For example, a user can ask about `timing_sense`, compare `cell_rise` and `cell_fall`, or distinguish different definitions of `area`.

[Explore the Liberty Reference Manual R-2020.09](https://zao111222333.github.io/liberty-db/2020.09/reference_manual.html)

## 2. Key features

- **Structured technical answers:** Overview, syntax, allowed values, examples, use cases, parent group and scope, constraints, related attributes and source references. The prompt omits sections that do not apply.
- **Hybrid retrieval:** Semantic search, BM25 keyword ranking and exact-name lookup are combined using weighted Reciprocal Rank Fusion (RRF), with explicitly named constructs prioritized.
- **Scope-aware retrieval:** Distinguishes simple attributes, complex attributes, groups and group statements. Parent scope is derived from manual headings and a reviewed mapping; group membership is retained separately.
- **Syntax-preserving processing:** Repairs declarations split by HTML extraction, checks token preservation and packs prose, syntax and example blocks without intentionally cutting code mid-declaration.
- **Traceable citations:** The prompt requires technical sentences to carry source tags such as `[S1]`, linked to manual version, page, anchor (for example `328.31`) and scope. Retrieved excerpts can be inspected in the chatbot.
- **Evidence-based responses:** When information cannot be supported by retrieved documentation, the prompt instructs the model to acknowledge that it could not be verified from the reference manual.
- **Adaptive context budgeting:** Plans 2,000–6,000 estimated context tokens based on query complexity, with retrieval depth adjusted for comparisons and enumerations.
- **Groq-powered generation:** Uses LangChain's OpenAI-compatible adapter to access Groq. Other provider adapters exist in the code but are not used in this project.
- **Resilient error handling:** Classifies API failures, retries transient errors, reduces oversized contexts and preserves retrieved sources when generation fails.
- **Versioned knowledge base:** Builds and verifies independent indexes, supports explicit activation and allows rollback through the `ACTIVE` pointer.

## 3. Technology stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python | Application and data processing |
| Frontend | Streamlit, CSS, HTML, SVG | Landing page and chatbot |
| Orchestration | LangChain | Embedding, vector-store and model integration |
| HTML parsing | Beautiful Soup, lxml | Extract reference manual content |
| Embeddings | `BAAI/bge-small-en-v1.5` | Local semantic representations |
| Embedding runtime | sentence-transformers / langchain-huggingface | CPU inference |
| Semantic search | NumPy | Exact cosine search over a precomputed `embeddings.npz` matrix (721 × 384) |
| Index building | ChromaDB | Written by `ingest.py` for index verification; not used at query time |
| Lexical retrieval | rank-bm25 | Keyword ranking |
| Exact retrieval | Python identifier index | Match technical names |
| Generation | Groq API | LLM inference |
| API adapter | langchain-openai / ChatOpenAI | OpenAI-compatible Groq endpoint |
| Configuration | python-dotenv | Load environment variables |

Groq is the generation provider used in this project. The `ChatOpenAI` class and `OPENAI_*` environment variable names are compatibility interfaces, not evidence that OpenAI's hosted API is used. The source also contains optional provider adapters that are not part of the documented Groq workflow.

## 4. Installation and setup

### 1. Prepare the environment

Python 3.11 is a suggested starting version, not a verified minimum. Run the following in Windows PowerShell from the project directory (adjust the path to your own folder):

```powershell
cd D:\liberty-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you already have a working virtual environment, reuse it. The requirements file includes optional provider packages; installing them does not mean their APIs are used. Dependencies are currently unpinned.

### 2. Prepare the reference manual

Use an authorized copy of the [Liberty Reference Manual R-2020.09](https://zao111222333.github.io/liberty-db/2020.09/reference_manual.html). Save the HTML document as `data/libref.html` (not a PDF or browser shortcut). If the supplied `libref.html` is already available, place it in that location.

### 3. Configure Groq

Create a `.env` file in the project root:

```dotenv
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=your_groq_api_key
OPENAI_MODEL=your_groq_model_id
```

Use your existing Groq credentials and exact working model ID. The original project README gives `openai/gpt-oss-120b` as an example; model availability and your actual selected model have not been verified. Do not set `LLM_PROVIDER=groq` or use `GROQ_API_KEY` alone: the supplied configuration reads the OpenAI-compatible variables above. Without an explicit provider setting, the code defaults to Gemini.

Never commit `.env` or real API keys. The API receives the question and selected manual context for generation; the embeddings are computed locally.

### 4. Prepare the index (first run only)

If a compatible active index already exists, skip rebuilding. Otherwise:

```powershell
.\.venv\Scripts\python.exe ingest.py --validate
.\.venv\Scripts\python.exe ingest.py --build --name reference_v1
.\.venv\Scripts\python.exe ingest.py --verify reference_v1
.\.venv\Scripts\python.exe ingest.py --activate reference_v1
```

The first embedding run may download the Hugging Face model and take time on CPU. A new index must have a unique name. Building does not activate it automatically.

### 5. Launch DotLib AI

Use the redesigned `app.py` in the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed in the terminal, typically `http://localhost:8501`. Select **Launch assistant** or **Start exploring**, then enter a question or choose a suggested query.

## 5. Application preview

Screenshots from a running application can be viewed directly on GitHub without installing dependencies. Live screenshots are not yet available in this repository package. Add the following captures after launching the app locally:

| Screenshot | What it should demonstrate |
|---|---|
| Landing page | DotLib AI branding, introduction and Launch assistant button |
| Chatbot | A real query and its Groq-generated structured response |
| Source references | Expanded retrieved sources and original manual excerpt |

Save the captures as `docs/images/landing.png`, `docs/images/chat.png` and `docs/images/sources.png`. Then uncomment the image references below.

<!--
![Landing page](docs/images/landing.png)
![Chatbot response](docs/images/chat.png)
![Expanded source references](docs/images/sources.png)
-->

## 6. System architecture and working

DotLib AI separates **offline knowledge-base construction** from **online question answering**. This allows the expensive embedding and indexing work to be performed once and reused across queries.

### 6.1 Offline pipeline — document ingestion

```mermaid
flowchart TD
    A[Liberty HTML manual] --> B[Extract and clean text]
    B --> C[Parse entries and annotate membership]
    C --> D[Normalize and validate entries]
    D --> E[Structured entries JSONL]
    D --> F[Structure-aware chunking]
    F --> G[Chunks JSONL with entry IDs]
    G --> H[Local BGE embeddings]
    H --> I[(embeddings.npz matrix)]
    E --> J[Versioned index and manifest]
    G --> J
    I --> J
    J --> K[Verify and activate index]
```

1. **HTML extraction:** `ingest.py` reads `data/libref.html`, extracts nonempty `div.t[id]` text lines with `page.line` anchors, and removes extraction noise. These lines are assembled into construct entries, rather than treating every HTML element as a separate entry. The supplied project documentation reports 564 entries: 352 simple attributes, 144 groups, 66 complex attributes and 2 group statements (counts not independently rerun here).
2. **Scope annotation:** `parent_group` is derived from manual headings and a small reviewed mapping. `member_of` records group entries that list the construct.
3. **Syntax normalization:** `structure.py` repairs split declarations such as `area : value /* float */ ;` and checks that the token stream is preserved.
4. **Structure-aware chunking:** Entries are segmented into prose, syntax and example blocks and packed toward a 420-token target without deliberately splitting code blocks. Chunk headers retain construct name, kind, parent group, page and anchor.
5. **Embedding and indexing:** `BAAI/bge-small-en-v1.5` produces normalized embeddings locally on CPU. The vectors are stored as `embeddings.npz` next to the entry and chunk JSONL files and index metadata, and loaded into memory at start-up. At this size (721 chunks) exact NumPy cosine search takes well under a millisecond, so no vector database or hosted embedding service is needed at query time. If the file is missing or does not match the chunks and model, it is rebuilt automatically (a few minutes on CPU). BM25 and exact-name indexes are constructed in memory at retrieval initialization.
6. **Verification and activation:** Each named index is built separately under `indexes/<name>/`, verified and explicitly activated. The previous index remains available for rollback.

### 6.2 Online pipeline — question answering

```mermaid
flowchart TD
    Q[User question in Streamlit] --> P[Detect named constructs and plan budget]
    P --> S[Semantic search: NumPy cosine]
    P --> B[Keyword search: BM25]
    P --> E[Exact identifier lookup]
    S --> R[Weighted reciprocal rank fusion]
    B --> R
    E --> R
    R --> X[Prioritize exact matches and retrieve full entries]
    X --> C[Adaptive context with source IDs]
    C --> L[LangChain prompt and ChatOpenAI adapter]
    L --> G[Groq API]
    G --> A[Generated answer]
    C --> V[Retrieved source metadata]
    A --> U[Streamlit chatbot]
    V --> U
```

### 6.3 Hybrid retrieval and rank fusion

Semantic search finds conceptually related content even when wording differs. BM25 ranks lexical matches, which are valuable for technical vocabulary. Exact lookup identifies explicitly named constructs using the entry-name index. BM25 and the name index are built in memory when the retriever initializes, not stored as separate persistent databases.

The current implementation calls the three retrievers sequentially, not concurrently. Chunk hits are mapped to parent entries before fusion, allowing the context builder to work with complete construct records. The three ranked lists are combined at **entry level** using weighted reciprocal rank fusion:

$$ RRF(d) = \sum_i \frac{w_i}{60 + rank_i(d)} $$

The default weights are semantic **1**, keyword **1**, exact **3**. The code additionally prioritizes exact matches after fusion. This helps preserve distinct definitions of the same identifier, subject to retrieval limits. Semantic and keyword searches each request up to 15 candidates by default; final retrieval defaults to five entries and adapts to the question.

### 6.4 Context assembly and generation

`rag.py` detects named constructs and plans retrieval depth and an estimated context budget. The context builder distributes space across retrieved entries and attaches source identifiers and scope information. The selected context and question are sent with the grounding instructions in `prompts.py` to Groq through LangChain's OpenAI-compatible client.

The planner starts at 2,500 estimated tokens and adjusts for named constructs, duplicate-name definitions, comparisons, enumerations, syntax/example requests, conceptual questions and query length. It clamps the planned budget to 2,000–6,000 tokens and starts with `FINAL_TOP_K = 5`, increasing retrieval depth for comparisons and enumerations. Oversized-request retries may reduce context below the initial planning minimum. The model is instructed to distinguish definitions by scope, preserve syntax and acknowledge insufficient evidence. The UI displays both the generated response and retrieved source metadata; retrieved sources are evidence candidates, not proof that every generated claim is correct.

### 6.5 Example query walkthrough

Consider **“Compare the two area attributes in the manual.”**

1. The retriever recognizes `area` as a named construct.
2. Exact lookup identifies matching entries, while semantic and BM25 searches find additional relevant context.
3. Rank fusion prioritizes the named definitions rather than treating all occurrences as interchangeable.
4. The context builder includes scope information and source labels for the selected entries.
5. Groq generates a comparison based on the retrieved material.
6. The user can expand the references and inspect the original excerpts.

This is an explanation of the intended execution path, not a recorded evaluation result.

### 6.6 Reliability and response presentation

The backend classifies rate limits, quota, unavailable service, timeout, network, oversized request, authentication, model-not-found and other errors. Retryable failures use provider-suggested delays where available or configured backoff, capped at 30 seconds. Oversized requests reduce the context and retry; quota, authentication and invalid-model failures stop immediately. When a classified generation failure occurs after retrieval, the interface can still display the retrieved excerpts. Chat history is displayed in the session, but each backend request is processed independently.

### 6.7 Structured answer format

The prompt instructs the model to adapt its response to the question, using the following sections where applicable:

1. Overview
2. Syntax
3. Parameters and Allowed Values
4. Example
5. Use Case
6. Parent Group and Scope
7. Important Notes and Constraints
8. Related Attributes
9. Source References

The prompt requires source-supported technical claims, preserves syntax and nesting, distinguishes manual examples from illustrative examples, and instructs the model to acknowledge insufficient evidence. These are prompting rules, not a guarantee of factual correctness.

### Example queries

- What is the `timing_sense` attribute?
- Compare the two `area` attributes in the manual.
- What does `define_cell_area` do?
- What is the difference between `cell_rise` and `cell_fall`?
- Which values can `timing_type` take?
- Explain the syntax and parent group of a named Liberty attribute.

The chatbot displays retrieved source IDs, names, construct kinds, manual version, chapter, page, anchor, parent group and membership evidence where available. Open **View manual text** to inspect the retrieved excerpt. The reference link opens the manual separately.

## 7. Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit landing page and chatbot |
| `rag.py` | Retrieval, rank fusion, budget planning, context assembly and Groq calls |
| `ingest.py` | Parse, normalize, chunk, build, verify and activate indexes |
| `structure.py` | Block segmentation, syntax normalization, packing and trimming |
| `prompts.py` | Structured response and grounding instructions |
| `llm_errors.py` | Error classification, retry-after parsing and key redaction |
| `config.py` | Settings, paths and active-index selection |
| `evaluate.py` | Retrieval, chunking, syntax and citation evaluation |
| `tests/` | Unit tests and gold retrieval queries referenced by project documentation; not supplied with the latest individual files |
| `requirements.txt` | Python dependencies |
| `.env` | Local Groq credentials (not committed) |
| `data/libref.html` | Local reference manual (not included in repository) |
| `indexes/` | Versioned indexes and `ACTIVE` pointer |
| `reports/` | Generated evaluation reports |
| `docs/images/` | Planned application screenshots |

Each named index contains `entries.jsonl`, `chunks.jsonl`, `index_meta.json`, `embeddings.npz` and (when built locally) `chroma_db/`. The legacy layout stores JSONL and metadata under `data/` and ChromaDB under the root `chroma_db/` directory.

## 8. Evaluation and limitations

Run `python evaluate.py --index reference_v1` from the configured environment to evaluate retrieval and index quality. The evaluation script supports retrieval ranking metrics, extraction checks and context assembly checks. The retrieval evaluation requires `tests/eval_queries.json`; ensure that file is present before running it. No benchmark scores are claimed here.

- The knowledge base covers the supplied R-2020.09 manual, not arbitrary uploaded `.lib` files.
- Generated answers can contain errors; inspect the retrieved documentation.
- Groq requires network access and valid credentials. Embedding inference runs locally.
- Chat history is not passed to the model as conversational memory.
- Live deployment and API performance are not asserted in this README.
