import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel, Field

# Ensure project root is on sys.path so vector_db / keyword_search / data_pipeline resolve
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env", encoding="utf-8-sig")

from knowledge_graph.graph_retrieval import retrieve_triples  # noqa: E402
from retrieval.hybrid_search import hybrid_search  # noqa: E402
from vector_db.chroma_store import get_collection  # noqa: E402


DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
DEFAULT_LLM_TIMEOUT = 30.0
ABSTENTION_MESSAGE = (
    "Insufficient evidence in the retrieved medical literature to answer this query."
)

PLACEHOLDER_API_KEYS = {
    "your_new_key_here",
    "your_api_key_here",
    "changeme",
}

# Minimum length thresholds for verified verbatim quotes
MIN_QUOTE_CHARS = 15
MIN_QUOTE_WORDS = 3

# Groq models supporting strict: true Structured Outputs (constrained decoding)
STRICT_SCHEMA_MODELS = {
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
}

# Matches structured citation tokens (e.g., PMID-12345, DOC_1, CHUNK-2) without
# misclassifying plain numeric brackets such as [10000].
CITATION_TOKEN_PATTERN = re.compile(
    r"^(?:PMID|DOC|CHUNK|PAPER)[-_:]?[A-Za-z0-9._-]+$",
    re.IGNORECASE,
)

LLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "answer": {"type": "string"},
        "cited_doc_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "evidence_sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["doc_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["supported", "answer", "cited_doc_ids", "evidence_sentences"],
    "additionalProperties": False,
}

_llm_client_cache: dict[tuple[str, str, float], OpenAI] = {}


# ---------- Shared Config Helpers ----------
def _clean_env(name: str) -> str:
    return (os.getenv(name) or "").strip()


def _is_valid_secret(value: str) -> bool:
    return bool(value) and value.lower() not in PLACEHOLDER_API_KEYS


def is_llm_configured() -> bool:
    """Return True when LLM_API_KEY is set to a non-placeholder value."""
    return _is_valid_secret(_clean_env("LLM_API_KEY"))


def is_embedding_configured() -> bool:
    """Return True when BASE_URL, non-placeholder API_KEY, and MODEL are all set."""
    return bool(
        _clean_env("BASE_URL")
        and _is_valid_secret(_clean_env("API_KEY"))
        and _clean_env("MODEL")
    )


def get_llm_model() -> str:
    """Return the configured LLM model or the default."""
    return _clean_env("LLM_MODEL") or DEFAULT_LLM_MODEL


def get_strict_schema_models() -> set[str]:
    """Return models configured for strict JSON Schema decoding."""
    extra_raw = _clean_env("LLM_STRICT_SCHEMA_MODELS")
    if not extra_raw:
        return set(STRICT_SCHEMA_MODELS)
    extra = {m.strip() for m in extra_raw.split(",") if m.strip()}
    return set(STRICT_SCHEMA_MODELS) | extra


def _get_llm_timeout() -> float:
    raw = _clean_env("LLM_TIMEOUT_SECONDS")
    if not raw:
        return DEFAULT_LLM_TIMEOUT
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_LLM_TIMEOUT
    if not math.isfinite(parsed) or parsed <= 0:
        return DEFAULT_LLM_TIMEOUT
    return min(parsed, 300.0)


def reset_llm_client_cache() -> None:
    """Clear cached OpenAI clients (useful in tests)."""
    _llm_client_cache.clear()


# ---------- Structured Output Schemas (Paper-Ready Contract) ----------
class Citation(BaseModel):
    doc_id: str
    title: str
    score: float
    retrieval_sources: list[str] = Field(default_factory=list)


class EvidenceSentence(BaseModel):
    doc_id: str
    quote: str
    verified_in_source: bool


class VerificationReport(BaseModel):
    valid_citations_only: bool
    has_inline_citations: bool
    hallucinated_citations_removed: list[str]
    exact_quote_match_rate: float
    retrieval_mode: str
    structured_output_mode: str
    model: str


class ExplainedResponse(BaseModel):
    query: str
    supported: bool
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sentences: list[EvidenceSentence] = Field(default_factory=list)
    reasoning_paths: list[str] = Field(default_factory=list)
    verification: VerificationReport


class _RawEvidenceItem(BaseModel):
    doc_id: str = ""
    quote: str = ""
    malformed: bool = False


class _ValidatedLLMPayload(BaseModel):
    supported: bool = False
    answer: str = ""
    cited_doc_ids: list[str] = Field(default_factory=list)
    evidence_sentences: list[_RawEvidenceItem] = Field(default_factory=list)


# ---------- Retrieval Adapter (ChromaDB Semantic + BM25 + RRF) ----------
def _extract_doc_fields(chunk_id: str, metadata: dict[str, Any] | None) -> tuple[str, str]:
    meta = metadata or {}
    raw_pmid = meta.get("pmid") or meta.get("PMID")
    if raw_pmid is not None and str(raw_pmid).strip():
        pmid_str = str(raw_pmid).strip()
        doc_id = pmid_str if pmid_str.upper().startswith("PMID") else f"PMID-{pmid_str}"
    else:
        doc_id = str(
            meta.get("doc_id")
            or meta.get("paper_id")
            or meta.get("source_id")
            or chunk_id
        ).strip()

    raw_title = meta.get("title") or meta.get("paper_title") or meta.get("heading")
    if raw_title and str(raw_title).strip():
        title = str(raw_title).strip()
    else:
        parts = [
            str(p).strip()
            for p in (meta.get("section"), meta.get("year"))
            if p is not None and str(p).strip()
        ]
        title = f"{doc_id} ({', '.join(parts)})" if parts else "Untitled Document"

    return doc_id, title


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
) -> tuple[list[dict[str, Any]], str]:
    """
    Runs BM25 keyword search and (when Qwen3 embedding env vars are set)
    ChromaDB cosine semantic search, fused via Reciprocal Rank Fusion (RRF).
    """
    query_embedding = None
    if is_embedding_configured():
        try:
            from data_pipeline.qwen_embedder import embed_query

            query_embedding = embed_query(query)
        except Exception as exc:
            print(f"[WARN] Semantic search skipped ({exc}). Falling back to BM25-only.")
    else:
        print(
            "[INFO] BASE_URL / API_KEY / MODEL not set in .env; running BM25-only retrieval."
        )

    try:
        results = hybrid_search(query, query_embedding, top_k=top_k, rrf_k=rrf_k)
    except Exception as exc:
        if query_embedding is None:
            raise
        print(f"[WARN] Semantic search failed ({exc}). Falling back to BM25-only.")
        query_embedding = None
        results = hybrid_search(query, None, top_k=top_k, rrf_k=rrf_k)

    retrieval_mode = "bm25_only" if query_embedding is None else "hybrid"

    ranked: list[dict[str, Any]] = []
    for item in results:
        cid = str(item["chunk_id"])
        meta = item.get("metadata") or {}
        doc_id, title = _extract_doc_fields(cid, meta)
        bm25_score = item.get("bm25_score")
        distance = item.get("distance")
        score = item["rrf_score"] if retrieval_mode == "hybrid" else (bm25_score or 0.0)
        ranked.append({
            "chunk_id": cid,
            "doc_id": doc_id,
            "title": title,
            "text": item["text"],
            "metadata": meta,
            "bm25_score": None if bm25_score is None else round(float(bm25_score), 4),
            "cosine_similarity": None if distance is None else round(max(0.0, 1.0 - float(distance)), 4),
            "rrf_score": item["rrf_score"],
            "retrieval_sources": item["retrieval_sources"],
            "score": round(float(score), 4),
        })

    return ranked, retrieval_mode


# ---------- Helper Functions ----------
def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_context_block(chunks: list[dict[str, Any]], kg_triples: list[list[str]]) -> str:
    lines = ["=== RETRIEVED MEDICAL LITERATURE ==="]
    for c in chunks:
        sources = "+".join(c.get("retrieval_sources", [])) or "unknown"
        lines.append(
            f"[{c['doc_id']}] (Score: {c['score']:.4f}, Via: {sources}) Title: {c['title']}\n"
            f"Text: {c['text']}\n"
        )

    if kg_triples:
        lines.append("=== KNOWLEDGE GRAPH TRIPLES ===")
        for triple in kg_triples:
            if len(triple) == 3:
                lines.append(f"- {triple[0]} --[{triple[1]}]--> {triple[2]}")

    return "\n".join(lines)


def _get_llm_client() -> tuple[OpenAI, str]:
    api_key = _clean_env("LLM_API_KEY")
    base_url = _clean_env("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL
    model = get_llm_model()
    timeout = _get_llm_timeout()

    if not _is_valid_secret(api_key):
        raise ValueError("LLM_API_KEY is missing or invalid in environment configuration.")

    cache_key = (api_key, base_url, timeout)
    client = _llm_client_cache.get(cache_key)
    if client is None:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        _llm_client_cache[cache_key] = client

    return client, model


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM returned invalid JSON output.") from exc

    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")

    return parsed


def _validate_llm_payload(parsed: Any) -> _ValidatedLLMPayload:
    """
    Safely validate and normalize an untrusted LLM JSON payload so malformed
    fields (nulls, strings instead of lists, non-dict evidence items) never
    crash post-processing.
    """
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")

    raw_supported = parsed.get("supported", False)
    if isinstance(raw_supported, bool):
        supported = raw_supported
    elif isinstance(raw_supported, str):
        supported = raw_supported.strip().lower() == "true"
    else:
        supported = bool(raw_supported)

    raw_answer = parsed.get("answer")
    answer = raw_answer.strip() if isinstance(raw_answer, str) else ""

    raw_cited = parsed.get("cited_doc_ids")
    cited_doc_ids: list[str] = []
    if isinstance(raw_cited, list):
        for item in raw_cited:
            if isinstance(item, (str, int)) and not isinstance(item, bool):
                cleaned = str(item).strip()
                if cleaned:
                    cited_doc_ids.append(cleaned)
    elif isinstance(raw_cited, str) and raw_cited.strip():
        cited_doc_ids.append(raw_cited.strip())

    raw_evidence = parsed.get("evidence_sentences")
    evidence_items: list[_RawEvidenceItem] = []
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if not isinstance(item, dict):
                evidence_items.append(_RawEvidenceItem(malformed=True))
                continue
            raw_did = item.get("doc_id")
            raw_quote = item.get("quote")
            doc_id = (
                str(raw_did).strip()
                if isinstance(raw_did, (str, int)) and not isinstance(raw_did, bool)
                else ""
            )
            quote = raw_quote.strip() if isinstance(raw_quote, str) else ""
            evidence_items.append(
                _RawEvidenceItem(
                    doc_id=doc_id,
                    quote=quote,
                    malformed=(not doc_id or not quote),
                )
            )
    elif raw_evidence is not None:
        evidence_items.append(_RawEvidenceItem(malformed=True))

    return _ValidatedLLMPayload(
        supported=supported,
        answer=answer,
        cited_doc_ids=cited_doc_ids,
        evidence_sentences=evidence_items,
    )


def _call_structured_llm(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[dict[str, Any], str]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if model in get_strict_schema_models():
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "grounded_medical_response",
                        "strict": True,
                        "schema": LLM_RESPONSE_SCHEMA,
                    },
                },
                messages=messages,
            )
            raw = completion.choices[0].message.content or "{}"
            return _parse_json_object(raw), "json_schema_strict"
        except BadRequestError as exc:
            print(
                f"[WARN] Strict JSON schema rejected ({exc}). Falling back to json_object."
            )

    completion = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=messages,
    )
    raw = completion.choices[0].message.content or "{}"
    return _parse_json_object(raw), "json_object"


def _scrub_inline_citations(
    answer: str,
    valid_doc_ids: set[str],
    declared_cited_ids: set[str],
) -> tuple[str, list[str], list[str]]:
    """
    Scan bracketed tokens in `answer`, keep valid citations and non-citation
    brackets (e.g., [10000]), and scrub hallucinated citation tokens from the
    returned answer string.
    """
    inline_valid: list[str] = []
    inline_hallucinated: list[str] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        tokens = [tok.strip() for tok in inner.split(",") if tok.strip()]
        if not tokens:
            return match.group(0)

        kept_tokens: list[str] = []
        removed_any = False

        for tok in tokens:
            if tok in valid_doc_ids:
                inline_valid.append(tok)
                kept_tokens.append(tok)
            elif CITATION_TOKEN_PATTERN.fullmatch(tok) or tok in declared_cited_ids:
                inline_hallucinated.append(tok)
                removed_any = True
            else:
                kept_tokens.append(tok)

        if not removed_any:
            return match.group(0)
        if not kept_tokens:
            return ""
        return f"[{', '.join(kept_tokens)}]"

    scrubbed = re.sub(r"\[([^\[\]]+)\]", _replace_bracket, answer)
    # Tidy whitespace artifacts created when a bracket citation is removed
    scrubbed = re.sub(r"[ \t]{2,}", " ", scrubbed)
    scrubbed = re.sub(r"\s+([.,;:!?])", r"\1", scrubbed)
    scrubbed = scrubbed.strip()

    return scrubbed, inline_valid, inline_hallucinated


# ---------- Core Modular Generator ----------
def generate_explained_response(
    query: str,
    chunks: list[dict[str, Any]],
    kg_triples: list[list[str]] | None = None,
    retrieval_mode: str = "custom",
) -> ExplainedResponse:
    """
    Interface-agnostic verification and explanation layer accepting normalized chunks
    with keys: doc_id, title, text, score (and optional retrieval_sources).
    """
    kg_triples = kg_triples or []

    # Always abstain when no retrieved literature chunks are available,
    # even if KG triples were supplied, to prevent ungrounded claims.
    if not chunks:
        return ExplainedResponse(
            query=query,
            supported=False,
            answer=ABSTENTION_MESSAGE,
            citations=[],
            evidence_sentences=[],
            reasoning_paths=[],
            verification=VerificationReport(
                valid_citations_only=True,
                has_inline_citations=False,
                hallucinated_citations_removed=[],
                exact_quote_match_rate=1.0,
                retrieval_mode=retrieval_mode,
                structured_output_mode="none",
                model=get_llm_model(),
            ),
        )

    client, model = _get_llm_client()

    system_prompt = (
        "You are a strict, evidence-grounded medical research assistant.\n"
        "RULES:\n"
        "1. Answer ONLY using the provided RETRIEVED MEDICAL LITERATURE (and KNOWLEDGE GRAPH TRIPLES if present). "
        "Do NOT use outside medical knowledge.\n"
        "2. Every factual sentence in 'answer' MUST end with an inline citation using the exact bracketed doc_id "
        "from the context, e.g. [PMID-12345].\n"
        "3. Preserve the exact hedging and certainty level of the source text (e.g., keep words like 'can', 'may', "
        "'associated with', or 'suggests'; do not strengthen tentative findings into absolute claims).\n"
        "4. If the provided literature does NOT contain enough relevant evidence to answer the query, set 'supported' "
        f"to false, set 'answer' to '{ABSTENTION_MESSAGE}', and return empty arrays for 'cited_doc_ids' and "
        "'evidence_sentences'.\n"
        "5. When 'supported' is true, populate 'evidence_sentences' with 1 to 3 exact verbatim sentences copied "
        "character-for-character from the provided chunk Text fields that support your answer.\n"
        "6. Return ONLY a valid JSON object matching the required schema with keys: "
        "'supported', 'answer', 'cited_doc_ids', and 'evidence_sentences'."
    )

    user_prompt = (
        f"QUERY:\n{query}\n\n"
        f"{_build_context_block(chunks, kg_triples)}\n\n"
        "Respond strictly in JSON."
    )

    parsed_raw, output_mode = _call_structured_llm(client, model, system_prompt, user_prompt)
    payload = _validate_llm_payload(parsed_raw)

    # Group chunks by doc_id so multiple chunks from the same paper all verify cleanly
    chunk_map: dict[str, dict[str, Any]] = {}
    for c in chunks:
        did = str(c["doc_id"]).strip()
        if did not in chunk_map:
            chunk_map[did] = {
                "doc_id": did,
                "title": c.get("title", "Untitled Document"),
                "score": float(c.get("score", 0.0)),
                "texts": [c["text"]],
                "retrieval_sources": list(c.get("retrieval_sources", [])),
            }
        else:
            chunk_map[did]["texts"].append(c["text"])
            chunk_map[did]["score"] = max(
                chunk_map[did]["score"], float(c.get("score", 0.0))
            )
            for s in c.get("retrieval_sources", []):
                if s not in chunk_map[did]["retrieval_sources"]:
                    chunk_map[did]["retrieval_sources"].append(s)

    supported = payload.supported
    raw_answer = payload.answer or ABSTENTION_MESSAGE
    raw_cited_ids = payload.cited_doc_ids

    # Scrub hallucinated inline citations directly from the answer text
    scrubbed_answer, inline_valid_ids, inline_hallucinated_ids = _scrub_inline_citations(
        raw_answer,
        valid_doc_ids=set(chunk_map.keys()),
        declared_cited_ids=set(raw_cited_ids),
    )
    answer = scrubbed_answer or ABSTENTION_MESSAGE

    all_mentioned_ids = list(
        dict.fromkeys(raw_cited_ids + inline_valid_ids + inline_hallucinated_ids)
    )

    valid_citations: list[Citation] = []
    hallucinated_ids: list[str] = []

    for doc_id in all_mentioned_ids:
        if doc_id in chunk_map:
            src = chunk_map[doc_id]
            valid_citations.append(
                Citation(
                    doc_id=src["doc_id"],
                    title=src["title"],
                    score=round(src["score"], 4),
                    retrieval_sources=src["retrieval_sources"],
                )
            )
        elif doc_id not in hallucinated_ids:
            hallucinated_ids.append(doc_id)

    has_inline_citations = len(inline_valid_ids) > 0

    # Verify verbatim quotes against retrieved source texts.
    # Invalid-doc_id and malformed evidence items are counted in the denominator
    # so exact_quote_match_rate cannot be artificially inflated.
    verified_evidence: list[EvidenceSentence] = []
    matched_quotes = 0
    total_evidence_items = 0

    for item in payload.evidence_sentences:
        total_evidence_items += 1
        doc_id = item.doc_id
        quote = item.quote

        if item.malformed:
            if doc_id and doc_id not in chunk_map and doc_id not in hallucinated_ids:
                hallucinated_ids.append(doc_id)
            continue

        if doc_id in chunk_map:
            norm_quote = _normalize_text(quote)
            meets_min_length = (
                len(norm_quote) >= MIN_QUOTE_CHARS
                and len(norm_quote.split()) >= MIN_QUOTE_WORDS
            )
            is_match = meets_min_length and any(
                norm_quote in _normalize_text(t) for t in chunk_map[doc_id]["texts"]
            )
            if is_match:
                matched_quotes += 1
            verified_evidence.append(
                EvidenceSentence(
                    doc_id=doc_id, quote=quote, verified_in_source=is_match
                )
            )
        else:
            if doc_id and doc_id not in hallucinated_ids:
                hallucinated_ids.append(doc_id)

    if total_evidence_items > 0:
        quote_match_rate = round(matched_quotes / total_evidence_items, 3)
    else:
        quote_match_rate = 1.0 if not supported else 0.0

    reasoning_paths = [
        f"{t[0]} --[{t[1]}]--> {t[2]}" for t in kg_triples if len(t) == 3
    ]

    verification = VerificationReport(
        valid_citations_only=(len(hallucinated_ids) == 0),
        has_inline_citations=has_inline_citations,
        hallucinated_citations_removed=hallucinated_ids,
        exact_quote_match_rate=quote_match_rate,
        retrieval_mode=retrieval_mode,
        structured_output_mode=output_mode,
        model=model,
    )

    return ExplainedResponse(
        query=query,
        supported=supported,
        answer=answer,
        citations=valid_citations,
        evidence_sentences=verified_evidence,
        reasoning_paths=reasoning_paths,
        verification=verification,
    )


# ---------- End-to-End CLI ----------
if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or "How does Metformin affect HbA1c?"

    collection = get_collection()
    print(f"\n[0/2] ChromaDB collection '{collection.name}' records: {collection.count()}")
    if collection.count() == 0:
        print(
            "[ERROR] ChromaDB is empty. Run `python main.py` first to ingest sample chunks."
        )
        sys.exit(1)

    print(f"[1/2] Retrieving documents for: '{query}'...")
    chunks, mode = retrieve_chunks(query, top_k=5)
    kg_triples = retrieve_triples(query) if chunks else []
    print(
        f"      Mode: {mode} | Retrieved: {len(chunks)} chunks | KG triples: {len(kg_triples)}"
    )

    print("[2/2] Generating grounded explanation...")
    result = generate_explained_response(
        query=query,
        chunks=chunks,
        kg_triples=kg_triples,
        retrieval_mode=mode,
    )

    print("\n=== FINAL VERIFIED JSON OUTPUT ===")
    print(result.model_dump_json(indent=2))
