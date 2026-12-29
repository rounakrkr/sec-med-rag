import json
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

from keyword_search.bm25_search import bm25_search
from vector_db.chroma_store import get_collection
from vector_db.similarity_search import semantic_search


DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
ABSTENTION_MESSAGE = (
    "Insufficient evidence in the retrieved medical literature to answer this query."
)

# Groq models supporting strict: true Structured Outputs (constrained decoding)
STRICT_SCHEMA_MODELS = {
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
}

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
    candidate_k = max(top_k * 2, top_k)
    fused: dict[str, dict[str, Any]] = {}

    def _upsert(item: dict[str, Any], rank: int, source: str) -> None:
        cid = str(item["chunk_id"])
        meta = item.get("metadata") or {}
        doc_id, title = _extract_doc_fields(cid, meta)

        if cid not in fused:
            fused[cid] = {
                "chunk_id": cid,
                "doc_id": doc_id,
                "title": title,
                "text": item["text"],
                "metadata": meta,
                "bm25_score": None,
                "cosine_similarity": None,
                "rrf_score": 0.0,
                "retrieval_sources": [],
            }

        entry = fused[cid]
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        if source not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append(source)

        if source == "keyword" and item.get("bm25_score") is not None:
            entry["bm25_score"] = round(float(item["bm25_score"]), 4)
        elif source == "semantic" and item.get("distance") is not None:
            # chroma_store uses hnsw:space = "cosine", so similarity = 1 - distance
            entry["cosine_similarity"] = round(
                max(0.0, 1.0 - float(item["distance"])), 4
            )

    # 1. BM25 keyword retrieval (no embedding API required)
    for rank, item in enumerate(bm25_search(query, top_k=candidate_k), start=1):
        _upsert(item, rank, "keyword")

    # 2. Semantic retrieval via Qwen3 embeddings (runs when BASE_URL/API_KEY/MODEL exist)
    semantic_used = False
    if os.getenv("BASE_URL") and os.getenv("API_KEY") and os.getenv("MODEL"):
        try:
            from data_pipeline.qwen_embedder import embed_text

            query_embedding = embed_text(query)
            for rank, item in enumerate(
                semantic_search(query_embedding, top_k=candidate_k), start=1
            ):
                _upsert(item, rank, "semantic")
            semantic_used = True
        except Exception as exc:
            print(f"[WARN] Semantic search skipped ({exc}). Falling back to BM25-only.")
    else:
        print(
            "[INFO] BASE_URL / API_KEY / MODEL not set in .env; running BM25-only retrieval."
        )

    retrieval_mode = "hybrid" if semantic_used else "bm25_only"
    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]

    for entry in ranked:
        score_val = (
            entry["rrf_score"]
            if retrieval_mode == "hybrid"
            else (entry["bm25_score"] if entry["bm25_score"] is not None else 0.0)
        )
        entry["score"] = round(float(score_val), 4)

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
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip() or DEFAULT_LLM_BASE_URL
    model = (os.getenv("LLM_MODEL") or "").strip() or DEFAULT_LLM_MODEL

    if not api_key or api_key == "your_new_key_here":
        raise ValueError("LLM_API_KEY is missing in your root .env file.")

    return OpenAI(api_key=api_key, base_url=base_url), model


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

    if model in STRICT_SCHEMA_MODELS:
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
            return json.loads(raw), "json_schema_strict"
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
    return json.loads(raw), "json_object"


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

    if not chunks and not kg_triples:
        configured_model = (os.getenv("LLM_MODEL") or "").strip() or DEFAULT_LLM_MODEL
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
                model=configured_model,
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

    parsed, output_mode = _call_structured_llm(client, model, system_prompt, user_prompt)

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

    supported = bool(parsed.get("supported", False))
    answer = str(parsed.get("answer", "")).strip() or ABSTENTION_MESSAGE

    # Collect cited IDs from JSON list + inline bracket citations (works for any ID format)
    raw_cited_ids = [
        str(x).strip() for x in parsed.get("cited_doc_ids", []) if str(x).strip()
    ]
    inline_ids: list[str] = []
    for bracket in re.findall(r"\[([^\[\]]+)\]", answer):
        for token in bracket.split(","):
            tok = token.strip()
            if not tok:
                continue
            if tok in chunk_map or re.fullmatch(
                r"(?:PMID|pmid|DOC|doc|CHUNK|chunk|PAPER|paper)[-_:]?[A-Za-z0-9._-]+|\d{5,}",
                tok,
            ):
                inline_ids.append(tok)

    all_mentioned_ids = list(dict.fromkeys(raw_cited_ids + inline_ids))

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
        else:
            hallucinated_ids.append(doc_id)

    has_inline_citations = any(doc_id in chunk_map for doc_id in inline_ids)

    # Verify verbatim quotes against retrieved source texts
    verified_evidence: list[EvidenceSentence] = []
    matched_quotes = 0
    for item in parsed.get("evidence_sentences", []):
        doc_id = str(item.get("doc_id", "")).strip()
        quote = str(item.get("quote", "")).strip()
        if doc_id in chunk_map and quote:
            norm_quote = _normalize_text(quote)
            is_match = any(
                norm_quote in _normalize_text(t) for t in chunk_map[doc_id]["texts"]
            )
            if is_match:
                matched_quotes += 1
            verified_evidence.append(
                EvidenceSentence(
                    doc_id=doc_id, quote=quote, verified_in_source=is_match
                )
            )
        elif doc_id and doc_id not in chunk_map and doc_id not in hallucinated_ids:
            hallucinated_ids.append(doc_id)

    if verified_evidence:
        quote_match_rate = round(matched_quotes / len(verified_evidence), 3)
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


# ---------- End-to-End Test ----------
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
    print(f"      Mode: {mode} | Retrieved: {len(chunks)} chunks")

    print("[2/2] Generating grounded explanation via Groq...")
    result = generate_explained_response(
        query=query,
        chunks=chunks,
        kg_triples=[],
        retrieval_mode=mode,
    )

    print("\n=== FINAL VERIFIED JSON OUTPUT ===")
    print(result.model_dump_json(indent=2))