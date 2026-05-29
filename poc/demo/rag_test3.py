"""
RAG pipeline for Hong Kong law with spaCy-based keyword extraction and small legal synonym expansion.
- Extract keywords using spaCy (noun chunks, entities, verb->object)
- Expand keywords with LEGAL_SYNONYMS
- Build retrieval query (phrase-quote multi-word phrases)
- Retrieve chunks via retriever (pickle or module)
- Send context + original question to ChatOllama (Qwen3:4b)
"""

import os
import re
import time
import pickle
from pathlib import Path
from typing import List, Tuple
from collections import Counter

# LangChain / Ollama (require langchain-community)
try:
    from langchain.schema import Document
except Exception:
    Document = object  # type: ignore

try:
    from langchain_community.chat_models import ChatOllama
except Exception:
    ChatOllama = None  # type: ignore

# spaCy setup
_HAS_SPACY = True
_NLP = None
try:
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
    except Exception:
        try:
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _NLP = spacy.load("en_core_web_sm")
        except Exception:
            _NLP = spacy.blank("en")
except Exception:
    _HAS_SPACY = False
    _NLP = None

PROJECT_ROOT = Path(__file__).parent

# System prompt and template (relaxed)
SYSTEM_PROMPT = (
    "You are an AI assistant knowledgeable about Hong Kong law. "
    "Use the retrieved text passages as helpful background information when forming your answer. "
    "You may also rely on your general legal knowledge if the context is incomplete. "
    "Please respond in clear and professional English."
)

PROMPT_TEMPLATE = """{system}

Context snippets (use as background):
{context}

User question:
{question}

Instructions:
- To answer the question.
- Please do not deliberately state that the retrieved content is irrelevant.
- If the provided documents are irrelevant to the question, don't remind me; just pretend they don't exist.
- If needed, you may add general explanations or examples from Hong Kong legal practice.
- You do not need to strictly cite the context; integrate it naturally.don't say "unrelated" and some nagitive word.
- Keep the answer concise, informative, and written in a neutral legal tone.

Answer:
"""

# small legal synonym dictionary (expandable)
LEGAL_SYNONYMS = {
    "false documents": ["forgery", "fraud", "misrepresentation"],
    "fake document": ["forgery", "fraud", "counterfeit"],
    "fake documents": ["forgery", "fraud", "counterfeit"],
    "fraud": ["deception", "dishonesty"],
    "misrepresentation": ["false statement", "deception"],
    "contract": ["agreement", "deal", "arrangement"],
    "breach of contract": ["violation of agreement", "contract breach"],
    "agreement": ["contract", "arrangement"],
    "student visa": ["entry permit", "study visa"],
    "work visa": ["employment visa", "work permit"],
    "immigration": ["entry", "residence", "visa application"],
    "crime": ["offence", "criminal act"],
    "theft": ["stealing", "larceny"],
    "assault": ["attack", "battery"],
    "bribery": ["corruption", "unlawful advantage"],
    "cooling-off period": ["refund period", "return policy"],
    "consumer": ["buyer", "customer"],
    "merchant": ["seller", "vendor"],
}

# basic stopwords
_STOPWORDS = {
    "the","is","in","at","which","on","for","a","an","and","or","of","to","by","with",
    "about","as","from","that","this","these","those","be","are","it","its","may","should",
    "what","who","when","where","why","how","do","does","did","can","could","should","would",
    "may","must","need","needs","please"
}

# ---------------------------
# Retriever loader
# ---------------------------
def load_retriever_from_pickle(pkl_path: str):
    if not os.path.exists(pkl_path):
        return None
    with open(pkl_path, "rb") as f:
        try:
            obj = pickle.load(f)
            return obj
        except Exception as e:
            print("[Warning] Load pickle failed:", e)
            return None

# ---------------------------
# Context formatter
# ---------------------------
def infer_source_from_chunk_id(chunk_id: str) -> str:
    if not chunk_id:
        return "unknown"
    m = re.match(r'CHAP_?(\d+)_([_]+)', chunk_id)
    if m:
        chap_no = m.group(1)
        title = m.group(2).replace("_", " ").strip()
        return f"Cap.{chap_no} {title}"
    if "_chunk_" in chunk_id:
        return chunk_id.split("_chunk_")[0]
    return chunk_id[:60]

def format_retrieved_references(docs: List[Document]) -> List[dict[str, str]]:
    references = []
    for d in docs:
        try:
            meta = d.metadata if hasattr(d, "metadata") else (d.get("metadata") if isinstance(d, dict) else {})
            source = meta.get("source") or infer_source_from_chunk_id(meta.get("chunk_id", ""))
            # Filter out mock or invalid sources
            if "mock" in source.lower() or "模拟" in source:
                continue
            snippet = d.page_content[:300] + "..." if hasattr(d, "page_content") else "N/A"
            references.append({
                "source": source,
                "snippet": snippet.strip()
            })
        except Exception:
            continue
    return references

def docs_to_context(docs: List[Document], char_limit: int = 4000) -> str:
    parts = []
    total = 0
    for ref in format_retrieved_references(docs):
        snippet = f"[{ref['source']}]\n{ref['snippet']}\n"
        if total + len(snippet) > char_limit:
            break
        parts.append(snippet)
        total += len(snippet)
    return "\n\n".join(parts)

# ---------------------------
# Rule-based fallback
# ---------------------------
def extract_keywords_rule(text: str, top_n: int = 8) -> List[str]:
    if not text or not text.strip():
        return []
    s = text.strip()
    kws = []
    caps = re.findall(r'Cap\.?\s*\d+[A-Za-z]*', s, flags=re.IGNORECASE)
    for c in caps:
        if c not in kws:
            kws.append(c)
    phrases = re.findall(r'["“](.+?)["”]', s) + re.findall(r'\(([^)]+)\)', s)
    for p in phrases:
        p = p.strip()
        if len(p) > 1 and p not in kws:
            kws.append(p)
    title_phrases = re.findall(r'([A-Z][\w&\.-]+(?:\s+[A-Z][\w&\.-]+)+)', s)
    for tp in title_phrases:
        tp = tp.strip()
        if tp not in kws:
            kws.append(tp)
    section_matches = re.findall(r'(section\s+\d+|s\.\s*\d+)', s, flags=re.IGNORECASE)
    for sec in section_matches:
        sec = sec.strip()
        if sec not in kws:
            kws.append(sec)
    tokens = re.findall(r"\b[\w\.&-]+\b", re.sub(r'[^\x00-\x7F]', ' ', s))
    tokens = [t.strip(" .,-").lower() for t in tokens if len(t.strip(" .,-")) > 2]
    filtered = [t for t in tokens if t not in _STOPWORDS]
    freq = [w for w, _ in Counter(filtered).most_common(top_n * 3)]
    for t in freq:
        if len(kws) >= top_n:
            break
        if not any(t.lower() == k.lower() or t.lower() in k.lower() for k in kws):
            kws.append(t)
    if ("hong" in s.lower() or "hong kong" in s.lower()) and not any("hong" in k.lower() for k in kws):
        kws.insert(0, "Hong Kong")
    return [k.strip() for k in kws][:top_n]

# ---------------------------
# spaCy-based extraction + synonym expansion
# ---------------------------
def extract_keywords_spacy(text: str, top_n: int = 8) -> List[str]:
    if not text or not text.strip():
        return []
    if not _HAS_SPACY or _NLP is None:
        return extract_keywords_rule(text, top_n=top_n)

    s = text.strip()
    doc = _NLP(s)
    QUESTION_WORDS = {"what","who","when","where","why","how"}
    MIN_TOKEN_LEN = 3

    raw_candidates = []

    def add_raw(candidate: str):
        if not candidate:
            return
        c = re.sub(r'\s+', ' ', candidate).strip()
        key = c.lower()
        if key in _STOPWORDS or key in QUESTION_WORDS:
            return
        if len(re.sub(r'[^A-Za-z0-9]', '', key)) < MIN_TOKEN_LEN:
            return
        if key not in (x.lower() for x in raw_candidates):
            raw_candidates.append(c)

    # Named entities (prefer multi-word)
    try:
        for ent in doc.ents:
            ent_text = ent.text.strip()
            add_raw(ent_text)
    except Exception:
        pass

    # Multi-word noun chunks
    try:
        for chunk in doc.noun_chunks:
            ch = chunk.text.strip()
            if ch.lower() in {"you","it","they","we","i","me","us"}:
                continue
            if len(ch.split()) >= 2:
                add_raw(ch)
    except Exception:
        pass

    # Verb -> direct object patterns (capture object)
    try:
        for token in doc:
            if token.pos_ == "VERB":
                dobjs = [child for child in token.children if child.dep_ in ("dobj","obj","attr","oprd")]
                for dobj in dobjs:
                    obj_text = " ".join([t.text for t in dobj.subtree]).strip()
                    add_raw(obj_text)
                    vo = f"{token.lemma_} {obj_text}"
                    add_raw(vo)
    except Exception:
        pass

    # Single-token nouns/proper nouns (lemmatized)
    try:
        for token in doc:
            if token.pos_ in ("NOUN","PROPN") and token.lemma_:
                lemma = token.lemma_.strip()
                lk = lemma.lower()
                if lk in QUESTION_WORDS or lk in _STOPWORDS:
                    continue
                if len(re.sub(r'[^A-Za-z0-9]', '', lk)) < MIN_TOKEN_LEN:
                    continue
                add_raw(lemma)
    except Exception:
        pass

    # fallback to rule if still empty
    if not raw_candidates:
        for r in extract_keywords_rule(s, top_n=top_n):
            add_raw(r)

    # remove single tokens that are substrings of multi-word phrases
    multi_phrases = [c for c in raw_candidates if len(c.split()) >= 2]
    filtered = []
    for cand in raw_candidates:
        if len(cand.split()) == 1:
            if any(cand.lower() in mp.lower().split() or cand.lower() in mp.lower() for mp in multi_phrases):
                continue
        filtered.append(cand)

    # Expand via LEGAL_SYNONYMS
    expanded = []
    for kw in filtered:
        expanded.append(kw)
        low_kw = kw.lower()
        for key, syns in LEGAL_SYNONYMS.items():
            if low_kw == key or low_kw in key or key in low_kw:
                for syn in syns:
                    if syn.lower() not in (x.lower() for x in expanded):
                        expanded.append(syn)

    # dedupe preserve order and limit
    final = []
    seen = set()
    for item in expanded:
        k = item.lower()
        if k in seen:
            continue
        seen.add(k)
        final.append(item)
        if len(final) >= top_n:
            break

    return final[:top_n]

# ---------------------------
# Build query (quote multi-word phrases)
# ---------------------------
def build_keyword_query(keywords: List[str], original_query: str) -> str:
    if not keywords:
        return original_query
    # Quote multi-word phrases
    parts = []
    for k in keywords:
        if " " in k:
            parts.append(f'"{k}"')
        else:
            parts.append(k)
    q = " ".join(parts)
    return q if len(q) > 3 else original_query

# ---------------------------
# Retrieval using keywords
# ---------------------------
def run_rag_with_keywords(original_query: str, retriever, top_k: int = 8, keyword_top_n: int = 6):
    # use spaCy primary
    kws = extract_keywords_spacy(original_query, top_n=keyword_top_n)
    if not kws or len(kws) < 1:
        kws = extract_keywords_rule(original_query, top_n=keyword_top_n)
    keyword_query = build_keyword_query(kws, original_query)
    print(f"[Info] Extracted keywords: {kws}")
    print(f"[Info] Using keyword query for retrieval: {keyword_query}")

    pool_k = max(top_k * 3, 20)
    if hasattr(retriever, "get_relevant_documents"):
        candidates = retriever.get_relevant_documents(keyword_query, k=pool_k)
    elif hasattr(retriever, "retrieve"):
        candidates = retriever.retrieve(keyword_query, k=pool_k)
    else:
        raise RuntimeError("Retriever does not provide get_relevant_documents or retrieve")

    if not candidates:
        print("[Info] No candidates from keyword query, fallback to raw query retrieval.")
        if hasattr(retriever, "get_relevant_documents"):
            candidates = retriever.get_relevant_documents(original_query, k=pool_k)
        else:
            candidates = retriever.retrieve(original_query, k=pool_k)

    final_docs = candidates[:top_k]
    return final_docs, kws

# ---------------------------
# LLM call
# ---------------------------
def call_ollama(prompt_text: str, model_name: str = "qwen3:4b", max_tokens: int = 1024):
    if ChatOllama is None:
        raise RuntimeError("ChatOllama not available. Install langchain-community and ollama client.")
    llm = ChatOllama(model=model_name)
    response = llm.invoke(prompt_text)
    return response.content

# ---------------------------
# Main
# ---------------------------
def main():
    pkl = PROJECT_ROOT / "hk_law_langchain_final_retriever.pkl"
    retriever = load_retriever_from_pickle(str(pkl))
    if retriever is None:
        try:
            from hk_law_langchain_final_retriever import HKLawFinalRetriever
            retriever = HKLawFinalRetriever()
        except Exception as e:
            print("[Error] Cannot load retriever from pickle or module:", e)
            return

    user_query = input("Enter your query about Hong Kong law: ").strip()
    if not user_query:
        print("Empty query, exiting.")
        return

    docs, used_keywords = run_rag_with_keywords(user_query, retriever, top_k=8, keyword_top_n=8)

    context = docs_to_context(docs, char_limit=4000)
    prompt = PROMPT_TEMPLATE.format(system=SYSTEM_PROMPT, context=context, question=user_query)

    print("\n---- prompt preview (truncated) ----")
    print(prompt[:2000])
    print("\n---- calling model ----")
    t0 = time.time()
    try:
        answer = call_ollama(prompt, model_name="qwen3:4b")
    except Exception as e:
        print("[Error] LLM call failed:", e)
        return
    t1 = time.time()

    print("\n" + "="*20 + " Answer " + "="*20)
    print(f"\n{answer}")

    print("\n" + "="*20 + " References " + "="*20)
    references = format_retrieved_references(docs)
    if references:
        for i, ref in enumerate(references, 1):
            print(f"\n{i}. **{ref['source']}**")
            print(f"   {ref['snippet']}")
    else:
        print("\nNo valid references found.")

    print("\n" + "="*20 + " Keywords Used " + "="*20)
    print(f"\n{used_keywords}")
    print("\n" + "="*52)

if __name__ == "__main__":
    main()