import os, re, tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Multi-PDF RAG (FAISS)", layout="wide")
st.title("📚 Ask questions across many PDFs")

# ---------- API key from environment variable only ----------
if not os.environ.get("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY environment variable is not set. "
             "Set it in your shell and restart the app.")
    st.stop()

NO_DATA_MSG = "There is no sufficient data in the uploaded documents to answer this."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the numbered context passages. "
     "Cite passage numbers like [1] or [2][3] after each claim. "
     f"If the context does not contain the answer, reply exactly: '{NO_DATA_MSG}'"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# ---------- session state ----------
for key in ("store", "stats", "chunks", "last_answer", "pending_question", "fallback"):
    st.session_state.setdefault(key, None)


# ---------- basic helpers ----------
def render_stages(placeholder, stages):
    icon = {"pending": "⏳ Pending", "running": "🔄 Running",
            "done": "✅ Done", "error": "❌ Failed"}
    placeholder.markdown("\n\n".join(f"{icon[s]} — {n}" for n, s in stages.items()))


def get_llm(model, **kw):
    return ChatOpenAI(model=model, temperature=0, **kw)


def ask_llm(text, model):
    return get_llm(model).invoke(text).content.strip()


def load_all_pdfs(files):
    docs = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.getvalue())
            path = tmp.name
        try:
            for page in PyPDFLoader(path).load():
                page.metadata = {"file": f.name,
                                 "page": int(page.metadata.get("page", 0)) + 1}
                docs.append(page)
        finally:
            os.remove(path)
    return docs


def build_index(files, chunk_size, chunk_overlap):
    names = ["1. Documents uploaded", "2. Text splitter",
             "3. Embeddings", "4. Stored in vector DB (FAISS)"]
    stages = {n: "pending" for n in names}

    with st.status(f"Building index from {len(files)} PDF(s)...", expanded=True) as status:
        view, bar = st.empty(), st.progress(0)

        def update(i, state, pct):
            stages[names[i]] = state
            render_stages(view, stages)
            bar.progress(pct)

        try:
            update(0, "running", 5)
            docs = load_all_pdfs(files)
            if not any(d.page_content.strip() for d in docs):
                raise ValueError("No extractable text found (scanned PDFs need OCR).")
            update(0, "done", 20)

            update(1, "running", 25)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
            update(1, "done", 40)

            update(2, "running", 40)
            emb = OpenAIEmbeddings(model="text-embedding-3-small")
            texts = [c.page_content for c in chunks]
            vectors, B = [], 64
            for i in range(0, len(texts), B):
                vectors.extend(emb.embed_documents(texts[i:i + B]))
                bar.progress(40 + int(40 * min(i + B, len(texts)) / len(texts)))
            update(2, "done", 80)

            update(3, "running", 85)
            store = FAISS.from_embeddings(
                list(zip(texts, vectors)), emb, metadatas=[c.metadata for c in chunks])
            update(3, "done", 100)

            st.session_state.store = store
            st.session_state.chunks = chunks          # needed for BM25
            st.session_state.stats = {
                "files": len(files), "pages": len(docs),
                "chunks": store.index.ntotal,
                "names": sorted({f.name for f in files}),
            }
            status.update(label="✅ Index built", state="complete", expanded=False)
        except Exception as e:
            for n in names:
                if stages[n] in ("running", "pending"):
                    stages[n] = "error"
                    break
            render_stages(view, stages)
            status.update(label=f"❌ Build failed: {e}", state="error")
            st.error(str(e))


def format_context(hits):
    return "\n\n".join(
        f"[{i}] (file: {d.metadata['file']}, page: {d.metadata['page']})\n{d.page_content}"
        for i, (d, _) in enumerate(hits, 1))


def answer_from_hits(question, hits, model):
    chain = PROMPT | get_llm(model) | StrOutputParser()
    return chain.invoke({"context": format_context(hits), "question": question})


def show_sources(hits, label="distance"):
    st.markdown("### 📌 Sources")
    for i, (d, score) in enumerate(hits, 1):
        extra = f"  ({label} {score:.3f})" if score is not None else ""
        with st.expander(f"[{i}] 📄 {d.metadata['file']} — page {d.metadata['page']}{extra}"):
            st.write(d.page_content)


# ---------- shared LLM building blocks ----------
def llm_knowledge_answer(question, model):
    return ask_llm("Answer the question from your general knowledge. Be concise and "
                   f"say if you are unsure.\n\nQuestion: {question}", model)


def web_or_llm(question, model):
    """Try OpenAI web search; fall back to plain LLM knowledge."""
    try:
        llm = ChatOpenAI(model=model, temperature=0, use_responses_api=True)
        resp = llm.bind_tools([{"type": "web_search_preview"}]).invoke(question)
        if isinstance(resp.content, str):
            text = resp.content
        else:
            text = "".join(b.get("text", "") for b in resp.content
                           if isinstance(b, dict) and b.get("type") == "text")
        if text.strip():
            return text.strip(), "OpenAI web search"
    except Exception:
        pass
    return llm_knowledge_answer(question, model), "OpenAI general knowledge"


def select_relevant(question, hits, model):
    """LLM grader: returns indices (0-based) of chunks relevant to the question."""
    if not hits:
        return []
    listing = "\n\n".join(f"[{i}] {d.page_content[:700]}" for i, (d, _) in enumerate(hits, 1))
    out = ask_llm(
        "You grade retrieved passages. Question: " + question +
        "\n\nPassages:\n" + listing +
        "\n\nList the numbers of passages that actually help answer the question, "
        "comma-separated. If none, reply NONE.", model)
    if out.upper().startswith("NONE"):
        return []
    nums = {int(n) - 1 for n in re.findall(r"\d+", out)}
    return [i for i in sorted(nums) if 0 <= i < len(hits)]


def finish(question, hits, model, log, label="distance"):
    """Answer from chunks; if the PDFs can't support it, use OpenAI knowledge."""
    if hits:
        ans = answer_from_hits(question, hits, model)
        if not ans.strip().startswith("There is no sufficient data"):
            return {"answer": ans, "hits": hits, "from_docs": True,
                    "log": log, "label": label}
        log.append("Retrieved chunks could not support an answer → using OpenAI knowledge.")
    else:
        log.append("No usable chunks → using OpenAI knowledge.")
    return {"answer": llm_knowledge_answer(question, model), "hits": [],
            "from_docs": False, "log": log, "label": label}


def gen_queries(question, model, n=3):
    out = ask_llm(f"Rewrite the question in {n} different ways that could match relevant "
                  f"passages in a document. One per line, no numbering.\n\nQuestion: {question}",
                  model)
    return [q.strip("-• ").strip() for q in out.splitlines() if q.strip()][:n]


# ---------- 4 RAG strategies ----------
def self_rag(question, store, model, k):
    log = []
    decision = ask_llm("Does answering this question benefit from retrieving passages from "
                       "a document collection? Reply RETRIEVE or NO_RETRIEVE only.\n\n"
                       f"Question: {question}", model)
    log.append(f"Reflection 1 – retrieval needed? → {decision}")
    if "NO_RETRIEVE" in decision.upper():
        return {"answer": llm_knowledge_answer(question, model), "hits": [],
                "from_docs": False, "log": log, "label": "distance"}

    hits = store.similarity_search_with_score(question, k=k)
    keep = select_relevant(question, hits, model)
    log.append(f"Reflection 2 – relevant chunks: {len(keep)} of {len(hits)}")
    hits = [hits[i] for i in keep]
    if not hits:
        return finish(question, [], model, log)

    ans = answer_from_hits(question, hits, model)
    verdict = ask_llm("Is the ANSWER fully supported by the CONTEXT? Reply SUPPORTED or "
                      f"NOT_SUPPORTED only.\n\nCONTEXT:\n{format_context(hits)}\n\nANSWER:\n{ans}",
                      model)
    log.append(f"Reflection 3 – answer supported by context? → {verdict}")
    if "NOT_SUPPORTED" in verdict.upper() or ans.strip().startswith("There is no sufficient data"):
        log.append("Critique failed → using OpenAI knowledge.")
        return {"answer": llm_knowledge_answer(question, model), "hits": [],
                "from_docs": False, "log": log, "label": "distance"}
    return {"answer": ans, "hits": hits, "from_docs": True, "log": log, "label": "distance"}


def corrective_rag(question, store, model, k):
    log = []
    hits = store.similarity_search_with_score(question, k=k)
    keep = select_relevant(question, hits, model)
    good = [hits[i] for i in keep]
    ratio = len(good) / len(hits) if hits else 0
    log.append(f"Grader: {len(good)} of {len(hits)} chunks relevant (ratio {ratio:.2f})")

    if ratio >= 0.5:
        log.append("Verdict: CORRECT → answering from your PDFs.")
        return finish(question, good, model, log)

    if ratio > 0:
        log.append("Verdict: AMBIGUOUS → combining relevant chunks with external knowledge.")
        ext, src = web_or_llm(question, model)
        log.append(f"External source: {src}")
        ans = ask_llm(
            "Write a final answer to the question using the document passages AND the "
            "external notes. Cite passages as [n]. Mark anything that comes from the "
            f"external notes as '(external)'.\n\nQuestion: {question}\n\n"
            f"PASSAGES:\n{format_context(good)}\n\nEXTERNAL NOTES:\n{ext}", model)
        return {"answer": ans, "hits": good, "from_docs": True,
                "log": log, "label": "distance", "mixed": True}

    log.append("Verdict: INCORRECT → discarding retrieval, using external knowledge.")
    rewritten = ask_llm(f"Rewrite this as a clear standalone search query: {question}", model)
    log.append(f"Rewritten query: {rewritten}")
    ext, src = web_or_llm(rewritten, model)
    log.append(f"External source: {src}")
    return {"answer": ext, "hits": [], "from_docs": False, "log": log, "label": "distance"}


def fusion_rag(question, store, model, k, rrf_k=60):
    log = []
    queries = [question] + gen_queries(question, model)
    log.append("Queries: " + " | ".join(queries))
    scores, docs = {}, {}
    for q in queries:
        for rank, (d, _) in enumerate(store.similarity_search_with_score(q, k=k * 2), 1):
            key = (d.metadata["file"], d.metadata["page"], d.page_content[:80])
            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)
            docs[key] = d
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    hits = [(docs[key], scores[key]) for key in top]
    log.append(f"Reciprocal Rank Fusion merged {len(scores)} unique chunks → top {len(hits)}")
    return finish(question, hits, model, log, label="RRF score")


def bm25_rerank_rag(question, store, chunks, model, k):
    from rank_bm25 import BM25Okapi
    log = []
    tok = lambda t: re.findall(r"\w+", t.lower())
    bm25 = BM25Okapi([tok(c.page_content) for c in chunks])
    bscores = bm25.get_scores(tok(question))
    top_idx = sorted(range(len(chunks)), key=lambda i: bscores[i], reverse=True)[:k * 2]
    cand = {}
    for i in top_idx:
        if bscores[i] > 0:
            c = chunks[i]
            cand[(c.metadata["file"], c.metadata["page"], c.page_content[:80])] = c
    n_bm = len(cand)
    for d, _ in store.similarity_search_with_score(question, k=k * 2):
        cand.setdefault((d.metadata["file"], d.metadata["page"], d.page_content[:80]), d)
    pool = list(cand.values())
    log.append(f"BM25 candidates: {n_bm}; after adding FAISS candidates: {len(pool)}")

    listing = "\n\n".join(f"[{i}] {d.page_content[:600]}" for i, d in enumerate(pool, 1))
    out = ask_llm(
        f"Question: {question}\n\nScore each passage 0-10 for how well it answers the "
        "question. Reply one line per passage in the form 'number: score'.\n\n" + listing,
        model)
    rel = {}
    for n, s in re.findall(r"(\d+)\s*:\s*(\d+(?:\.\d+)?)", out):
        rel[int(n) - 1] = float(s)
    ranked = sorted(((pool[i], rel.get(i, 0.0)) for i in range(len(pool))),
                    key=lambda x: x[1], reverse=True)
    hits = [(d, s) for d, s in ranked if s >= 4][:k]
    log.append(f"LLM rerank kept {len(hits)} chunk(s) scoring ≥ 4/10")
    return finish(question, hits, model, log, label="relevance /10")


# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk size", 300, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)
    top_k = st.slider("Chunks retrieved (k)", 1, 12, 5)
    max_dist = st.slider("Max distance (lower = stricter)", 0.2, 2.0, 1.3, 0.05,
                         help="FAISS L2 distance. Chunks farther than this are ignored.")
    model = st.selectbox("Chat model", ["gpt-4o-mini", "gpt-4o"])

# ---------- 1. Upload + build ----------
st.subheader("1️⃣ Upload PDFs (select several at once)")
uploads = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)

if st.button("🚀 Build index", type="primary", disabled=not uploads):
    st.session_state.last_answer = None
    st.session_state.pending_question = None
    st.session_state.fallback = None
    build_index(uploads, chunk_size, chunk_overlap)

stats = st.session_state.stats
if stats:
    st.success(f"Indexing complete: **{stats['chunks']} chunks** indexed from "
               f"{stats['files']} file(s), {stats['pages']} page(s).")
    st.caption("Files: " + ", ".join(stats["names"]))

# ---------- 2. Ask ----------
st.subheader("2️⃣ Ask a question")
with st.form("qa"):
    question = st.text_input("Your question")
    go = st.form_submit_button("🔍 Ask")

if go:
    st.session_state.last_answer = None
    st.session_state.pending_question = None
    st.session_state.fallback = None

    if not question.strip():
        st.toast("Please type a question first.", icon="⚠️")
        st.warning("No question entered.")
    elif st.session_state.store is None:
        st.toast("No documents indexed.", icon="⚠️")
        st.warning("There is no data yet. Upload PDFs and click 'Build index' first.")
    else:
        with st.spinner("Retrieving across all documents..."):
            hits = st.session_state.store.similarity_search_with_score(question, k=top_k)
            hits = [(d, s) for d, s in hits if s <= max_dist]
            if not hits:
                st.session_state.pending_question = question
            else:
                answer = answer_from_hits(question, hits, model)
                if answer.strip().startswith("There is no sufficient data"):
                    st.session_state.pending_question = question
                else:
                    st.session_state.last_answer = (question, answer, hits)

# ---------- normal answer ----------
if st.session_state.last_answer:
    q, answer, hits = st.session_state.last_answer
    st.markdown("### 💬 Answer (from your documents)")
    st.write(answer)
    show_sources(hits)

# ---------- RAG option buttons ----------
if st.session_state.pending_question:
    pq = st.session_state.pending_question
    st.toast("No sufficient data in your documents.", icon="🚫")
    st.warning(f"🚫 {NO_DATA_MSG}\n\nYour question: **{pq}**")
    st.markdown("#### Choose a RAG method to fetch the answer with OpenAI:")

    c1, c2, c3, c4 = st.columns(4)
    choice = None
    if c1.button("🪞 Self RAG", use_container_width=True,
                 help="LLM decides whether to retrieve, grades chunks, and critiques its own answer."):
        choice = "self"
    if c2.button("🛠️ Corrective RAG", use_container_width=True,
                 help="LLM grades retrieval; weak results are corrected with external knowledge."):
        choice = "crag"
    if c3.button("🔀 Fusion RAG", use_container_width=True,
                 help="Multiple LLM-written queries merged with Reciprocal Rank Fusion."):
        choice = "fusion"
    if c4.button("📊 BM25 + Rerank RAG", use_container_width=True,
                 help="Keyword + vector candidates, reranked by the LLM."):
        choice = "bm25"

    if choice:
        names = {"self": "Self RAG", "crag": "Corrective RAG",
                 "fusion": "Fusion RAG", "bm25": "BM25 + Rerank RAG"}
        try:
            with st.spinner(f"Running {names[choice]} with OpenAI..."):
                store = st.session_state.store
                if choice == "self":
                    res = self_rag(pq, store, model, top_k)
                elif choice == "crag":
                    res = corrective_rag(pq, store, model, top_k)
                elif choice == "fusion":
                    res = fusion_rag(pq, store, model, top_k)
                else:
                    res = bm25_rerank_rag(pq, store, st.session_state.chunks, model, top_k)
            res["method"] = names[choice]
            st.session_state.fallback = res
        except ImportError:
            st.error("BM25 needs the 'rank-bm25' package:  pip install rank-bm25")
        except Exception as e:
            st.error(f"{names[choice]} failed: {e}")

# ---------- RAG result ----------
fb = st.session_state.fallback
if fb:
    st.markdown(f"### 💬 Answer via {fb['method']}")
    if fb.get("mixed"):
        st.caption("Mix of your PDFs and external knowledge (external parts are marked).")
    elif fb["from_docs"]:
        st.caption("Based on your uploaded PDFs.")
    else:
        st.caption("⚠️ This answer comes from OpenAI, NOT from your uploaded PDFs.")
    st.write(fb["answer"])
    with st.expander("🔎 Step-by-step log"):
        for line in fb["log"]:
            st.write("• " + line)
    if fb["hits"]:
        show_sources(fb["hits"], fb["label"])