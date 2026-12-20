import os, tempfile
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
for key in ("store", "stats", "last_answer", "pending_question", "fallback"):
    st.session_state.setdefault(key, None)


# ---------- helpers ----------
def render_stages(placeholder, stages):
    icon = {"pending": "⏳ Pending", "running": "🔄 Running",
            "done": "✅ Done", "error": "❌ Failed"}
    placeholder.markdown("\n\n".join(f"{icon[s]} — {n}" for n, s in stages.items()))


def get_llm(model, **kw):
    return ChatOpenAI(model=model, temperature=0, **kw)


def load_all_pdfs(files):
    """One Document per page; metadata: file name + 1-based page number."""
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


def answer_from_hits(question, hits, model):
    context = "\n\n".join(
        f"[{i}] (file: {d.metadata['file']}, page: {d.metadata['page']})\n{d.page_content}"
        for i, (d, _) in enumerate(hits, 1))
    chain = PROMPT | get_llm(model) | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


def show_sources(hits):
    st.markdown("### 📌 Sources")
    for i, (d, score) in enumerate(hits, 1):
        label = f"[{i}] 📄 {d.metadata['file']} — page {d.metadata['page']}  (distance {score:.3f})"
        with st.expander(label):
            st.write(d.page_content)


def merge_hits(hit_lists, k):
    """De-duplicate by (file, page, text start), keep best (lowest) distance."""
    best = {}
    for hits in hit_lists:
        for d, s in hits:
            key = (d.metadata["file"], d.metadata["page"], d.page_content[:80])
            if key not in best or s < best[key][1]:
                best[key] = (d, s)
    return sorted(best.values(), key=lambda x: x[1])[:k]


# ---------- fallback RAG strategies ----------
def multi_query_rag(question, store, model, k, relaxed):
    prompt = ChatPromptTemplate.from_template(
        "Rewrite the question below in 3 different ways that could match "
        "relevant passages in a document. Return one per line, no numbering.\n\n"
        "Question: {q}")
    variants = (prompt | get_llm(model) | StrOutputParser()).invoke({"q": question})
    queries = [question] + [v.strip() for v in variants.splitlines() if v.strip()][:3]
    lists = [[(d, s) for d, s in store.similarity_search_with_score(q, k=k) if s <= relaxed]
             for q in queries]
    hits = merge_hits(lists, k)
    if not hits:
        return {"answer": NO_DATA_MSG, "hits": [], "note": "Queries tried:\n- " + "\n- ".join(queries)}
    return {"answer": answer_from_hits(question, hits, model), "hits": hits,
            "note": "Queries tried:\n- " + "\n- ".join(queries)}


def hyde_rag(question, store, model, k, relaxed):
    prompt = ChatPromptTemplate.from_template(
        "Write a short, plausible passage (about 100 words) that would answer "
        "the question below, as it might appear in a document.\n\nQuestion: {q}")
    hypo = (prompt | get_llm(model) | StrOutputParser()).invoke({"q": question})
    vec = OpenAIEmbeddings(model="text-embedding-3-small").embed_query(hypo)
    hits = [(d, s) for d, s in store.similarity_search_with_score_by_vector(vec, k=k)
            if s <= relaxed]
    note = f"Hypothetical passage used for search:\n\n{hypo}"
    if not hits:
        return {"answer": NO_DATA_MSG, "hits": [], "note": note}
    return {"answer": answer_from_hits(question, hits, model), "hits": hits, "note": note}


def llm_knowledge(question, model):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question from your general knowledge. "
                   "Be concise and say if you are unsure."),
        ("human", "{q}")])
    return {"answer": (prompt | get_llm(model) | StrOutputParser()).invoke({"q": question}),
            "hits": [], "note": None}


def web_search_rag(question, model):
    llm = ChatOpenAI(model=model, temperature=0, use_responses_api=True)
    resp = llm.bind_tools([{"type": "web_search_preview"}]).invoke(question)
    text, links = "", []
    if isinstance(resp.content, str):
        text = resp.content
    else:
        for block in resp.content:
            if isinstance(block, dict) and block.get("type") == "text":
                text += block.get("text", "")
                for a in block.get("annotations", []) or []:
                    if a.get("url"):
                        links.append((a.get("title") or a["url"], a["url"]))
    note = "\n".join(f"- [{t}]({u})" for t, u in dict.fromkeys(links)) or None
    return {"answer": text or "No answer returned.", "hits": [], "note": note}


# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk size", 300, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)
    top_k = st.slider("Chunks retrieved (k)", 1, 12, 5)
    max_dist = st.slider("Max distance (lower = stricter)", 0.2, 2.0, 1.3, 0.05,
                         help="FAISS L2 distance. Chunks farther than this are ignored.")
    relaxed_dist = st.slider("Relaxed distance for fallback RAG", 0.2, 2.0, 1.5, 0.05,
                             help="Used by Multi-query and HyDE.")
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

# ---------- fallback options ----------
if st.session_state.pending_question:
    pq = st.session_state.pending_question
    st.toast("No sufficient data in your documents.", icon="🚫")
    st.warning(f"🚫 {NO_DATA_MSG}\n\nYour question: **{pq}**")
    st.markdown("#### Choose another RAG method to try:")

    c1, c2, c3, c4 = st.columns(4)
    choice = None
    if c1.button("🔁 Multi-query RAG", use_container_width=True,
                 help="LLM rewrites the question, searches your PDFs again."):
        choice = "multi"
    if c2.button("🧪 HyDE RAG", use_container_width=True,
                 help="LLM drafts a hypothetical answer; it is used to search your PDFs."):
        choice = "hyde"
    if c3.button("🧠 LLM knowledge", use_container_width=True,
                 help="OpenAI answers from its own knowledge. Not from your PDFs."):
        choice = "llm"
    if c4.button("🌐 Web search", use_container_width=True,
                 help="OpenAI web search tool. Not from your PDFs."):
        choice = "web"

    if choice:
        labels = {"multi": "Multi-query RAG", "hyde": "HyDE RAG",
                  "llm": "LLM knowledge", "web": "Web search"}
        try:
            with st.spinner(f"Running {labels[choice]}..."):
                store = st.session_state.store
                if choice == "multi":
                    res = multi_query_rag(pq, store, model, top_k, relaxed_dist)
                elif choice == "hyde":
                    res = hyde_rag(pq, store, model, top_k, relaxed_dist)
                elif choice == "llm":
                    res = llm_knowledge(pq, model)
                else:
                    res = web_search_rag(pq, model)
            res.update(method=labels[choice], question=pq, from_docs=choice in ("multi", "hyde"))
            st.session_state.fallback = res
        except Exception as e:
            st.error(f"{labels[choice]} failed: {e}")

# ---------- fallback result ----------
fb = st.session_state.fallback
if fb:
    st.markdown(f"### 💬 Answer via {fb['method']}")
    if fb["from_docs"]:
        st.caption("Retrieved from your uploaded PDFs.")
    else:
        st.caption("⚠️ This answer does NOT come from your uploaded PDFs.")
    st.write(fb["answer"])
    if fb["note"]:
        with st.expander("How this was retrieved"):
            st.markdown(fb["note"])
    if fb["hits"]:
        show_sources(fb["hits"])