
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

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the numbered context passages. "
     "Cite passage numbers like [1] or [2][3] after each claim. "
     "If the context does not contain the answer, reply exactly: "
     "'There is no sufficient data in the uploaded documents to answer this.'"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# ---------- session state ----------
st.session_state.setdefault("store", None)       # the single FAISS vector DB
st.session_state.setdefault("stats", None)       # files / pages / chunks
st.session_state.setdefault("last_answer", None)


def render_stages(placeholder, stages):
    icon = {"pending": "⏳ Pending", "running": "🔄 Running",
            "done": "✅ Done", "error": "❌ Failed"}
    placeholder.markdown("\n\n".join(f"{icon[s]} — {n}" for n, s in stages.items()))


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
            # 1. Load every PDF in the batch
            update(0, "running", 5)
            docs = load_all_pdfs(files)
            if not any(d.page_content.strip() for d in docs):
                raise ValueError("No extractable text found (scanned PDFs need OCR).")
            update(0, "done", 20)

            # 2. Split all pages
            update(1, "running", 25)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
            update(1, "done", 40)

            # 3. Embed in batches (progress moves 40 -> 80)
            update(2, "running", 40)
            emb = OpenAIEmbeddings(model="text-embedding-3-small")
            texts = [c.page_content for c in chunks]
            vectors, B = [], 64
            for i in range(0, len(texts), B):
                vectors.extend(emb.embed_documents(texts[i:i + B]))
                bar.progress(40 + int(40 * min(i + B, len(texts)) / len(texts)))
            update(2, "done", 80)

            # 4. One FAISS index for all documents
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
    build_index(uploads, chunk_size, chunk_overlap)

stats = st.session_state.stats
if stats:
    st.success(f"Indexing complete: **{stats['chunks']} chunks** indexed from "
               f"{stats['files']} file(s), {stats['pages']} page(s).")
    st.caption("Files: " + ", ".join(stats["names"]))
    st.toast(f"{stats['chunks']} chunks indexed", icon="✅")

# ---------- 2. Ask ----------
st.subheader("2️⃣ Ask a question")
with st.form("qa"):
    question = st.text_input("Your question")
    go = st.form_submit_button("🔍 Ask")

if go:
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
                st.session_state.last_answer = None
                st.toast("No sufficient data found.", icon="🚫")
                st.warning("There is no sufficient data in the uploaded documents "
                           "to answer this question.")
            else:
                context = "\n\n".join(
                    f"[{i}] (file: {d.metadata['file']}, page: {d.metadata['page']})\n{d.page_content}"
                    for i, (d, _) in enumerate(hits, 1))
                chain = PROMPT | ChatOpenAI(model=model, temperature=0) | StrOutputParser()
                answer = chain.invoke({"context": context, "question": question})
                st.session_state.last_answer = (question, answer, hits)

if st.session_state.last_answer:
    q, answer, hits = st.session_state.last_answer
    st.markdown("### 💬 Answer")
    st.write(answer)

    st.markdown("### 📌 Sources")
    for i, (d, score) in enumerate(hits, 1):
        label = f"[{i}] 📄 {d.metadata['file']} — page {d.metadata['page']}  (distance {score:.3f})"
        with st.expander(label):
            st.write(d.page_content)