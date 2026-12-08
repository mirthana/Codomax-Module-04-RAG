import os, io
import streamlit as st
import numpy as np
from pypdf import PdfReader
from google import genai

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")
st.title("📄 Chat With Your Documents")
st.caption("Codomax Digital Solutions | Module 04: RAG, Embeddings & Vector Databases")

api_key = st.secrets.get("GOOGLE_API_KEY", None) if hasattr(st, "secrets") else None
api_key = api_key or os.getenv("GOOGLE_API_KEY")

with st.sidebar:
    st.header("Settings")
    st.write("Upload a PDF and ask questions about its content.")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []

def split_text(text, chunk_size=900, overlap=150):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        part = " ".join(words[start:start + chunk_size])
        if part.strip(): chunks.append(part)
        start += chunk_size - overlap
    return chunks

@st.cache_data(show_spinner=False)
def read_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded:
    try:
        text = read_pdf(uploaded.getvalue())
        chunks = split_text(text)
        st.success(f"PDF processed: {len(chunks)} text chunks created.")
        if not text.strip():
            st.warning("No selectable text found. Try a text-based PDF, not a scanned image.")
        elif not api_key:
            st.warning("Add GOOGLE_API_KEY in Streamlit app Settings → Secrets.")
        else:
            client = genai.Client(api_key=api_key)
            if st.button("Process document and create embeddings", type="primary"):
                vectors, progress = [], st.progress(0)
                for i, chunk in enumerate(chunks):
                    result = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=chunk,
                        config={"output_dimensionality": 768},
                    )
                    vectors.append(result.embeddings[0].values)
                    progress.progress((i + 1) / len(chunks))
                st.session_state.doc_chunks = chunks
                st.session_state.doc_vectors = np.array(vectors, dtype=np.float32)
                st.session_state.doc_name = uploaded.name
                st.session_state.history = []
                st.success("Embeddings created. Your document is ready!")
    except Exception as e:
        st.error(f"Could not process this PDF: {e}")

if "doc_vectors" in st.session_state and api_key:
    client = genai.Client(api_key=api_key)
    st.info(f"Current document: {st.session_state.get('doc_name', 'PDF')}")
    for item in st.session_state.history:
        with st.chat_message(item["role"]): st.markdown(item["content"])
    question = st.chat_input("Ask a question about your PDF...")
    if question:
        st.session_state.history.append({"role":"user","content":question})
        with st.chat_message("user"): st.markdown(question)
        try:
            q = client.models.embed_content(model="gemini-embedding-001", contents=question,
                config={"output_dimensionality":768})
            qv = np.array(q.embeddings[0].values,dtype=np.float32)
            dv = st.session_state.doc_vectors
            scores = (dv @ qv) / (np.linalg.norm(dv,axis=1)*np.linalg.norm(qv)+1e-10)
            ids = np.argsort(scores)[-3:][::-1]
            context = "\n\n".join(st.session_state.doc_chunks[i] for i in ids)
            prompt = f"""Answer using only the document context. If the answer is absent, say the document does not contain enough information. Do not invent facts.
DOCUMENT CONTEXT:
{context}
QUESTION:
{question}"""
            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant content and generating an answer..."):
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite", contents=prompt,
                        config={"max_output_tokens":700})
                    answer = response.text or "No answer was generated."
                    st.markdown(answer)
                    st.session_state.history.append({"role":"assistant","content":answer})
                    with st.expander("Retrieved document chunks"):
                        for i in ids:
                            st.write(f"Similarity: {scores[i]:.3f}")
                            st.write(st.session_state.doc_chunks[i])
        except Exception as e:
            st.error(f"Request failed: {e}")
else:
    st.markdown("### How it works")
    st.markdown("1. Upload a PDF\n2. Split text into chunks\n3. Create embeddings\n4. Retrieve similar chunks using cosine similarity\n5. Generate an answer grounded in retrieved context")
