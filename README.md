# Chat With Your Documents – RAG Application

**Codomax Digital Solutions | Module 04: RAG, Embeddings & Vector Databases**

## Overview
Upload a text-based PDF and ask questions. The app extracts text, splits it into chunks, creates Gemini embeddings, retrieves the most similar chunks using cosine similarity, and asks Gemini to answer using the retrieved context.

## Concepts demonstrated
- Retrieval-Augmented Generation (RAG)
- Text chunking with overlap
- Embeddings and semantic similarity
- Vector retrieval using cosine similarity
- Grounded LLM answers using retrieved context

## Features
- PDF upload and text extraction
- Gemini embeddings (`gemini-embedding-001`)
- Top-3 relevant chunk retrieval
- Gemini answer generation
- Retrieved chunk inspection

## Run locally
1. Install Python 3.10+.
2. `pip install -r requirements.txt`
3. Set `GOOGLE_API_KEY` as an environment variable.
4. `streamlit run app.py`
5. Upload a text-based PDF and click **Process document and create embeddings**.

Get an API key: https://aistudio.google.com/app/apikey

## Security
Never commit API keys or Streamlit secrets to GitHub. Use environment variables or Streamlit Secrets.

## Limitations
This beginner demo stores vectors in Streamlit session memory rather than a persistent production vector database. Scanned PDFs need OCR and are not supported.
