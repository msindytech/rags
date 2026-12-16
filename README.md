# Local RAG from Scratch

A retrieval-augmented generation (RAG) chatbot that answers questions from your own documents. It runs **100% locally** with Ollama: no API keys, no cloud, no cost, and your documents never leave your machine.

I built the RAG pipeline **from scratch with NumPy** instead of a framework like LangChain, to understand exactly how retrieval works under the hood.

## Why this matters

Most companies can't send internal documents (handbooks, policies, specs) to a cloud AI. A local RAG system lets people ask questions in plain English and get answers grounded in their own documents, with privacy built in. When the answer isn't in the documents, the bot says "I don't know" instead of making something up.

## How it works

```
Markdown documents
      │  split into paragraph chunks
      ▼
Embeddings (nomic-embed-text via Ollama)
      │  stored as a NumPy matrix
      ▼
Your question → embedded → cosine similarity → top 3 matching chunks
      │
      ▼
LLM (qwen3:4b-instruct via Ollama) answers using only those chunks
```

1. **Chunk:** every `.md` file is split into paragraphs.
2. **Embed:** each chunk becomes a vector with the `nomic-embed-text` embedding model.
3. **Retrieve:** the question is embedded too, and cosine similarity finds the 3 most relevant chunks.
4. **Generate:** the chunks go to a local LLM with instructions to answer only from that context, or say "I don't know."

## Demo data

The sample document is the employee handbook for **Byte Bistro**, a fictional coffee shop and co-working cafe. It covers hours, employee discounts, Wi-Fi, shift swaps, equipment repairs and paid time off.

Questions to try:

- *What discount do employees get on food?*
- *How far in advance do I need to request a shift swap?*
- *Who do I call if the espresso machine breaks?*
- *What's the CEO's salary?* (not in the handbook, so it should answer "I don't know")

## Tech stack

Python · NumPy · Ollama · nomic-embed-text (embeddings) · Qwen3 4B Instruct (LLM) · uv

## Run it

1. Install [Ollama](https://ollama.com) and pull the two models:

   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3:4b-instruct
   ```

2. Clone the repo and run it with [uv](https://docs.astral.sh/uv/):

   ```bash
   git clone https://github.com/msindytech/rags.git
   cd rags
   uv sync
   uv run rag.py
   ```

3. Ask a question at the `Ask:` prompt. Press `Ctrl + C` to quit.

To use your own documents, add `.md` files to `src/rags/`.

## What I learned

- How embeddings turn text into vectors that capture meaning
- How cosine similarity ranks which chunks best match a question
- Why chunk size matters: paragraphs keep related facts together
- How a strict prompt ("answer only from the context, or say I don't know") reduces hallucinations

## What I'd add next

- Show which document and paragraph each answer came from
- An evaluation set of questions with known answers to measure accuracy
- Save embeddings to disk so documents aren't re-embedded on every run
- Support PDFs and a simple web interface

## About me

Systems engineer with 10+ years in engineering, now building applied AI tools in Python. [LinkedIn](https://www.linkedin.com/in/indiahuguely)
