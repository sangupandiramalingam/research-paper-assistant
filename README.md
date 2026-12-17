# LLM-Powered Research Paper Assistant

I wanted to see whether a small local model could answer questions about two papers and point me to the right PDF page. The Streamlit app supports questions, comparisons and short summaries. Open **Retrieved snippets** to check what the model saw.

## Setup

Use Python 3.11 and [Ollama](https://ollama.com/download). The following PowerShell commands assume Python and Ollama are on PATH and Ollama is running. On macOS or Linux activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
ollama pull llama3.2:3b
python -m streamlit run app.py --server.address localhost
```

If Ollama is offline, start it with `ollama serve` in another terminal. The first indexing run downloads the MiniLM embedding model from Hugging Face. No API key is required. Allow time for model downloads and CPU inference.

Upload a text PDF, click **Process papers** and ask a question. Uploads stay in `papers/` on disk. Existing files are protected against replacement through the uploader. To reindex, clear the upload selection and click **Process papers**. Run locally with trusted documents only. Sessions share the PDF folder.

## Design choices

LangChain loads one page at a time into the document list. A recursive splitter makes 800-character chunks with 100 characters of overlap. Each chunk retains the filename and one-based PDF page. Hugging Face MiniLM creates normalized embeddings on CPU. FAISS finds the closest chunks, four by default. Comparisons retrieve separately for each paper so both appear in the prompt.

The index lives in session memory. Within a session SHA-256 identifies unchanged files. A restart costs another indexing pass and avoids loading serialized Python objects from disk. Check warnings after a failed replacement because the previous version can remain in memory.

Llama 3.2 generates an answer from the excerpts. The app checks citation labels against retrieved pages and retries once when no label matches. A valid label can still accompany a false claim. Summaries cover excerpts and scanned PDFs need separate OCR.

## Reproduce the evaluation

Place only these two PDFs in `papers/` using the exact names below. The files are excluded from Git. Other editions can change page numbers.

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) as `attention.pdf`
- [BERT](https://aclanthology.org/N19-1423.pdf) as `bert.pdf`

```sh
python -m unittest -v
python evaluate.py --retrieval-only
python evaluate.py
```

The first command uses simulated PDF loading and embeddings. The second runs real retrieval without Ollama. The third generates answers and overwrites `results.csv` as it goes. Generation errors count as zero and trigger a nonzero exit at the end.

## Local checks

Python 3.11.9 passed the dependency check, three unit tests and a Streamlit startup smoke test. The tests exercise incremental indexing and filtering, empty selection and an unknown citation. The two PDFs produced **163 chunks**. The expected paper and page appeared in the top four chunks for **7 of 12 questions** (58.3%). Questions 1, 6, 7, 8 and 12 missed. An answer can appear on other pages too.

The recovered version completed all 12 prompts locally with zero execution failures, mean citation relevance of 0.750 and mean answer similarity of 0.479. The publication copy was retested for retrieval only on these questions. Question 5 shows a generation error. Even with the expected page retrieved, the model answered 12 attention heads where the reference says eight. Citation relevance counts the share of matched chunks from the expected paper. Answer similarity averages keyword coverage and nonnegative embedding cosine similarity. Neither checks factual correctness.

## Project history

Recovered from an existing local Streamlit project. AI assisted with review, safer file handling, session indexing, the retrieval-only evaluation, tests and documentation.
