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

## Evaluation on the two reference papers

A new local run with Llama 3.2 3B completed 12 questions without execution errors. The two PDFs produced 163 chunks. [Review the answers and grading reasons](review.json) or run `python score.py` to tally the recorded grades.

| Measure | Result | What it checks |
|---|---:|---|
| Top-four retrieval | 7/12 | The reference paper and page occurred among four excerpts. |
| Expected page cited | 3/12 | A matched label in the answer named that exact page. |
| Citation relevance | 0.833 | Mean share of cited chunks from the expected paper, counting no match as zero. |
| Answer similarity | 0.485 | Average of keyword overlap and nonnegative embedding cosine similarity. |
| Strict reference accuracy | 6/12 | Only fully correct answers count. Four were wrong, one partial and one abstained. |

I used an AI-assisted review against the supplied reference answers. A response must include all requested facts with no contradictory answer. Partial, incorrect, abstained and failed cases count as zero. Question 12 missed the English qualifier for Wikipedia. Question 10 got the vocabulary size right despite a malformed citation. Question 5 retrieved the expected page but gave 12 heads instead of eight. Matching a label cannot establish support. The same fact may occur on multiple pages. These are small-sample results with no independent human grading. Model versions and PDF editions can affect reproduction.

For a new run, use `python score.py fresh.json --prepare results.csv`. Review each generated answer and enter a reason and one verdict per item (correct, partial, incorrect, abstained or error). Then run `python score.py fresh.json`. Keep private output local. The scorer rejects missing rows, reordered questions and inconsistent failure flags.

Five unit tests passed on Python 3.11.9, covering indexing, filtering, unknown citations, grading and incomplete reviews. The full generation run used the same updated sources with the two reference PDFs in a separate test folder.

## Project history

Recovered from a local Streamlit project. The explicit grading rubric, expected-page citation check and prompt revision are subsequent portfolio improvements. AI assisted with the code, tests, grading and documentation.
