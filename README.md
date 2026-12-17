# LLM-Powered Research Paper Assistant

When I read a research paper, I often want to go back to one specific detail. For example, how many attention heads did the authors use, and where did they mention it? I built this Streamlit app to search PDFs, answer questions and show the passages behind each answer.

You can also compare two papers on a topic or get a short summary of one paper. The app runs locally with Ollama and doesn't need an API key.

## A question worth trying

Upload *Attention Is All You Need*, click **Process papers** and ask **How many attention heads does the base Transformer use?** Then open **Retrieved snippets** and compare the answer with the text.

In my evaluation, the search found the right page, but the model answered 12 instead of 8. That example is why I tested search and answer quality separately.

## Run the app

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

## How a PDF becomes an answer

1. **Read the pages.** LangChain loads the text page by page. I split it into chunks of 800 characters with 100 characters of overlap so a sentence near a boundary has some context. Each chunk keeps its filename and PDF page number.
2. **Find relevant passages.** A Hugging Face MiniLM model converts each chunk into a vector on the CPU. FAISS searches these vectors and returns four passages by default. For comparisons, the app searches each paper separately so one paper can't fill all the results.
3. **Write and check the answer.** Llama 3.2 receives the passages and the question. If none of the citation labels match the retrieved pages, the app tries once more. A matching page number still doesn't guarantee the answer is correct.

The index stays in memory for the session. File hashes let the app skip unchanged PDFs. Restarting requires indexing again. If a replacement fails, check the warning because the previous version may still be in memory. Scanned documents need OCR first, and summaries only cover the passages retrieved.

## What I tested

I tested Llama 3.2 3B on 12 questions about the Transformer and BERT papers. The two PDFs produced 163 chunks. All 12 questions ran successfully, and six answers were fully correct. [Review the answers and grading reasons](review.json) or run `python score.py` to tally the recorded grades.

| Measure | Result | What it checks |
|---|---:|---|
| Top-four retrieval | 7/12 | The reference paper and page occurred among four excerpts. |
| Expected page cited | 3/12 | A matched label in the answer named that exact page. |
| Citation relevance | 0.833 | Mean share of cited chunks from the expected paper, counting no match as zero. |
| Answer similarity | 0.485 | Average of keyword overlap and nonnegative embedding cosine similarity. |
| Strict reference accuracy | 6/12 | Only fully correct answers count. Four were wrong, one partial and one abstained. |

The answers were graded against reference answers with AI assistance, without an independent human review. Full credit required every requested fact and no contradictions. For example, question 12 lost credit because the answer left out that the Wikipedia text was in English. These results cover just two papers, and the same fact can appear on several pages.

Five unit tests passed on Python 3.11.9. They cover indexing, filtering, unknown citations, grading and incomplete reviews.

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

For a new run, use `python score.py fresh.json --prepare results.csv`. Review each generated answer and enter a reason and one verdict per item (correct, partial, incorrect, abstained or error). Then run `python score.py fresh.json`. Keep private output local. The scorer rejects missing rows, reordered questions and inconsistent failure flags.
