"""Run 12 questions against both papers and save transparent proxy metrics."""
import argparse
import csv
import json
import math
import re
import rag


def similarity(answer, expected, embeddings):
    # Lexical coverage ignores common words; cosine also rewards paraphrases.
    stop = set("a an the of to in and is are was were for with on from".split())
    tokens = lambda text: set(re.findall(r"\b\w+\b", text.lower())) - stop
    keywords = tokens(expected)
    coverage = len(keywords & tokens(answer)) / max(1, len(keywords))
    a, b = embeddings.embed_documents([answer, expected])
    cosine = sum(x*y for x, y in zip(a, b)) / max(
        1e-12, math.sqrt(sum(x*x for x in a) * sum(y*y for y in b)))
    return coverage, cosine, (coverage + max(0, cosine)) / 2


def page_hit(chunks, item):
    return int(any(d.metadata["paper"] == item["expected_paper"] and
                   d.metadata["page"] == item["expected_page"] for d in chunks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Measure top-four page hits without running Ollama")
    args = parser.parse_args()
    embeddings = rag.make_embeddings()
    store, warnings = rag.process_papers(embeddings)
    for warning in warnings:
        print(warning)
    questions = json.loads((rag.ROOT / "test_questions.json").read_text(encoding="utf8"))
    if not {q["expected_paper"] for q in questions} <= set(rag.paper_names(store)):
        raise RuntimeError("Both sample PDFs must be successfully indexed before evaluation.")
    if args.retrieval_only:
        hits = 0
        for number, item in enumerate(questions, 1):
            chunks = rag.retrieve(store, item["question"], k=4)
            hit = page_hit(chunks, item)
            hits += hit
            print(number, "hit" if hit else "miss")
        print(f"{hits}/{len(questions)} expected pages found in the top four")
        return
    llm = rag.make_llm()
    rows = []
    print(" #  Hit  Citation  Keywords  Cosine  Similarity  Status")
    for number, item in enumerate(questions, 1):
        # Search BOTH papers; filtering to the expected paper would bias the test.
        chunks = rag.retrieve(store, item["question"], k=4)
        hit = page_hit(chunks, item)
        try:
            answer, cited = rag.generate(llm, item["question"], chunks)
            relevance = sum(d.metadata["paper"] == item["expected_paper"]
                            for d in cited) / max(1, len(cited))
            coverage, cosine, score = similarity(answer, item["expected_answer"], embeddings)
            error = ""
        except Exception as exc:
            answer, cited, relevance, coverage, cosine, score = "", [], 0, 0, 0, 0
            error = str(exc)
        expected_label = f"[{item['expected_paper']}, page {item['expected_page']}]"
        page_cited = int(expected_label in set(map(rag.label, cited)))
        rows.append({**item, "expected_page_cited": page_cited, "retrieval_hit": hit, "citation_relevance": relevance,
                     "keyword_coverage": coverage, "cosine_similarity": cosine,
                     "answer_similarity": score, "generated_answer": answer,
                     "citations": "; ".join(dict.fromkeys(map(rag.label, cited))),
                     "error": error})
        print(f"{number:2}  {hit:3}  {relevance:8.2f}  {coverage:8.2f}  "
              f"{cosine:6.2f}  {score:8.2f}  {'ERROR' if error else 'OK'}", flush=True)
        # Save after every question so partial results survive interruption.
        with (rag.ROOT / "results.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for metric in ("retrieval_hit", "expected_page_cited", "citation_relevance", "answer_similarity"):
        print(f"Mean {metric}: {sum(r[metric] for r in rows)/len(rows):.3f}")
    failures = sum(bool(r["error"]) for r in rows)
    print(f"Saved results.csv; {failures} generation failures (scored zero).")
    if failures:
        print("First error:", next(r["error"] for r in rows if r["error"]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
