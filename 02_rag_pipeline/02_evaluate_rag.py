"""
Measure how well the RAG pipeline in 01_basic_rag_pipeline.py performs.

Two things are scored separately, so you know which half to fix:
  1. Retrieval:  did the right page come back?  (hit rate and MRR, no LLM needed)
  2. Generation: is the answer correct, grounded in the chunks, and does it
                 refuse when the document has no answer?  (Claude as a judge)

Usage:
  python 02_evaluate_rag.py                    # full run (calls the API)
  python 02_evaluate_rag.py --retrieval-only   # free and fast, no API calls
  python 02_evaluate_rag.py --pipeline 03_sentence_window_retrieval.py   # score another pipeline

Any pipeline file works if it offers the same functions as 01_basic_rag_pipeline.py:
load_pdf, chunk_pages, build_collection, retrieve, answer (plus PDF_FILE, MODEL, TOP_K).

The questions live in assets/eval_questions.json. Each has the pages that hold the
answer ("gold_pages") and a reference answer. Questions with no gold pages are
unanswerable ones: the right behaviour is "I don't know".
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import anthropic

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = BASE_DIR / "assets" / "eval_questions.json"

parser = argparse.ArgumentParser()
parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM steps")
parser.add_argument("--pipeline", default="01_basic_rag_pipeline.py", help="pipeline file to score")
args = parser.parse_args()
sys.argv = sys.argv[:1]  # the pipeline module reads sys.argv[1] as a PDF path

# The pipeline file name starts with a digit, so a normal "import" can't load it
spec = importlib.util.spec_from_file_location("rag", BASE_DIR / args.pipeline)
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)

JUDGE_PROMPT = """You are grading a RAG system. Reply with JSON only, no other text:
{{"correct": true/false, "faithful": true/false, "declined": true/false, "reason": "one sentence"}}

- correct: the answer agrees with the reference answer (ignore wording and extra detail).
- faithful: every claim in the answer is supported by the context.
- declined: the answer says it doesn't know / the context doesn't contain it.

Question: {question}
Reference answer: {reference}

<context>
{context}
</context>

Answer to grade:
{answer}"""


def judge(client, question, reference, context, answer):
    """Ask Claude to grade one answer. Returns a dict of booleans."""
    message = client.messages.create(
        model=rag.MODEL,
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(
                question=question, reference=reference or "(none: not in the document)",
                context=context, answer=answer),
        }],
    )
    text = "".join(b.text for b in message.content if b.type == "text")
    # Tolerate a reply wrapped in ```json fences
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def first_hit_rank(retrieved, gold_pages):
    """Rank (1 = best) of the first chunk from a gold page, or None if missed."""
    for rank, chunk in enumerate(retrieved, start=1):
        if chunk["page"] in gold_pages:
            return rank
    return None


def percent(count, total):
    return f"{count}/{total} = {100 * count / total:.0f}%" if total else "n/a"


def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = rag.chunk_pages(rag.load_pdf(rag.PDF_FILE))
    collection = rag.build_collection(chunks)
    print(f"{args.pipeline}: {len(chunks)} records indexed, top_k={rag.TOP_K}, {rag.SETTINGS}\n")

    client = None if args.retrieval_only else anthropic.Anthropic()
    hits, reciprocal_ranks, answerable = 0, [], 0
    correct = faithful = 0
    declined_ok = unanswerable = 0

    for q in questions:
        retrieved = rag.retrieve(collection, q["question"])
        pages = [c["page"] for c in retrieved]
        is_answerable = bool(q["gold_pages"])
        line = f"{q['question'][:60]:<60}"

        # ---- Retrieval score (only for questions that have an answer) ----
        if is_answerable:
            answerable += 1
            rank = first_hit_rank(retrieved, q["gold_pages"])
            hits += rank is not None
            reciprocal_ranks.append(1 / rank if rank else 0)
            line += f" retrieval: {'HIT rank ' + str(rank) if rank else 'MISS'} (got pages {pages}, want {q['gold_pages']})"
        else:
            unanswerable += 1
            line += " (unanswerable)"

        # ---- Generation score ----
        if client:
            context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in retrieved)
            answer = rag.answer(client, q["question"], retrieved)
            verdict = judge(client, q["question"], q["reference"], context, answer)
            if is_answerable:
                correct += verdict["correct"]
                faithful += verdict["faithful"]
                line += f"\n    correct={verdict['correct']} faithful={verdict['faithful']}  {verdict['reason']}"
            else:
                declined_ok += verdict["declined"]
                line += f"\n    declined={verdict['declined']}  {verdict['reason']}"
        print(line)

    print("\n=== Results ===")
    print(f"Retrieval   hit rate@{rag.TOP_K}: {percent(hits, answerable)}")
    print(f"Retrieval   MRR:          {sum(reciprocal_ranks) / answerable:.2f}")
    if client:
        print(f"Generation  correct:      {percent(correct, answerable)}")
        print(f"Generation  faithful:     {percent(faithful, answerable)}")
        print(f"Generation  refused unanswerable: {percent(declined_ok, unanswerable)}")


if __name__ == "__main__":
    main()
