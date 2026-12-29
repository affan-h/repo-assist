"""Human review, the part of the evaluation no model can do.

    python evals/review.py questions --split test2    # approve, or send back, each held-out question
    python evals/review.py grades --split dev         # grade answers blind, then compare with the judge
    python evals/review.py status

`questions` shows each question with its reference answer, key facts and the source text at the
pinned commit. Approve it only if the source really says that. A split can't be run until every
question is approved, and editing a question withdraws its approval.

`grades` shows an answer and the key facts, without the system's name or the judge's verdict, and
asks which facts it states. The result is the judge's agreement with a person.

Decisions are saved after each one (evals/reviews/), so you can stop and resume at any time.
"""

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.common import (EVAL_DIR, fingerprint, gold_items, load_questions, load_reviews, results_dir,  # noqa: E402
                          splits, unreviewed)
from evals.stats import cohens_kappa  # noqa: E402

REVIEWS = EVAL_DIR / "reviews"
GRADE_SEED = 11


def source_text(question: dict, limit: int = 3500) -> str:
    """The gold evidence as indexed, so the reviewer checks the source and not a summary of it."""
    from repo_assist import retrieval

    parts = []
    for gold in gold_items(question):
        if gold.is_history:
            hit = retrieval.get_chunk(question["repo"], gold.ref)
            text = hit.text if hit else "(not in the index)"
        else:
            path, span = gold.ref.rsplit(":", 1)
            start, end = (int(n) for n in span.split("-"))
            text = "\n".join(retrieval.read_lines(question["repo"], path, start, end)[0])
        more = f"\n[... {len(text) - limit} more characters]" if len(text) > limit else ""
        parts.append(f"--- {gold.ref} ---\n{text[:limit]}{more}")
    return "\n\n".join(parts) or "(none: the claim is that no source answers this, so search the repository yourself)"


def _save(name: str, data: dict) -> None:
    REVIEWS.mkdir(exist_ok=True)
    (REVIEWS / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def review_questions(split: str) -> None:
    reviews = load_reviews(split)
    waiting = set(unreviewed(split))
    todo = [q for q in load_questions(split=split) if q["id"] in waiting]
    for n, q in enumerate(todo, start=1):
        facts = "\n".join(f"  - {f}" for f in q["key_facts"])
        print(f"\n{'=' * 90}\n[{n}/{len(todo)}] {q['id']}  {q['repo']}  {q['category']}  (expected: {q['expected']})\n\n"
              f"QUESTION   {q['question']}\n\nREFERENCE  {q['reference_answer']}\n\nKEY FACTS\n{facts}\n\n"
              f"SOURCE\n{source_text(q)}\n")
        choice = input("[a]pprove, [r]eject with a note, [s]kip, [q]uit: ").strip().lower()
        if choice == "q":
            break
        if choice in ("a", "r"):
            note = input("What is wrong? ") if choice == "r" else ""
            reviews[q["id"]] = {"decision": "approve" if choice == "a" else "reject", "note": note,
                                "fingerprint": fingerprint(q), "date": date.today().isoformat()}
            _save(split, reviews)
    print(f"\n{len(unreviewed(split))} questions still need approval.")


def grade_items(split: str) -> list[dict]:
    """Every judged answer, in a fixed random order that reveals nothing about the system."""
    path = results_dir(split) / "answers.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    items = [r for r in records if r.get("judgement") and r["judgement"]["key_facts"]]
    random.Random(GRADE_SEED).shuffle(items)
    return items


def agreement(split: str) -> dict:
    grades = load_reviews(f"{split}-grades")
    human, judge = [], []
    for r in grade_items(split):
        given = grades.get(f"{r['id']}/{r['system']}/{r.get('run', 1)}")
        if given:
            human += given["covered"]
            judge += [f["covered"] for f in r["judgement"]["key_facts"]]
    return {"decisions": len(human),
            "agreement": sum(a == b for a, b in zip(human, judge)) / len(human) if human else None,
            "kappa": cohens_kappa(human, judge) if human else None,
            "judge_too_lenient": sum(j and not h for h, j in zip(human, judge)),
            "judge_too_strict": sum(h and not j for h, j in zip(human, judge))}


def review_grades(split: str, limit: int) -> None:
    grades = load_reviews(f"{split}-grades")
    items = [r for r in grade_items(split)[:limit] if f"{r['id']}/{r['system']}/{r.get('run', 1)}" not in grades]
    for n, r in enumerate(items, start=1):
        print(f"\n{'=' * 90}\n[{n}/{len(items)}] QUESTION  {r['question']}\n\nANSWER\n{r['answer']}\n")
        covered = []
        for f in r["judgement"]["key_facts"]:
            reply = input(f"  Does it state: {f['fact']}  [y/n/q] ").strip().lower()
            if reply == "q":
                print_status()
                return
            covered.append(reply == "y")
        grades[f"{r['id']}/{r['system']}/{r.get('run', 1)}"] = {"covered": covered, "date": date.today().isoformat()}
        _save(f"{split}-grades", grades)
    print_status()


def print_status() -> None:
    for split in splits():
        total = len(load_questions(split=split))
        line = f"{split}: {total - len(unreviewed(split))}/{total} questions approved by a person"
        a = agreement(split)
        if a["decisions"]:
            line += (f"; judge agrees with you on {a['agreement']:.0%} of {a['decisions']} key facts (kappa {a['kappa']:.2f}, "
                     f"{a['judge_too_lenient']} too lenient, {a['judge_too_strict']} too strict)")
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["questions", "grades", "status"])
    parser.add_argument("--split", choices=splits(), default="test2" if "test2" in splits() else "dev")
    parser.add_argument("--limit", type=int, default=30, help="answers to grade")
    args = parser.parse_args()
    if args.what == "questions":
        review_questions(args.split)
    elif args.what == "grades":
        review_grades(args.split, args.limit)
    else:
        print_status()
