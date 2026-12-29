"""Save answers the evaluation as the demo's free sample answers.

    python evals/export_examples.py

Reads each split's answers.jsonl and writes src/repo_assist/examples.json. Only questions that
both the agent and RAG-Fusion got fully right are used, so they show the modes working, not their average quality.
The measured scores are in the README.
"""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from run_eval import load_questions, results_dir

from repo_assist import retrieval, store
from repo_assist.agent import _citations
from repo_assist.grounding import Evidence

PER_REPO = 5
MODES = {"agent": "agent", "strong_rag": "rag_fusion"}  # evaluation name -> name in the app
KEEP = ("question", "answer", "abstained", "quotes", "trace", "usage", "latency_s", "error")


def cite(repo: dict, ref: str) -> list[dict]:
    """The full citation (link and snippet) for a saved ref, read back from the index."""
    if ":" in ref and not ref.startswith(("commit:", "release:")):
        path, span = ref.rsplit(":", 1)
        start, end = (int(n) for n in span.split("-"))
        lines, start, end, _ = retrieval.read_lines(repo["id"], path, start, end)
        ev = Evidence(ref=ref, kind="code", text="\n".join(lines), path=path, start_line=start, end_line=end)
    else:
        hit = retrieval.get_chunk(repo["id"], ref)
        ev = Evidence(ref=ref, kind=hit.kind, text=hit.text[:1500], title=hit.title)
    return [asdict(c) for c in _citations(repo, [ref], {ref: ev})]


def main() -> None:
    with store.session() as conn:
        repos = {r["id"]: r for r in store.list_repos(conn)}
    by_repo = defaultdict(list)
    for split in ("test2", "dev"):
        questions = {q["id"]: q for q in load_questions(split=split)}
        correct = defaultdict(dict)
        for line in (results_dir(split) / "answers.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            facts = (r.get("judgement") or {}).get("key_facts")
            if (r["system"] in MODES and not r["error"] and not r["abstained"] and r["citations"]
                    and facts and all(f["covered"] for f in facts)):
                correct[r["id"]][r["system"]] = r
        for question_id, answers in correct.items():
            if len(answers) == len(MODES):  # the same questions in both modes, so they can be compared
                by_repo[questions[question_id]["repo"]].append((questions[question_id], answers))
    chosen = {}
    for repo, pairs in by_repo.items():
        first, rest, seen = [], [], set()
        for pair in pairs:  # one of each kind of question before a second of any
            (rest if pair[0]["category"] in seen else first).append(pair)
            seen.add(pair[0]["category"])
        chosen[repo] = []
        for question, answers in (first + rest)[:PER_REPO]:
            for system, mode in MODES.items():
                r = answers[system]
                citations = [c for ref in r["citations"] for c in cite(repos[repo], ref)]
                assert len(citations) == len(r["citations"]), question["id"]
                chosen[repo].append({"id": f"{question['id']}-{mode}", "mode": mode, "category": question["category"],
                                     "commit_sha": repos[repo]["commit_sha"], "model": r["agent_model"].split(":")[-1],
                                     **{k: r[k] for k in KEEP}, "citations": citations})
        print(repo, [e["id"] for e in chosen[repo]])
    out = Path(__file__).parents[1] / "src" / "repo_assist" / "examples.json"
    out.write_text(json.dumps(chosen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
