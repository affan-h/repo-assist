"""Save the agent's answers from the evaluation as the demo's free sample answers.

    python evals/export_examples.py

Reads each split's answers.jsonl and writes src/repo_assist/examples.json. Only agent answers in which
the judge found every key fact are used, so they show the system working, not its average quality.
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
        for line in (results_dir(split) / "answers.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            facts = (r.get("judgement") or {}).get("key_facts")
            if (r["system"] != "agent" or r["error"] or r["abstained"] or not r["citations"]
                    or not facts or not all(f["covered"] for f in facts)):
                continue
            repo = questions[r["id"]]["repo"]
            by_repo[repo].append({"id": r["id"], "category": questions[r["id"]]["category"], "commit_sha": repos[repo]["commit_sha"],
                                  "model": r["agent_model"].split(":")[-1], "refs": r["citations"],
                                  **{k: r[k] for k in KEEP}})
    chosen = {}
    for repo, answers in by_repo.items():
        first, rest, seen = [], [], set()
        for a in answers:  # one of each kind of question before a second of any
            (rest if a["category"] in seen else first).append(a)
            seen.add(a["category"])
        chosen[repo] = (first + rest)[:PER_REPO]
        for a in chosen[repo]:
            refs = a.pop("refs")
            a["citations"] = [c for ref in refs for c in cite(repos[repo], ref)]
            assert len(a["citations"]) == len(refs), a["id"]
        print(repo, [a["id"] for a in chosen[repo]])
    out = Path(__file__).parents[1] / "src" / "repo_assist" / "examples.json"
    out.write_text(json.dumps(chosen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
