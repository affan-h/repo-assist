"""Run the agent and the systems it is compared with on a question split, then write the report.

    python evals/run_eval.py --split dev                          # development questions
    python evals/run_eval.py --split test2 --runs 3               # held-out questions, three samples each
    python evals/run_eval.py --split dev --systems agent baseline # a subset of the systems
    python evals/run_eval.py --split dev --ids W1 Y3              # a few questions, e.g. as a smoke test

A held-out split only runs once a person has approved its questions (review.py): fixing a
question after seeing which system it hurts would bias the result.

Answers that don't decline are graded by the judge (judge.py). Raw records go to
evals/results/<split>/answers.jsonl and the report (report.py) is rebuilt at the end.
Every LLM call goes through a record/replay cache, so an interrupted run (e.g. at the
plan's usage limit) resumes where it stopped without paying again.
"""

import argparse
import asyncio
import json
import sys
import time
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic_ai.exceptions import ModelConnectionError, ModelHTTPError, ModelTimeoutError  # noqa: E402

from repo_assist.claude_cli import ClaudeCliError, ClaudeCliLimit, resolve  # noqa: E402
from evals.common import load_questions, results_dir, splits, unreviewed  # noqa: E402
from evals.judge import judge  # noqa: E402
from evals.llm_cache import CachedModel  # noqa: E402
from evals.report import write_report  # noqa: E402
from repo_assist import agent  # noqa: E402
from repo_assist.config import get_settings  # noqa: E402
from repo_assist.retry import is_daily_quota, retry_delay  # noqa: E402

SYSTEMS = ("agent", "strong_rag", "baseline", "closed_book")
MAX_ATTEMPTS = 8


class QuotaExhausted(RuntimeError):
    pass


async def with_retry(make_call):
    """Retry transient failures, honouring the server's suggested delay. Stop on daily-quota exhaustion."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await make_call()
        except ClaudeCliLimit as exc:
            raise QuotaExhausted(str(exc)) from exc
        except (ModelConnectionError, ModelTimeoutError, ClaudeCliError) as exc:
            if attempt == (3 if isinstance(exc, ClaudeCliError) else MAX_ATTEMPTS):
                raise
            print(f"    [{type(exc).__name__}] retrying in {10 * attempt}s", flush=True)
            await asyncio.sleep(10 * attempt)
        except ModelHTTPError as exc:
            if is_daily_quota(exc):
                raise QuotaExhausted(str(exc.body or exc)[:300]) from exc
            delay = retry_delay(exc, attempt)
            if delay is None or attempt == MAX_ATTEMPTS:
                raise
            print(f"    [{exc.status_code}] backing off {delay:.0f}s (attempt {attempt})", flush=True)
            await asyncio.sleep(delay)


def cited_evidence(result: agent.Result) -> list[tuple[str, str]]:
    """The text behind each citation, as the judge sees it."""
    cited = []
    for c in result.citations:
        if c.kind in ("code", "doc"):
            cited.append((c.ref, c.snippet))
        else:
            cited.append((c.ref, result.evidence[c.ref].text[:6000] if c.ref in result.evidence else c.snippet))
    return cited


async def answer_and_grade(question: dict, system: str, models: dict, run: int = 1) -> dict:
    hits_before = getattr(models["agent"], "hits", 0)
    result = await with_retry(lambda: agent.answer(question["repo"], question["question"], mode=system,
                                                   model=models["agent"]))
    replayed = getattr(models["agent"], "hits", 0) - hits_before
    cited = cited_evidence(result)
    judgement = None
    if not result.abstained:  # declining is scored from the flag; nothing to judge
        judgement = (await with_retry(lambda: judge(question, result.answer, cited, model=models["judge"]))).model_dump()
    return {
        "id": question["id"], "system": system, "run": run, "question": question["question"],
        "agent_model": get_settings().agent_model, "judge_model": get_settings().judge_model,
        "answer": result.answer, "abstained": result.abstained, "error": result.error,
        "citations": [c.ref for c in result.citations], "quotes": result.quotes,
        "evidence_refs": list(result.evidence), "cited_evidence": [{"ref": r, "text": t} for r, t in cited],
        "trace": [{"tool": t.tool, "args": t.args, "summary": t.summary} for t in result.trace],
        "usage": result.usage, "latency_s": result.latency_s, "rate_limit_wait_s": result.rate_limit_wait_s,
        "replayed_calls": replayed, "judgement": judgement,
    }


def load_answers(split: str) -> dict[tuple[str, str, int], dict]:
    path = results_dir(split) / "answers.jsonl"
    if not path.exists():
        return {}
    return {(r["id"], r["system"], r.get("run", 1)): r for r in map(json.loads, path.read_text().splitlines())}


async def run_split(split: str, questions: list[dict], systems: tuple[str, ...], runs: int) -> None:
    settings = get_settings()
    cache = settings.data_dir / "llm_cache.db"
    out = results_dir(split) / "answers.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_answers(split)
    for role, model in (("agent_model", settings.agent_model), ("judge_model", settings.judge_model)):
        if others := {r[role] for r in done.values() if role in r} - {model}:
            sys.exit(f"{out} has answers made with {role}={', '.join(others)}, not {model}. "
                     "Mixing models would make the comparison meaningless; move the file away to start again.")
    # Finish one question on every system before the next, so an interrupted run stays paired.
    todo = [(run, q, s) for run in range(1, runs + 1) for q in questions for s in systems
            if (q["id"], s, run) not in done]
    print(f"{len(todo)} answers to produce ({split} split)", flush=True)
    calls = replays = 0
    for i, (run, question, system) in enumerate(todo, start=1):
        models = {"agent": CachedModel(resolve(settings.agent_model), cache, run),
                  "judge": CachedModel(resolve(settings.judge_model), cache, run)}
        started = time.monotonic()
        label = f"[{i}/{len(todo)}] run {run} {question['id']:<6} {system:<11}"
        try:
            record = await answer_and_grade(question, system, models, run)
        except QuotaExhausted as exc:
            print(f"Usage limit reached; stopping. Run again later to resume.\n{exc}")
            break
        except Exception as exc:  # e.g. a provider outage: skipped now, retried on the next run
            print(f"{label} FAILED {type(exc).__name__}: {exc}"[:300], flush=True)
            continue
        finally:
            calls += sum(m.misses for m in models.values())
            replays += sum(m.hits for m in models.values())
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{label} abstained={record['abstained']} tools={len(record['trace'])} "
              f"{time.monotonic() - started:.0f}s", flush=True)
    print(f"LLM calls: {calls} new, {replays} replayed from cache")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=splits(), required=True)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--runs", type=int, default=1, help="independent samples per question and system")
    parser.add_argument("--repo")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int, help="only the first N questions, after alternating repos and categories")
    args = parser.parse_args()

    if args.split.startswith("test") and (waiting := unreviewed(args.split)):
        sys.exit(f"{len(waiting)} of the {args.split} questions have not been approved by a person "
                 f"({', '.join(waiting[:8])}...).\nReview them first: python evals/review.py questions --split {args.split}")
    questions = load_questions(args.repo, args.ids, split=args.split)
    # Alternate repos and categories so a run cut short by the quota still covers all of them.
    groups: dict[tuple, list[dict]] = {}
    for q in questions:
        groups.setdefault((q["repo"], q["category"]), []).append(q)
    questions = [q for row in zip_longest(*groups.values()) for q in row if q is not None][:args.limit]
    asyncio.run(run_split(args.split, questions, tuple(args.systems), args.runs))
    print("\n" + write_report(args.split))


if __name__ == "__main__":
    main()
