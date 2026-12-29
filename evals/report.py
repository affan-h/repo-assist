"""Score saved answers and write the evaluation report for a split.

    python evals/report.py --split dev

Metrics, per system, over the questions every system answered:

  Correctness        answerable question: share of the reference's key facts the answer states
                     (0 if it declined or contradicts the reference; judged).
                     Unanswerable question: 1 if the system declined, else 0 (exact, from the flag).
  Correct declines   share of unanswerable questions the system declined (exact)
  False declines     share of answerable questions the system declined (exact)
  Gold evidence cited  the answer cites a source overlapping the gold evidence (exact)
  Rationale from gold source  "why" answers whose verbatim quote comes from a gold source (exact)
  Claims supported   share of the answer's claims backed by the evidence it cited (judged)
  Latency            excludes rate-limit waits, and answers with steps replayed from the cache

With several runs, a question's score is its mean over runs, and the spread between runs is
reported. The agent is compared with every other system on the same questions, with
- a paired bootstrap interval for the difference in correctness,
- the same interval resampling whole sources, since questions drawn from one document are related,
- a sign-flip p-value on the same partial-credit scores, and
- an exact McNemar p-value on solved/unsolved (solved: at least half the key facts).
If a label was changed after a run, the comparison is repeated under the original label.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.common import (any_match, gold_items, load_questions, results_dir, source_of, splits,  # noqa: E402
                          unreviewed)
from evals.stats import (bootstrap_ci, cluster_bootstrap_diff, mcnemar_exact, paired_bootstrap_diff,  # noqa: E402
                         sign_flip_test)
from repo_assist.config import get_settings  # noqa: E402

SOLVED = 0.5  # a question counts as solved when at least half its key facts are stated
ORDER = ("agent", "strong_rag", "baseline", "closed_book")


def score(question: dict, record: dict) -> dict:
    gold = gold_items(question)
    answerable = question["expected"] == "answer"
    judgement = record.get("judgement")
    if not answerable:
        correct = 1.0 if record["abstained"] else 0.0
    elif record["abstained"] or judgement is None:
        correct = 0.0
    elif judgement["contradicts_reference"]:
        correct = 0.0
    else:
        facts = judgement["key_facts"]
        correct = sum(f["covered"] for f in facts) / len(facts) if facts else 0.0
    # Closed-book answers cite nothing by design, so support by cited evidence doesn't apply.
    claims = [] if record.get("system") == "closed_book" else (judgement or {}).get("claims") or []
    quotes = [q["ref"] for q in record.get("quotes", [])]
    return {
        "correct": correct,
        "answerable": answerable,
        "declined": record["abstained"],
        "gold_cited": any_match(gold, record["citations"]) if gold and answerable else None,
        "rationale_from_gold": any_match(gold, quotes) if quotes and gold else None,
        "claims_supported": sum(c["supported"] for c in claims) / len(claims) if claims else None,
    }


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _ci(values) -> dict | None:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    low, high = bootstrap_ci(values)
    return {"mean": statistics.fmean(values), "low": low, "high": high, "n": len(values)}


def _percentile(values, q: float) -> float | None:
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))] if values else None


def aggregate(scored: list[tuple[dict, dict]]) -> dict:
    """`scored` is a list of (score, record) pairs; repeat runs of a question are averaged first."""
    s = [x for x, _ in scored]
    records = [r for _, r in scored]

    def per_question(keep=lambda x: True) -> list[float]:
        by_id: dict[str, list[float]] = {}
        for x, r in scored:
            if keep(x):
                by_id.setdefault(r["id"], []).append(x["correct"])
        return [statistics.fmean(v) for v in by_id.values()]

    timed = [r["latency_s"] - r.get("rate_limit_wait_s", 0.0) for r in records if not r.get("replayed_calls")]
    return {
        "n": len({r["id"] for r in records}),
        "answers": len(records),
        "correctness": _ci(per_question()),
        "correctness_answerable": _ci(per_question(lambda x: x["answerable"])),
        "correct_declines": _mean([x["declined"] for x in s if not x["answerable"]]),
        "unanswerable_n": len({r["id"] for x, r in scored if not x["answerable"]}),
        "false_declines": _mean([x["declined"] for x in s if x["answerable"]]),
        "gold_cited": _mean([x["gold_cited"] for x in s]),
        "rationale_from_gold": _mean([x["rationale_from_gold"] for x in s]),
        "claims_supported": _mean([x["claims_supported"] for x in s]),
        "latency_p50": _percentile(timed, 0.5),
        "latency_p95": _percentile(timed, 0.95),
        "latency_n": len(timed),
        "llm_calls": _mean([r["usage"].get("requests") for r in records]),
        "tokens": _mean([r["usage"].get("input_tokens", 0) + r["usage"].get("output_tokens", 0) for r in records]),
        "errors": sum(1 for r in records if r["error"]),
    }


def compare(a: dict[str, float], b: dict[str, float], questions: dict[str, dict]) -> dict:
    """Paired comparison of two systems' per-question scores."""
    ids = sorted(a)
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    sources = [source_of(questions[i]) for i in ids]
    diff, low, high = paired_bootstrap_diff(x, y)
    cluster_low, cluster_high = cluster_bootstrap_diff(x, y, sources)
    return {"correctness_diff": diff, "low": low, "high": high,
            "cluster_low": cluster_low, "cluster_high": cluster_high, "sources": len(set(sources)),
            "sign_flip_p": sign_flip_test(x, y),
            **mcnemar_exact([v >= SOLVED for v in x], [v >= SOLVED for v in y])}


def build_report(split: str) -> dict:
    questions = {q["id"]: q for q in load_questions(split=split)}
    path = results_dir(split) / "answers.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    latest = {(r["system"], r["id"], r.get("run", 1)): r for r in records if r["id"] in questions}
    systems = [s for s in ORDER if any(k[0] == s for k in latest)]
    # Only (question, run) pairs that every system answered: otherwise averages cover different questions.
    pairs = sorted(set.intersection(*({k[1:] for k in latest if k[0] == s} for s in systems))) if systems else []
    ids = list(dict.fromkeys(i for i, _ in pairs))

    def means(qs: dict[str, dict], system: str) -> dict[str, float]:
        return {i: statistics.fmean(score(qs[i], latest[system, i, run])["correct"] for j, run in pairs if j == i)
                for i in ids}

    settings = get_settings()
    report = {"split": split, "questions": len(ids), "total_questions": len(questions),
              "runs": max((run for _, run in pairs), default=0), "unreviewed": len(unreviewed(split)),
              "agent_model": settings.agent_model, "judge_model": settings.judge_model,
              "systems": {}, "comparisons": {}, "original_labels": None}
    for s in systems:
        scored = [(score(questions[i], latest[s, i, run]), latest[s, i, run]) for i, run in pairs]

        def group(key: str) -> dict:
            values = dict.fromkeys(questions[i][key] for i in ids)
            return {v: aggregate([p for p in scored if questions[p[1]["id"]][key] == v]) for v in values}

        by_run = {}
        for x, r in scored:
            by_run.setdefault(r.get("run", 1), []).append(x["correct"])
        report["systems"][s] = {"overall": aggregate(scored), "by_repo": group("repo"), "by_category": group("category"),
                                "run_means": [statistics.fmean(v) for _, v in sorted(by_run.items())]}
    if "agent" in systems and ids:
        agent = means(questions, "agent")
        report["comparisons"] = {s: compare(agent, means(questions, s), questions) for s in systems if s != "agent"}
        relabelled = [i for i in ids if "relabelled_after_run" in questions[i]]
        if relabelled:
            original = {i: {**q, **({"expected": q["relabelled_after_run"]["expected"]} if i in relabelled else {})}
                        for i, q in questions.items()}
            report["original_labels"] = {
                "ids": relabelled, "means": {s: statistics.fmean(means(original, s).values()) for s in systems},
                "comparisons": {s: compare(means(original, "agent"), means(original, s), questions)
                                for s in systems if s != "agent"}}
    report["per_question"] = {i: {s: means(questions, s)[i] for s in systems} for i in ids}
    return report


def _fmt(value, kind="pct") -> str:
    if value is None:
        return "–"
    if isinstance(value, dict):
        return f"{value['mean']:.0%} [{value['low']:.0%}–{value['high']:.0%}]"
    return {"pct": f"{value:.0%}", "s": f"{value:.1f}s", "num": f"{value:.1f}", "int": f"{value:,.0f}"}[kind]


def _comparison_table(comparisons: dict) -> list[str]:
    lines = ["| Agent vs | Difference | 95% interval | Interval by source | Sign-flip p | Solved only by agent / other | McNemar p |",
             "|---|---|---|---|---|---|---|"]
    for s, c in comparisons.items():
        lines.append(f"| {s} | {c['correctness_diff']:+.0%} | {c['low']:+.0%} to {c['high']:+.0%} | "
                     f"{c['cluster_low']:+.0%} to {c['cluster_high']:+.0%} ({c['sources']} sources) | "
                     f"{c['sign_flip_p']:.3f} | {c['a_only']} / {c['b_only']} | {c['p_value']:.3f} |")
    return lines


def render(report: dict) -> str:
    systems = list(report["systems"])
    if not systems:
        return f"No answers yet for the {report['split']} split.\n"
    out = [f"**{report['split']} split**: {report['questions']} of {report['total_questions']} questions answered by "
           f"every system, {report['runs']} run(s) each. Agent model `{report['agent_model']}`, judge "
           f"`{report['judge_model']}`. Brackets: 95% bootstrap interval over questions.", ""]
    if report["unreviewed"]:
        out += [f"> {report['unreviewed']} of these questions and reference answers were drafted by an AI assistant and "
                f"have **not been reviewed by a person**.", ""]
    rows = [("Correctness", "correctness", "pct"), ("Correctness, answerable questions", "correctness_answerable", "pct"),
            ("Correct declines (unanswerable)", "correct_declines", "pct"),
            ("False declines (answerable)", "false_declines", "pct"),
            ("Gold evidence cited", "gold_cited", "pct"),
            ("Why: rationale quoted from a gold source", "rationale_from_gold", "pct"),
            ("Claims supported by cited evidence", "claims_supported", "pct"),
            ("Latency p50", "latency_p50", "s"), ("Latency p95", "latency_p95", "s"),
            ("Answers with a valid latency", "latency_n", "int"),
            ("LLM calls per question", "llm_calls", "num"), ("Tokens per question", "tokens", "int"),
            ("Runs with errors", "errors", "int")]
    header = ["| " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    out += ["| Metric " + header[0], header[1]]
    for label, key, kind in rows:
        out.append(f"| {label} | " + " | ".join(_fmt(report["systems"][s]["overall"][key], kind) for s in systems) + " |")
    if report["runs"] > 1:
        out.append("| Correctness of each run | " + " | ".join(
            ", ".join(f"{m:.0%}" for m in report["systems"][s]["run_means"]) for s in systems) + " |")
    if report["comparisons"]:
        out += ["", *_comparison_table(report["comparisons"])]
    if report["original_labels"]:
        o = report["original_labels"]
        out += ["", f"**Under the original labels** ({', '.join(o['ids'])} relabelled after the run): "
                + ", ".join(f"{s} {m:.0%}" for s, m in o["means"].items()) + ".", "", *_comparison_table(o["comparisons"])]
    for title, key in (("Repository", "by_repo"), ("Category", "by_category")):
        out += ["", f"| {title} | n | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
        for value in report["systems"][systems[0]][key]:
            cells = [_fmt((report["systems"][s][key][value]["correctness"] or {}).get("mean")) for s in systems]
            out.append(f"| {value} | {report['systems'][systems[0]][key][value]['n']} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def write_report(split: str) -> str:
    report = build_report(split)
    out = results_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    text = render(report)
    (out / "report.md").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=splits(), required=True)
    print(write_report(parser.parse_args().split))
