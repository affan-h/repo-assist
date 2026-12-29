"""The evaluation harness end to end with scripted models (no API calls)."""

import asyncio
import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from evals import common, report, run_eval
from repo_assist import embeddings
from tests.conftest import HashEmbedder

ANSWERABLE = {
    "id": "Q1", "repo": "widget", "category": "where", "expected": "answer", "split": "test9",
    "question": "Where is the transport chosen for a URL?",
    "reference_answer": "Client._transport_for_url in pkg/client.py.",
    "key_facts": ["Client._transport_for_url picks the transport", "It lives in pkg/client.py"],
    "gold_evidence": ["pkg/client.py:19-21"],
}
UNANSWERABLE = {
    "id": "Q2", "repo": "widget", "category": "unanswerable", "expected": "abstain", "split": "test9",
    "question": "Why is the library called widget?", "reference_answer": "Not documented.",
    "key_facts": ["Says no rationale is documented"], "gold_evidence": [],
}


def _agent_model():
    def respond(messages, info):
        output = info.output_tools[0].name
        if "queries" in info.output_tools[0].parameters_json_schema["properties"]:  # strong_rag's query writer
            return ModelResponse(parts=[ToolCallPart(output, {"queries": ["transport for url"]})])
        if "called widget" in str(messages[0]):
            return ModelResponse(parts=[ToolCallPart(output, {"answer": "Not documented.", "citations": [], "abstained": True})])
        if info.function_tools and len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("find_symbol", {"name": "_transport_for_url"})])
        if "from what you already know" in str(messages[0].instructions):  # closed_book has nothing to cite
            return ModelResponse(parts=[ToolCallPart(output, {"answer": "I don't know.", "citations": [], "abstained": True})])
        ref = "pkg/client.py:19-21"
        return ModelResponse(parts=[ToolCallPart(output, {
            "answer": "`Client._transport_for_url` in pkg/client.py picks it [1].", "citations": [ref], "abstained": False})])
    return FunctionModel(respond)


def _judge_model():
    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "key_facts": [{"fact": f, "covered": True} for f in ANSWERABLE["key_facts"]],
            "claims": [{"claim": "The method picks the transport", "supported": True}],
            "contradicts_reference": False, "notes": "ok"})])
    return FunctionModel(respond)


@pytest.fixture
def eval_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path / "results")
    dataset = tmp_path / "questions.json"
    dataset.write_text(json.dumps({"questions": [ANSWERABLE, UNANSWERABLE]}))
    monkeypatch.setattr(common, "DATASET", dataset)
    return tmp_path


def test_run_and_report(ingested_repo, monkeypatch, eval_dirs):
    monkeypatch.setattr(embeddings, "_embedder", HashEmbedder())
    models = {"agent": _agent_model(), "judge": _judge_model()}
    out = common.results_dir("test9") / "answers.jsonl"
    out.parent.mkdir(parents=True)
    for question in (ANSWERABLE, UNANSWERABLE):
        for system in run_eval.SYSTEMS:
            record = asyncio.run(run_eval.answer_and_grade(question, system, models))
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")

    records = run_eval.load_answers("test9")
    assert records[("Q2", "agent", 1)]["judgement"] is None          # declines are not sent to the judge
    assert [t["tool"] for t in records[("Q1", "agent", 1)]["trace"]] == ["find_symbol"]

    result = report.build_report("test9")
    agent = result["systems"]["agent"]["overall"]
    assert result["questions"] == 2
    assert agent["correctness"]["mean"] == 1.0
    assert agent["correct_declines"] == 1.0 and agent["false_declines"] == 0.0
    assert agent["gold_cited"] == 1.0 and agent["claims_supported"] == 1.0
    assert result["comparisons"]["baseline"]["correctness_diff"] == 0.0
    assert result["systems"]["strong_rag"]["overall"]["correctness"]["mean"] == 1.0
    assert result["comparisons"]["closed_book"]["a_only"] == 1             # it can't answer Q1
    text = report.write_report("test9")
    assert "not been reviewed by a person" in text                          # nobody has approved these
    assert "| Correctness |" in text and (common.results_dir("test9") / "report.json").exists()


@pytest.mark.parametrize("abstained, judgement, expected", [
    (True, None, 0.0),                                                        # declined an answerable question
    (False, {"key_facts": [{"fact": "a", "covered": True}, {"fact": "b", "covered": False}],
             "claims": [], "contradicts_reference": False}, 0.5),
    (False, {"key_facts": [{"fact": "a", "covered": True}], "claims": [], "contradicts_reference": True}, 0.0),
])
def test_score_answerable(abstained, judgement, expected):
    record = {"abstained": abstained, "judgement": judgement, "citations": [], "quotes": []}
    assert report.score(ANSWERABLE, record)["correct"] == expected


def test_score_unanswerable_uses_the_flag():
    answered = {"abstained": False, "judgement": {"key_facts": [], "claims": [], "contradicts_reference": False},
                "citations": [], "quotes": []}
    assert report.score(UNANSWERABLE, answered)["correct"] == 0.0
    assert report.score(UNANSWERABLE, {**answered, "abstained": True, "judgement": None})["correct"] == 1.0


@pytest.mark.parametrize("text, n, expected", [
    ("YES\nNO", 2, [True, False]),
    ("1. Yes\n2. no", 2, [True, False]),
    ("YES", 2, None),                      # wrong count -> unparseable, skipped
])
def test_parse_second_judge(text, n, expected):
    from evals.judge_audit import parse_verdicts
    assert parse_verdicts(text, n) == expected


def test_judge_audit_counts_agreement(eval_dirs):
    from pydantic_ai.messages import TextPart

    from evals import judge_audit
    record = {"id": "Q1", "system": "agent", "answer": "It's in pkg/client.py.", "abstained": False,
              "citations": [], "quotes": [],
              "judgement": {"key_facts": [{"fact": ANSWERABLE["key_facts"][0], "covered": True},
                                          {"fact": ANSWERABLE["key_facts"][1], "covered": True}],
                            "claims": [], "contradicts_reference": False, "notes": ""}}
    out = common.results_dir("test9") / "answers.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(record) + "\n")
    second = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("NO\nYES")]))
    result = asyncio.run(judge_audit.audit("test9", model=second))
    assert result["decisions"] == 2 and result["agreement"] == 0.5
    assert [d["fact"] for d in result["disagreements"]] == [ANSWERABLE["key_facts"][0]]
    assert result["correctness"]["agent"] == {"judge": 1.0, "second_judge": 0.5}
    assert "| Q1 | agent |" in judge_audit.render(result)


def _record(system, correct, run=1, **extra):
    facts = [{"fact": f, "covered": i < correct} for i, f in enumerate(ANSWERABLE["key_facts"])]
    return {"id": "Q1", "system": system, "run": run, "abstained": False, "citations": [], "quotes": [], "error": None,
            "question": ANSWERABLE["question"], "answer": "It picks the transport.", "usage": {}, "latency_s": 10.0,
            "judgement": {"key_facts": facts, "claims": [], "contradicts_reference": False}, **extra}


def _write(records, questions=None, eval_dir=None):
    if questions:
        common.DATASET.write_text(json.dumps({"questions": questions}))
    out = common.results_dir("test9") / "answers.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_repeat_runs_are_averaged_per_question(eval_dirs):
    _write([_record("agent", 2, 1), _record("agent", 0, 2), _record("baseline", 1, 1), _record("baseline", 1, 2),
            _record("agent", 2, 3)])                                        # run 3 has no baseline: left out
    result = report.build_report("test9")
    assert result["runs"] == 2 and result["systems"]["agent"]["run_means"] == [1.0, 0.0]
    assert result["systems"]["agent"]["overall"]["correctness"]["n"] == 1   # two samples, one question
    assert result["comparisons"]["baseline"]["correctness_diff"] == 0.0


def test_latency_ignores_replays_and_rate_limit_waits(eval_dirs):
    _write([_record("agent", 2, 1, latency_s=0.1, replayed_calls=3), _record("agent", 2, 2, latency_s=70.0, rate_limit_wait_s=60.0)])
    overall = report.build_report("test9")["systems"]["agent"]["overall"]
    assert overall["latency_p50"] == 10.0 and overall["latency_n"] == 1


def test_changed_labels_are_reported_both_ways(eval_dirs):
    relabelled = {**ANSWERABLE, "relabelled_after_run": {"expected": "abstain", "reason": "x"}}
    declined = _record("baseline", 0) | {"abstained": True, "judgement": None}
    _write([_record("agent", 2), declined], [relabelled])
    result = report.build_report("test9")
    assert result["comparisons"]["baseline"]["correctness_diff"] == 1.0
    assert result["original_labels"]["comparisons"]["baseline"]["correctness_diff"] == -1.0
    assert "Under the original labels" in report.render(result)


def test_editing_a_question_withdraws_its_approval(eval_dirs, monkeypatch):
    monkeypatch.setattr(common, "EVAL_DIR", eval_dirs)
    assert common.unreviewed("test9") == ["Q1", "Q2"]
    (eval_dirs / "reviews").mkdir()
    (eval_dirs / "reviews" / "test9.json").write_text(json.dumps({
        "Q1": {"decision": "approve", "fingerprint": common.fingerprint(ANSWERABLE)},
        "Q2": {"decision": "reject", "fingerprint": common.fingerprint(UNANSWERABLE)}}))
    assert common.unreviewed("test9") == ["Q2"]
    common.DATASET.write_text(json.dumps({"questions": [{**ANSWERABLE, "key_facts": ["Something easier"]}, UNANSWERABLE]}))
    assert common.unreviewed("test9") == ["Q1", "Q2"]


def test_human_grades_are_compared_with_the_judge(eval_dirs, monkeypatch):
    from evals import review
    monkeypatch.setattr(common, "EVAL_DIR", eval_dirs)
    monkeypatch.setattr(review, "REVIEWS", eval_dirs / "reviews")
    _write([_record("agent", 2)])
    replies = iter(["y", "n"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    review.review_grades("test9", limit=5)
    result = review.agreement("test9")
    assert result["decisions"] == 2 and result["agreement"] == 0.5 and result["judge_too_lenient"] == 1


def test_a_result_file_never_mixes_models(eval_dirs):
    from evals import run_eval
    _write([_record("agent", 2, agent_model="google:other-model")])
    with pytest.raises(SystemExit, match="Mixing models"):
        asyncio.run(run_eval.run_split("test9", [ANSWERABLE], ("agent",), 1))


def test_claude_cli_judge_returns_structured_verdicts_and_reports_failures(monkeypatch):
    import asyncio

    import pytest

    from repo_assist import claude_cli
    from evals.judge import judge

    seen = {}

    async def fake_run(command, prompt):
        seen.update(command=command, prompt=prompt)
        return {"structured_output": {"key_facts": [{"fact": "f", "covered": True}], "claims": [],
                                      "contradicts_reference": False, "notes": "ok"}}

    monkeypatch.setattr(claude_cli, "_run", fake_run)
    question = {"question": "Q?", "reference_answer": "R", "key_facts": ["f"]}
    verdict = asyncio.run(judge(question, "A", [], model=claude_cli.resolve("claude-cli:some-model")))
    assert verdict.key_facts[0].covered
    assert "SYSTEM ANSWER:\nA" in seen["prompt"]
    assert seen["command"][seen["command"].index("--tools") + 1] == ""  # the judge can't look anything up
    assert claude_cli.resolve("google:x") == "google:x"
    with pytest.raises(claude_cli.ClaudeCliError, match="limit reached"):
        claude_cli.parse_reply('{"is_error": true, "result": "limit reached"}')
