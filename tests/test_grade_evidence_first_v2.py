"""Tests for hash-bound trace scoring and advance gates in grade_evidence_first_v2."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import grade_evidence_first_v2 as gv2

SHORT_QUOTE = "This passage directly states the documented parameter behavior."
OVERLENGTH_QUOTE = " ".join(f"word{i}" for i in range(1, 32))
PASSAGE_TEXT = f"{SHORT_QUOTE} {OVERLENGTH_QUOTE}"
V1_PROMPT = "Synthetic evidence-first v1 system prompt."
V2_PROMPT = "Synthetic evidence-first v2 system prompt."
CORPUS_ID = "sha256:synthetic-corpus"
CHUNKS_SHA = "synthetic-chunks-sha256"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _make_passages(case_id: str):
    return [
        {"chunk_id": f"{case_id}_c1", "text": PASSAGE_TEXT},
        {"chunk_id": f"{case_id}_c2", "text": f"Secondary passage for {case_id}."},
        {"chunk_id": f"{case_id}_c3", "text": f"Tertiary passage for {case_id}."},
    ]


def _default_passing_spec():
    """Return a 12-case synthetic spec where all advance-gate criteria pass with zero overlength."""
    specs = {}
    for cid in gv2.CASE_ORDER:
        if cid in ("B26", "B29", "B30"):
            reason = (
                "The documentation does not document stratify_ratio."
                if cid == "B29"
                else f"Missing evidence for {cid}."
            )
            specs[(cid, "v1")] = {
                "decision": "abstain",
                "answer": "",
                "abstention_reason": reason,
                "evidence": [],
                "claims_grounded": None,
                "is_complete": False,
                "abstention_justified": True,
                "abstention_complete": cid in ("B26", "B29"),
            }
            specs[(cid, "v2")] = {
                "decision": "abstain",
                "answer": "",
                "abstention_reason": reason,
                "evidence": [],
                "claims_grounded": None,
                "is_complete": False,
                "abstention_justified": True,
                "abstention_complete": cid in ("B26", "B29"),
            }
        elif cid in ("B13", "B17"):
            # Targeted false abstentions in v1 recovered to clean answers in v2
            specs[(cid, "v1")] = {
                "decision": "abstain",
                "answer": "",
                "abstention_reason": "No quote found.",
                "evidence": [],
                "claims_grounded": None,
                "is_complete": False,
                "abstention_justified": False,
                "abstention_complete": False,
            }
            specs[(cid, "v2")] = {
                "decision": "answer",
                "answer": f"Clean answer for {cid}.",
                "abstention_reason": "",
                "evidence": [{"chunk_id": f"{cid}_c1", "quote": SHORT_QUOTE}],
                "claims_grounded": True,
                "is_complete": True,
                "abstention_justified": None,
                "abstention_complete": None,
            }
        else:
            specs[(cid, "v1")] = {
                "decision": "answer",
                "answer": f"Clean answer for {cid}.",
                "abstention_reason": "",
                "evidence": [{"chunk_id": f"{cid}_c1", "quote": SHORT_QUOTE}],
                "claims_grounded": True,
                "is_complete": True,
                "abstention_justified": None,
                "abstention_complete": None,
            }
            specs[(cid, "v2")] = {
                "decision": "answer",
                "answer": f"Clean answer for {cid}.",
                "abstention_reason": "",
                "evidence": [{"chunk_id": f"{cid}_c1", "quote": SHORT_QUOTE}],
                "claims_grounded": True,
                "is_complete": True,
                "abstention_justified": None,
                "abstention_complete": None,
            }
    return specs


def _build_synthetic_run(tmp_root: Path, specs: dict, run_id: str = "synthetic-run"):
    bench_rel = "benchmarks/synthetic.json"
    bench_path = tmp_root / bench_rel
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_cases = [
        {
            "id": cid,
            "question": f"Question for {cid}?",
            "corpus_id": CORPUS_ID,
            "answerable": cid not in gv2.EXPECTED_ABSTAIN,
            "reference_answer": f"Reference for {cid}",
            "required_claims": [f"Claim for {cid}"],
            "forbidden_claims": [],
            "absence_reason": None if cid not in gv2.EXPECTED_ABSTAIN else f"Missing {cid}",
        }
        for cid in gv2.CASE_ORDER
    ]
    bench_bytes = (json.dumps(bench_cases, indent=2) + "\n").encode("utf-8")
    bench_path.write_bytes(bench_bytes)
    bench_sha = _sha256_bytes(bench_bytes)

    run_dir = tmp_root / "runs" / "generation" / "evidence_first_v2" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    prompts = {
        "v1": {
            "prompt_version": "evidence-first-v1",
            "sha256": _sha256_text(V1_PROMPT),
            "source": "synthetic",
        },
        "v2": {
            "prompt_version": "evidence-first-v2",
            "sha256": _sha256_text(V2_PROMPT),
            "source": "synthetic",
        },
    }
    prompt_texts = {"v1": V1_PROMPT, "v2": V2_PROMPT}

    frozen_cases = []
    sealed_map = {"seed": "fixed", "created_at": "2026-11-26T00:00:00+00:00", "map": {}}
    annotations = []

    for cid, bcase in zip(gv2.CASE_ORDER, bench_cases):
        passages = _make_passages(cid)
        frozen_cases.append({
            "case_id": cid,
            "benchmark_path": bench_rel,
            "benchmark_sha256": bench_sha,
            "benchmark_case": bcase,
            "corpus_id": CORPUS_ID,
            "chunks_sha256": CHUNKS_SHA,
            "passages": passages,
        })
        user_content = json.dumps({"question": bcase["question"], "passages": passages})
        for idx, arm in enumerate(gv2.ARMS):
            spec = specs[(cid, arm)]
            arm_dir = run_dir / cid / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            req_payload = {
                "model": "qwen3:4b",
                "messages": [
                    {"role": "system", "content": prompt_texts[arm]},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
                "think": False,
                "options": {"num_ctx": 4096, "num_predict": 512, "temperature": 0},
            }
            req_raw = json.dumps(req_payload).encode("utf-8")
            (arm_dir / "request.raw.json").write_bytes(req_raw)

            if spec.get("transport_failure"):
                trace_sha = None
                (arm_dir / "attempt.json").write_text(
                    json.dumps({
                        "case_id": cid,
                        "arm": arm,
                        "status": "transport_failure",
                        "request_sha256": _sha256_bytes(req_raw),
                        "elapsed_seconds": 1.25,
                    }),
                    encoding="utf-8",
                )
                is_sub = False
            else:
                if "raw_content" in spec:
                    content = spec["raw_content"]
                    is_sub = False
                else:
                    reply_obj = {
                        "evidence": spec["evidence"],
                        "decision": spec["decision"],
                        "answer": spec["answer"],
                        "abstention_reason": spec["abstention_reason"],
                    }
                    content = json.dumps(reply_obj)
                    is_sub = bool(
                        spec["decision"] == "answer" and str(spec["answer"]).strip()
                    )
                resp_obj = {
                    "model": "qwen3:4b",
                    "message": {"role": "assistant", "content": content},
                    "done": True,
                    "done_reason": spec.get("done_reason", "stop"),
                }
                if "input_tokens" in spec:
                    if spec["input_tokens"] is not None:
                        resp_obj["prompt_eval_count"] = spec["input_tokens"]
                else:
                    resp_obj["prompt_eval_count"] = 100
                if "output_tokens" in spec:
                    if spec["output_tokens"] is not None:
                        resp_obj["eval_count"] = spec["output_tokens"]
                else:
                    resp_obj["eval_count"] = 25

                trace = {
                    "case_id": cid,
                    "k": 3,
                    "corpus_id": CORPUS_ID,
                    "prompt_version": prompts[arm]["prompt_version"],
                    "request": req_payload,
                    "response": resp_obj,
                    "elapsed_seconds": 2.0,
                    "provenance": {
                        "generation": "fresh",
                        "arm": arm,
                        "benchmark_path": bench_rel,
                        "benchmark_sha256": bench_sha,
                        "chunks_sha256": CHUNKS_SHA,
                        "system_prompt_sha256": prompts[arm]["sha256"],
                    },
                }
                trace_bytes = (json.dumps(trace, indent=2) + "\n").encode("utf-8")
                (arm_dir / "trace.json").write_bytes(trace_bytes)
                trace_sha = _sha256_bytes(trace_bytes)
                (arm_dir / "attempt.json").write_text(
                    json.dumps({"case_id": cid, "arm": arm, "status": "ok"}),
                    encoding="utf-8",
                )

            anon_id = f"{cid}-{'A' if idx == 0 else 'B'}"
            sealed_map["map"][anon_id] = {"case_id": cid, "arm": arm}
            annotations.append({
                "anonymous_id": anon_id,
                "case_id": cid,
                "trace_sha256": trace_sha,
                "benchmark_sha256": bench_sha,
                "substantive_answer": is_sub,
                "claims_grounded": spec.get("claims_grounded"),
                "is_complete": spec.get("is_complete", False),
                "missing_claims": [],
                "unsupported_claims": [],
                "abstention_justified": spec.get("abstention_justified"),
                "abstention_complete": spec.get("abstention_complete"),
                "missing_rubric_claims": [],
                "notes": "synthetic",
            })

    (run_dir / "verification.json").write_text(
        json.dumps({"status": "passed", "frozen_cases": frozen_cases}, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "run_id": run_id,
            "model": "qwen3:4b",
            "model_digest": "synthetic-digest",
            "ollama_version": "0.40.10",
            "settings": {"num_ctx": 4096, "num_predict": 512, "temperature": 0},
            "prompts": prompts,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    sealed_bytes = (json.dumps(sealed_map, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (blind_dir / "sealed_map.json").write_bytes(sealed_bytes)
    (blind_dir / "sealed_map.sha256").write_text(_sha256_bytes(sealed_bytes) + "\n", encoding="utf-8")

    ann_path = tmp_root / "semantic-audits" / "synthetic.json"
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    ann_path.write_text(
        json.dumps({"run_id": run_id, "annotations": annotations}, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir, ann_path, bench_path


def _score_quiet(run_dir, ann_path, out_path, project_root):
    with redirect_stdout(io.StringIO()):
        return gv2.score(run_dir, ann_path, output_path=out_path, project_root=project_root)


class TestGradeEvidenceFirstV2(unittest.TestCase):
    def test_tampered_attempt_json_does_not_affect_trace_bound_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, ann_path, _ = _build_synthetic_run(root, _default_passing_spec())
            baseline = _score_quiet(run_dir, ann_path, root / "out1.json", root)

            # Mutate attempt.json with bogus decision, errors, overlength quotes, and tokens
            (run_dir / "B01" / "v2" / "attempt.json").write_text(
                json.dumps({
                    "decision": "abstain",
                    "answer": "",
                    "audit_errors": ["Bogus error"],
                    "quote_checks": [{"violates_under_30_words": True, "word_count": 99}],
                    "input_tokens": 999999,
                    "output_tokens": 888888,
                }),
                encoding="utf-8",
            )
            tampered = _score_quiet(run_dir, ann_path, root / "out2.json", root)

            self.assertEqual(baseline["arms"], tampered["arms"])
            self.assertEqual(baseline["gate"], tampered["gate"])

    def test_zero_control_overlength_gate_fails_when_v2_adds_overlength(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = _default_passing_spec()
            specs[("B05", "v2")]["evidence"] = [{"chunk_id": "B05_c1", "quote": OVERLENGTH_QUOTE}]
            run_dir, ann_path, _ = _build_synthetic_run(root, specs)
            report = _score_quiet(run_dir, ann_path, root / "out.json", root)

            self.assertEqual(report["arms"]["v1"]["summary"]["overlength_cases"], 0)
            self.assertEqual(report["arms"]["v2"]["summary"]["overlength_cases"], 1)
            self.assertEqual(report["gate"]["overlength_rule"], "fail")
            self.assertFalse(report["gate"]["advance"])

    def test_zero_control_overlength_gate_passes_when_both_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, ann_path, _ = _build_synthetic_run(root, _default_passing_spec())
            report = _score_quiet(run_dir, ann_path, root / "out.json", root)

            self.assertEqual(report["arms"]["v1"]["summary"]["overlength_cases"], 0)
            self.assertEqual(report["arms"]["v2"]["summary"]["overlength_cases"], 0)
            self.assertEqual(report["gate"]["overlength_rule"], "pass")
            self.assertTrue(report["gate"]["advance"])

    def test_nonzero_control_overlength_gate_requires_strict_decrease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs_pass = _default_passing_spec()
            specs_pass[("B05", "v1")]["evidence"] = [{"chunk_id": "B05_c1", "quote": OVERLENGTH_QUOTE}]
            specs_pass[("B28", "v1")]["evidence"] = [{"chunk_id": "B28_c1", "quote": OVERLENGTH_QUOTE}]
            specs_pass[("B05", "v2")]["evidence"] = [{"chunk_id": "B05_c1", "quote": OVERLENGTH_QUOTE}]
            run_dir_p, ann_p, _ = _build_synthetic_run(root / "p", specs_pass)
            rep_pass = _score_quiet(run_dir_p, ann_p, root / "p" / "out.json", root / "p")
            self.assertEqual(rep_pass["gate"]["overlength_rule"], "pass")

            specs_fail = _default_passing_spec()
            specs_fail[("B05", "v1")]["evidence"] = [{"chunk_id": "B05_c1", "quote": OVERLENGTH_QUOTE}]
            specs_fail[("B28", "v1")]["evidence"] = [{"chunk_id": "B28_c1", "quote": OVERLENGTH_QUOTE}]
            specs_fail[("B05", "v2")]["evidence"] = [{"chunk_id": "B05_c1", "quote": OVERLENGTH_QUOTE}]
            specs_fail[("B28", "v2")]["evidence"] = [{"chunk_id": "B28_c1", "quote": OVERLENGTH_QUOTE}]
            run_dir_f, ann_f, _ = _build_synthetic_run(root / "f", specs_fail)
            rep_fail = _score_quiet(run_dir_f, ann_f, root / "f" / "out.json", root / "f")
            self.assertEqual(rep_fail["gate"]["overlength_rule"], "fail")
            self.assertFalse(rep_fail["gate"]["advance"])

    def test_hash_and_provenance_mismatches_rejected(self):
        mutations = [
            "altered_trace",
            "altered_benchmark",
            "altered_system_prompt",
            "wrong_run_id",
            "wrong_case_id",
            "wrong_substantive_answer",
            "missing_trace_ok_attempt",
        ]
        for mode in mutations:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir, ann_path, bench_path = _build_synthetic_run(root, _default_passing_spec())
                if mode == "altered_trace":
                    p = run_dir / "B01" / "v1" / "trace.json"
                    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
                elif mode == "altered_benchmark":
                    bench_path.write_text(bench_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
                elif mode == "altered_system_prompt":
                    p = run_dir / "B01" / "v1" / "trace.json"
                    data = json.loads(p.read_text(encoding="utf-8"))
                    data["request"]["messages"][0]["content"] = "Tampered system prompt."
                    new_bytes = json.dumps(data).encode("utf-8")
                    p.write_bytes(new_bytes)
                    # Even if annotation hash is updated to match tampered trace, prompt hash check rejects it
                    ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    for a in ann["annotations"]:
                        if a["anonymous_id"] == "B01-A":
                            a["trace_sha256"] = _sha256_bytes(new_bytes)
                    ann_path.write_text(json.dumps(ann), encoding="utf-8")
                elif mode == "wrong_run_id":
                    ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    ann["run_id"] = "other-run"
                    ann_path.write_text(json.dumps(ann), encoding="utf-8")
                elif mode == "wrong_case_id":
                    ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    ann["annotations"][0]["case_id"] = "B99"
                    ann_path.write_text(json.dumps(ann), encoding="utf-8")
                elif mode == "wrong_substantive_answer":
                    ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    ann["annotations"][0]["substantive_answer"] = not ann["annotations"][0]["substantive_answer"]
                    ann_path.write_text(json.dumps(ann), encoding="utf-8")
                elif mode == "missing_trace_ok_attempt":
                    (run_dir / "B01" / "v1" / "trace.json").unlink()

                with self.assertRaises(SystemExit):
                    _score_quiet(run_dir, ann_path, root / "out.json", root)

    def test_transport_failure_unparseable_and_invalid_substantive_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = _default_passing_spec()
            # Transport failure on answerable case B13 (v2): not invalid_output, not false_abstention, tokens missing
            specs[("B13", "v2")] = {
                "transport_failure": True,
                "claims_grounded": None,
                "is_complete": False,
                "abstention_justified": None,
                "abstention_complete": None,
            }
            # Unparseable JSON on answerable case B17 (v2): invalid_output + unparseable, not substantive, not false_abstention
            specs[("B17", "v2")] = {
                "raw_content": "{not valid json",
                "input_tokens": None,
                "output_tokens": 10,
                "claims_grounded": None,
                "is_complete": False,
                "abstention_justified": None,
                "abstention_complete": None,
            }
            # Invalid substantive answer on B21 (v2): quote absent from passage -> inside substantive & selective_error
            specs[("B21", "v2")] = {
                "decision": "answer",
                "answer": "Substantive answer with fabricated quote.",
                "abstention_reason": "",
                "evidence": [{"chunk_id": "B21_c1", "quote": "This quote does not appear in passage."}],
                "claims_grounded": True,
                "is_complete": True,
                "abstention_justified": None,
                "abstention_complete": None,
            }

            run_dir, ann_path, _ = _build_synthetic_run(root, specs)
            report = _score_quiet(run_dir, ann_path, root / "out.json", root)
            v2_sum = report["arms"]["v2"]["summary"]
            v2_cases = report["arms"]["v2"]["cases"]

            self.assertEqual(v2_sum["transport_failures"], 1)
            self.assertEqual(v2_sum["unparseable_invalid_attempts"], 1)
            self.assertEqual(v2_sum["invalid_outputs"], 2)  # B17 unparseable + B21 quote mismatch
            self.assertEqual(v2_sum["substantive_answers"], 7)  # 9 expected answers - B13 - B17
            self.assertEqual(v2_sum["false_abstentions"], 0)  # neither B13 nor B17 counted as false abstention
            self.assertEqual(v2_sum["selective_error_count"], 1)  # B21
            self.assertEqual(v2_sum["selective_error"], "1/7")
            self.assertEqual(v2_sum["content_errors"], 0)
            self.assertEqual(v2_sum["protocol_violations_in_answers"], 1)
            self.assertEqual(v2_cases["B13"]["quote_status"], "NO_QUOTES")
            self.assertEqual(v2_cases["B26"]["quote_status"], "NO_QUOTES")
            self.assertEqual(v2_cases["B21"]["quote_status"], "MISMATCH")
            self.assertEqual(v2_sum["input_tokens_missing"], 2)  # B13 transport + B17 None
            self.assertIsNone(v2_sum["input_tokens_total"])
            self.assertEqual(v2_sum["output_tokens_missing"], 1)  # B13 transport
            self.assertIsNone(v2_sum["output_tokens_total"])

    def test_completeness_counts_answers_and_abstentions_separately_and_handles_zero_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = _default_passing_spec()
            # Make every v1 case abstain, with 2 complete abstentions (B26, B29)
            for cid in gv2.CASE_ORDER:
                specs[(cid, "v1")] = {
                    "decision": "abstain",
                    "answer": "",
                    "abstention_reason": f"Abstaining on {cid}.",
                    "evidence": [],
                    "claims_grounded": None,
                    "is_complete": False,
                    "abstention_justified": cid in gv2.EXPECTED_ABSTAIN,
                    "abstention_complete": cid in ("B26", "B29"),
                }
            run_dir, ann_path, _ = _build_synthetic_run(root, specs)
            report = _score_quiet(run_dir, ann_path, root / "out.json", root)
            v1_sum = report["arms"]["v1"]["summary"]

            self.assertEqual(v1_sum["substantive_answers"], 0)
            self.assertEqual(v1_sum["complete_answers"], 0)
            self.assertEqual(v1_sum["complete_abstentions"], 2)
            self.assertEqual(v1_sum["complete_responses"], 2)
            self.assertEqual(v1_sum["completeness"], "2/12")
            self.assertEqual(v1_sum["selective_error"], "undefined (no substantive answers)")
            self.assertEqual(v1_sum["content_error_rate"], "undefined (no substantive answers)")

    def test_real_saved_run_scores_from_hash_bound_traces(self):
        run_dir = ROOT / "runs" / "generation" / "evidence_first_v2" / "20261126T135939902519Z"
        ann_path = ROOT / "semantic-audits" / "evidence-first-v2-dev-20261126.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "score_v2_test.json"
            report = _score_quiet(run_dir, ann_path, out_path, ROOT)
            self.assertTrue(out_path.exists())

            self.assertEqual(report["scorer_version"], "2")
            self.assertEqual(report["scored_from"], "hash_bound_traces")
            self.assertEqual(
                report["annotations_path"],
                "semantic-audits/evidence-first-v2-dev-20261126.json",
            )

            v1 = report["arms"]["v1"]["summary"]
            self.assertEqual(v1["complete_answers"], 2)
            self.assertEqual(v1["complete_abstentions"], 2)
            self.assertEqual(v1["complete_responses"], 4)
            self.assertEqual(v1["completeness"], "4/12")
            self.assertEqual(v1["content_errors"], 1)
            self.assertEqual(v1["protocol_violations_in_answers"], 1)
            self.assertEqual(v1["protocol_violations_all"], 1)
            self.assertEqual(v1["selective_error"], "1/3")
            self.assertEqual(v1["input_tokens_total"], 13020)
            self.assertEqual(v1["output_tokens_total"], 1464)

            v2 = report["arms"]["v2"]["summary"]
            self.assertEqual(v2["complete_answers"], 5)
            self.assertEqual(v2["complete_abstentions"], 0)
            self.assertEqual(v2["complete_responses"], 5)
            self.assertEqual(v2["completeness"], "5/12")
            self.assertEqual(v2["content_errors"], 6)
            self.assertEqual(v2["protocol_violations_in_answers"], 4)
            self.assertEqual(v2["protocol_violations_all"], 5)
            self.assertEqual(v2["selective_error"], "7/11")
            self.assertEqual(v2["input_tokens_total"], 14136)
            self.assertEqual(v2["output_tokens_total"], 3700)

            gate = report["gate"]
            self.assertEqual(
                gate["control_reproduced_targeted_false_abstentions"],
                ["B13", "B17", "B21", "B22"],
            )
            self.assertEqual(gate["control_complete_abstentions"], ["B26", "B29"])
            self.assertFalse(gate["control_complete_abstentions_preserved"])
            self.assertEqual(gate["overlength_rule"], "fail")
            self.assertFalse(gate["advance"])


if __name__ == "__main__":
    unittest.main()
