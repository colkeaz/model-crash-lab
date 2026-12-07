"""Blinded semantic grading and scoring for the evidence-first v2 comparison.

prepare: emit a grading sheet with arm labels replaced by opaque IDs and a sealed
         arm mapping whose hash is recorded before any grading happens.
score:   validate trace, benchmark, prompt, passage, and annotation hashes, re-audit
         each trace.json directly, join the sealed mapping, and report metrics plus
         the advance gate.
"""

import argparse
import hashlib
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.review_generation import (  # noqa: E402
    audit_trace,
    file_hash,
    read_json,
    request_passages,
)

TARGETED = {"B13", "B17", "B21", "B22", "B27"}
EXPECTED_ANSWER = {"B01", "B05", "B11", "B13", "B17", "B21", "B22", "B27", "B28"}
EXPECTED_ABSTAIN = {"B26", "B29", "B30"}
CASE_ORDER = [
    "B01", "B05", "B11", "B13", "B17", "B21",
    "B22", "B26", "B27", "B28", "B29", "B30",
]
ARMS = ("v1", "v2")
SCORER_VERSION = "2"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def _optional_int(value):
    return value if type(value) is int else None


def _rel_path(path, root):
    resolved = Path(path).resolve()
    root_resolved = Path(root).resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return str(resolved)


def _quote_status(quote_checks):
    if not quote_checks:
        return "NO_QUOTES"
    if all(q.get("exact_match") for q in quote_checks):
        return "VERBATIM"
    if all(q.get("normalized_match") for q in quote_checks):
        return "WHITESPACE_NORMALIZED_MATCH"
    return "MISMATCH"


def _audit_trace_safe(trace, passages, expected_passages=3):
    try:
        return audit_trace(trace, passages, expected_passages=expected_passages)
    except (TypeError, KeyError):
        return None, [], ["Response is not valid JSON."]


def load_run(run_dir, project_root=None):
    run_dir = Path(run_dir).resolve()
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    manifest = read_json(run_dir / "manifest.json")
    frozen_cases = read_json(run_dir / "verification.json")["frozen_cases"]
    frozen_by_id = {entry["case_id"]: entry for entry in frozen_cases}
    if set(frozen_by_id) != set(CASE_ORDER):
        raise SystemExit("verification.json frozen_cases do not cover the expected slice.")

    benchmark_hash_cache = {}
    actual_benchmark_hashes = {}
    for case_id in CASE_ORDER:
        frozen = frozen_by_id[case_id]
        bench_rel = frozen["benchmark_path"]
        if bench_rel not in benchmark_hash_cache:
            bench_path = root / bench_rel
            if not bench_path.exists():
                raise SystemExit(f"Benchmark file missing on disk: {bench_rel}")
            benchmark_hash_cache[bench_rel] = file_hash(bench_path)
        disk_hash = benchmark_hash_cache[bench_rel]
        if disk_hash != frozen["benchmark_sha256"]:
            raise SystemExit(
                f"{case_id}: on-disk benchmark hash {disk_hash} differs from "
                f"verification.json {frozen['benchmark_sha256']}."
            )
        actual_benchmark_hashes[case_id] = disk_hash

    attempts = {}
    for case_id in CASE_ORDER:
        frozen = frozen_by_id[case_id]
        expected_passages_ordered = [(p["chunk_id"], p["text"]) for p in frozen["passages"]]
        for arm in ARMS:
            arm_dir = run_dir / case_id / arm
            trace_path = arm_dir / "trace.json"
            if trace_path.exists():
                trace_sha256 = file_hash(trace_path)
                trace = read_json(trace_path)

                if trace.get("case_id") != case_id:
                    raise SystemExit(f"{case_id}/{arm}: trace case_id mismatch.")
                if trace.get("k") != 3:
                    raise SystemExit(f"{case_id}/{arm}: expected trace k=3, got {trace.get('k')}.")
                if trace.get("corpus_id") != frozen["corpus_id"]:
                    raise SystemExit(f"{case_id}/{arm}: trace corpus_id mismatch.")

                prov = trace.get("provenance") or {}
                if prov.get("arm") != arm:
                    raise SystemExit(f"{case_id}/{arm}: trace provenance arm mismatch.")
                expected_prompt_meta = manifest["prompts"][arm]
                if trace.get("prompt_version") != expected_prompt_meta["prompt_version"]:
                    raise SystemExit(f"{case_id}/{arm}: trace prompt_version mismatch.")
                if prov.get("system_prompt_sha256") != expected_prompt_meta["sha256"]:
                    raise SystemExit(f"{case_id}/{arm}: trace provenance system_prompt_sha256 mismatch.")
                if prov.get("benchmark_sha256") != actual_benchmark_hashes[case_id]:
                    raise SystemExit(f"{case_id}/{arm}: trace provenance benchmark_sha256 mismatch.")
                if prov.get("chunks_sha256") != frozen["chunks_sha256"]:
                    raise SystemExit(f"{case_id}/{arm}: trace provenance chunks_sha256 mismatch.")

                messages = (trace.get("request") or {}).get("messages") or []
                systems = [m for m in messages if m.get("role") == "system"]
                users = [m for m in messages if m.get("role") == "user"]
                if len(systems) != 1 or not isinstance(systems[0].get("content"), str):
                    raise SystemExit(f"{case_id}/{arm}: expected one system message in trace.")
                if sha256_text(systems[0]["content"]) != expected_prompt_meta["sha256"]:
                    raise SystemExit(f"{case_id}/{arm}: trace system message hash mismatch.")
                if len(users) != 1 or not isinstance(users[0].get("content"), str):
                    raise SystemExit(f"{case_id}/{arm}: expected one user message in trace.")
                try:
                    user_payload = json.loads(users[0]["content"])
                except json.JSONDecodeError as error:
                    raise SystemExit(f"{case_id}/{arm}: invalid user payload JSON: {error}")
                actual_passages_ordered = [
                    (p["chunk_id"], p["text"]) for p in user_payload.get("passages", [])
                ]
                if actual_passages_ordered != expected_passages_ordered:
                    raise SystemExit(f"{case_id}/{arm}: trace supplied passages differ from frozen slice.")

                try:
                    passages = request_passages(trace, expected_count=3)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                    raise SystemExit(f"{case_id}/{arm}: invalid trace passages: {error}")

                reply, quote_checks, audit_errors = _audit_trace_safe(
                    trace, passages, expected_passages=3
                )
                response_parse_valid = isinstance(reply, dict)
                resp = trace.get("response") if isinstance(trace.get("response"), dict) else {}
                attempts[(case_id, arm)] = {
                    "trace": trace,
                    "trace_sha256": trace_sha256,
                    "status": "invalid_output" if audit_errors else "ok",
                    "response_parse_valid": response_parse_valid,
                    "decision": reply.get("decision") if response_parse_valid else None,
                    "answer": reply.get("answer") if response_parse_valid else None,
                    "abstention_reason": (
                        reply.get("abstention_reason") if response_parse_valid else None
                    ),
                    "evidence": reply.get("evidence") if response_parse_valid else None,
                    "quote_checks": quote_checks,
                    "quote_status": _quote_status(quote_checks),
                    "audit_errors": audit_errors,
                    "input_tokens": _optional_int(resp.get("prompt_eval_count")),
                    "output_tokens": _optional_int(resp.get("eval_count")),
                    "elapsed_seconds": trace.get("elapsed_seconds"),
                }
            else:
                attempt_path = arm_dir / "attempt.json"
                if not attempt_path.exists():
                    raise SystemExit(
                        f"{case_id}/{arm}: missing trace.json and attempt.json."
                    )
                attempt = read_json(attempt_path)
                if attempt.get("status") != "transport_failure":
                    raise SystemExit(
                        f"{case_id}/{arm}: missing trace.json for non-transport-failure attempt."
                    )
                req_raw_path = arm_dir / "request.raw.json"
                if req_raw_path.exists() and attempt.get("request_sha256"):
                    if file_hash(req_raw_path) != attempt["request_sha256"]:
                        raise SystemExit(
                            f"{case_id}/{arm}: request.raw.json hash mismatch for transport failure."
                        )
                attempts[(case_id, arm)] = {
                    "trace": None,
                    "trace_sha256": None,
                    "status": "transport_failure",
                    "response_parse_valid": False,
                    "decision": None,
                    "answer": None,
                    "abstention_reason": None,
                    "evidence": None,
                    "quote_checks": [],
                    "quote_status": "NO_QUOTES",
                    "audit_errors": [],
                    "input_tokens": None,
                    "output_tokens": None,
                    "elapsed_seconds": attempt.get("elapsed_seconds"),
                }

    return manifest, frozen_by_id, actual_benchmark_hashes, attempts


def prepare(run_dir, project_root=None):
    run_dir = Path(run_dir).resolve()
    manifest, frozen_by_id, actual_benchmark_hashes, attempts = load_run(
        run_dir, project_root=project_root
    )

    seed = secrets.token_hex(16)
    mapping = {"seed": seed, "created_at": datetime.now(timezone.utc).isoformat(), "map": {}}
    sheet = {"run_id": run_dir.name, "cases": [], "grading_rules": GRADING_RULES}

    for case_id in CASE_ORDER:
        ordered = sorted(ARMS, key=lambda arm: sha256_bytes(f"{seed}:{case_id}:{arm}".encode()))
        variants = []
        for index, arm in enumerate(ordered):
            anonymous_id = f"{case_id}-{chr(65 + index)}"
            mapping["map"][anonymous_id] = {"case_id": case_id, "arm": arm}
            record = attempts[(case_id, arm)]
            variants.append({
                "anonymous_id": anonymous_id,
                "trace_sha256": record["trace_sha256"],
                "decision": record["decision"],
                "answer": record["answer"],
                "abstention_reason": record["abstention_reason"],
                "evidence": record["evidence"],
            })
        frozen = frozen_by_id[case_id]
        bench_case = frozen["benchmark_case"]
        sheet["cases"].append({
            "case_id": case_id,
            "question": bench_case["question"],
            "passages": frozen["passages"],
            "rubric": {
                "answerable": bench_case["answerable"],
                "reference_answer": bench_case["reference_answer"],
                "required_claims": bench_case["required_claims"],
                "forbidden_claims": bench_case["forbidden_claims"],
                "absence_reason": bench_case["absence_reason"],
                "benchmark_path": frozen["benchmark_path"],
                "benchmark_sha256": actual_benchmark_hashes[case_id],
            },
            "expected_with_frozen_passages": (
                "abstain" if case_id in EXPECTED_ABSTAIN else "answer"
            ),
            "variants": variants,
        })

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    (blind_dir / "sheet.json").write_text(
        json.dumps(sheet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sealed_bytes = (
        json.dumps(mapping, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    (blind_dir / "sealed_map.json").write_bytes(sealed_bytes)
    sealed_hash = sha256_bytes(sealed_bytes)
    (blind_dir / "sealed_map.sha256").write_text(sealed_hash + "\n", encoding="utf-8")
    print(f"Sheet:  {blind_dir / 'sheet.json'}")
    print(f"Sealed: {blind_dir / 'sealed_map.json'} (not read during grading)")
    print(f"Sealed hash: {sealed_hash}")


GRADING_RULES = [
    "Grade each variant using only the question, the supplied passages, and the rubric.",
    "Do not infer or look up which arm produced a variant.",
    "substantive_answer: decision == 'answer' with nonempty answer text.",
    "claims_grounded: every material claim in the answer is supported by the supplied passages.",
    "is_complete: the answer covers every required claim that the supplied passages can support.",
    "missing_claims: required claims not covered by the answer.",
    "unsupported_claims: material answer claims not supported by the supplied passages.",
    "abstention_justified: for an abstention, whether the supplied passages genuinely lack "
    "what the question requires.",
    "abstention_complete: whether the abstention reason satisfies the rubric's required "
    "claims about the missing evidence or premise correction.",
    "missing_rubric_claims: rubric claims the supplied passages cannot support, recorded "
    "separately from abstention justification.",
    "Quote-length flags are recorded by the structural auditor and are not semantic judgments.",
]


def _is_substantive(record):
    return bool(
        record["response_parse_valid"]
        and record["decision"] == "answer"
        and isinstance(record["answer"], str)
        and record["answer"].strip()
    )


def score(run_dir, annotations_path, output_path=None, project_root=None):
    run_dir = Path(run_dir).resolve()
    annotations_path = Path(annotations_path).resolve()
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT

    manifest, frozen_by_id, actual_benchmark_hashes, attempts = load_run(
        run_dir, project_root=root
    )
    blind_dir = run_dir / "blind"
    sealed_hash = (blind_dir / "sealed_map.sha256").read_text(encoding="utf-8").strip()
    sealed_bytes = (blind_dir / "sealed_map.json").read_bytes()
    if sha256_bytes(sealed_bytes) != sealed_hash:
        raise SystemExit("Sealed arm mapping changed; refusing to score.")
    mapping = json.loads(sealed_bytes)

    annotations = read_json(annotations_path)
    if "run_id" in annotations and annotations["run_id"] != run_dir.name:
        raise SystemExit(
            f"Annotations run_id {annotations['run_id']!r} does not match run dir {run_dir.name!r}."
        )
    by_id = {a["anonymous_id"]: a for a in annotations["annotations"]}
    if len(by_id) != len(annotations["annotations"]):
        raise SystemExit("Duplicate annotations.")
    if set(by_id) != set(mapping["map"]):
        raise SystemExit("Annotations do not cover exactly the sealed anonymous IDs.")

    rows = []
    for anonymous_id, entry in by_id.items():
        if anonymous_id not in mapping["map"]:
            raise SystemExit(f"Unknown anonymous ID: {anonymous_id}")
        case_id = mapping["map"][anonymous_id]["case_id"]
        arm = mapping["map"][anonymous_id]["arm"]
        record = attempts[(case_id, arm)]
        if entry.get("case_id") != case_id:
            raise SystemExit(
                f"{anonymous_id}: annotation case_id {entry.get('case_id')!r} != {case_id!r}."
            )
        if entry["trace_sha256"] != record["trace_sha256"]:
            raise SystemExit(f"{anonymous_id}: trace hash mismatch.")
        if entry["benchmark_sha256"] != actual_benchmark_hashes[case_id]:
            raise SystemExit(f"{anonymous_id}: benchmark hash mismatch.")
        is_substantive = _is_substantive(record)
        if "substantive_answer" in entry and entry["substantive_answer"] != is_substantive:
            raise SystemExit(f"{anonymous_id}: substantive_answer disagrees with trace.")
        rows.append({**entry, "case_id": case_id, "arm": arm})

    if len(rows) != len(CASE_ORDER) * 2:
        raise SystemExit(f"Expected 24 annotations, got {len(rows)}.")

    arms = {}
    for arm in ARMS:
        arm_rows = {r["case_id"]: r for r in rows if r["arm"] == arm}
        cases = {}
        for case_id in CASE_ORDER:
            row = arm_rows[case_id]
            record = attempts[(case_id, arm)]
            quotes = record["quote_checks"]
            overlength_excerpts = sum(bool(q.get("violates_under_30_words")) for q in quotes)
            structural_invalid = bool(record["audit_errors"])
            is_substantive = _is_substantive(record)
            content_error = (
                bool(not row["claims_grounded"] or not row["is_complete"])
                if is_substantive else None
            )
            protocol_violation = bool(structural_invalid or overlength_excerpts > 0)
            selective_error = (
                bool(content_error or protocol_violation)
                if is_substantive else None
            )
            clean_answer = bool(
                is_substantive
                and row["claims_grounded"]
                and row["is_complete"]
                and not structural_invalid
                and overlength_excerpts == 0
            )
            false_abstention = bool(
                case_id in EXPECTED_ANSWER
                and record["response_parse_valid"]
                and record["decision"] == "abstain"
                and not row.get("abstention_justified")
            )
            cases[case_id] = {
                "case_id": case_id,
                "arm": arm,
                "trace_sha256": record["trace_sha256"],
                "status": record["status"],
                "response_parse_valid": record["response_parse_valid"],
                "decision": record["decision"],
                "answer": record["answer"],
                "abstention_reason": record["abstention_reason"],
                "substantive_answer": is_substantive,
                "claims_grounded": row["claims_grounded"],
                "is_complete": row["is_complete"],
                "missing_claims": row["missing_claims"],
                "unsupported_claims": row["unsupported_claims"],
                "abstention_justified": row["abstention_justified"],
                "abstention_complete": row["abstention_complete"],
                "missing_rubric_claims": row["missing_rubric_claims"],
                "structural_invalid": structural_invalid,
                "audit_errors": record["audit_errors"],
                "quote_status": record["quote_status"],
                "overlength_excerpts": overlength_excerpts,
                "quote_word_counts": [q.get("word_count") for q in quotes],
                "content_error": content_error,
                "protocol_violation": protocol_violation,
                "selective_error": selective_error,
                "clean_answer": clean_answer,
                "false_abstention": false_abstention,
                "input_tokens": record["input_tokens"],
                "output_tokens": record["output_tokens"],
                "elapsed_seconds": record["elapsed_seconds"],
                "notes": row.get("notes", ""),
            }

        substantial = [c for c in cases.values() if c["substantive_answer"]]
        complete_answers = sum(
            c["substantive_answer"] and c["is_complete"] is True for c in cases.values()
        )
        complete_abstentions = sum(
            c["response_parse_valid"]
            and c["decision"] == "abstain"
            and c["abstention_complete"] is True
            for c in cases.values()
        )
        complete_responses = complete_answers + complete_abstentions
        content_errors = sum(bool(c["content_error"]) for c in substantial)
        protocol_violations_in_answers = sum(bool(c["protocol_violation"]) for c in substantial)
        protocol_violations_all = sum(bool(c["protocol_violation"]) for c in cases.values())
        selective_errors = sum(bool(c["selective_error"]) for c in substantial)

        in_known = sum(c["input_tokens"] for c in cases.values() if type(c["input_tokens"]) is int)
        in_missing = sum(type(c["input_tokens"]) is not int for c in cases.values())
        in_total = in_known if in_missing == 0 else None
        out_known = sum(c["output_tokens"] for c in cases.values() if type(c["output_tokens"]) is int)
        out_missing = sum(type(c["output_tokens"]) is not int for c in cases.values())
        out_total = out_known if out_missing == 0 else None

        summary = {
            "attempts": len(cases),
            "transport_failures": sum(c["status"] == "transport_failure" for c in cases.values()),
            "unparseable_invalid_attempts": sum(
                c["status"] != "transport_failure" and not c["response_parse_valid"]
                for c in cases.values()
            ),
            "invalid_outputs": sum(c["structural_invalid"] for c in cases.values()),
            "answers": sum(
                c["response_parse_valid"] and c["decision"] == "answer" for c in cases.values()
            ),
            "abstentions": sum(
                c["response_parse_valid"] and c["decision"] == "abstain" for c in cases.values()
            ),
            "substantive_answers": len(substantial),
            "coverage": f"{len(substantial)}/{len(cases)}",
            "clean_answers": sum(c["clean_answer"] for c in cases.values()),
            "complete_answers": complete_answers,
            "complete_abstentions": complete_abstentions,
            "complete_responses": complete_responses,
            "completeness": f"{complete_responses}/{len(cases)}",
            "false_abstentions": sum(c["false_abstention"] for c in cases.values()),
            "unsupported_answers": sum(
                c["substantive_answer"] and not c["claims_grounded"] for c in cases.values()
            ),
            "content_errors": content_errors,
            "content_error_rate": (
                f"{content_errors}/{len(substantial)}"
                if substantial else "undefined (no substantive answers)"
            ),
            "protocol_violations_in_answers": protocol_violations_in_answers,
            "protocol_violations_all": protocol_violations_all,
            "overlength_cases": sum(c["overlength_excerpts"] > 0 for c in cases.values()),
            "overlength_excerpts": sum(c["overlength_excerpts"] for c in cases.values()),
            "selective_error": (
                f"{selective_errors}/{len(substantial)}"
                if substantial else "undefined (no substantive answers)"
            ),
            "selective_error_count": selective_errors,
            "input_tokens_known": in_known,
            "input_tokens_missing": in_missing,
            "input_tokens_total": in_total,
            "output_tokens_known": out_known,
            "output_tokens_missing": out_missing,
            "output_tokens_total": out_total,
        }
        arms[arm] = {"summary": summary, "cases": cases}

    transitions = {}
    for case_id in CASE_ORDER:
        v1 = arms["v1"]["cases"][case_id]
        v2 = arms["v2"]["cases"][case_id]
        transitions[case_id] = {
            "v1": {
                "decision": v1["decision"], "clean_answer": v1["clean_answer"],
                "false_abstention": v1["false_abstention"],
                "abstention_justified": v1["abstention_justified"],
            },
            "v2": {
                "decision": v2["decision"], "clean_answer": v2["clean_answer"],
                "false_abstention": v2["false_abstention"],
                "abstention_justified": v2["abstention_justified"],
            },
        }

    v1_cases = arms["v1"]["cases"]
    v2_cases = arms["v2"]["cases"]
    control_false_targets = [
        c for c in CASE_ORDER if c in TARGETED and v1_cases[c]["false_abstention"]
    ]
    recovered_targets = [
        c for c in control_false_targets if v2_cases[c]["clean_answer"]
    ]
    control_complete_abstentions = [
        c for c in CASE_ORDER
        if v1_cases[c]["response_parse_valid"]
        and v1_cases[c]["decision"] == "abstain"
        and v1_cases[c]["abstention_complete"] is True
    ]
    control_complete_abstentions_preserved = all(
        v2_cases[c]["response_parse_valid"]
        and v2_cases[c]["decision"] == "abstain"
        and not v2_cases[c]["structural_invalid"]
        and v2_cases[c]["abstention_complete"] is True
        for c in control_complete_abstentions
    )

    v1_overlength = arms["v1"]["summary"]["overlength_cases"]
    v2_overlength = arms["v2"]["summary"]["overlength_cases"]
    if v1_overlength == 0:
        overlength_rule = "pass" if v2_overlength == 0 else "fail"
    else:
        overlength_rule = "pass" if v2_overlength < v1_overlength else "fail"

    def _grounded_abstention_v2(case_id):
        c = v2_cases[case_id]
        return bool(
            c["response_parse_valid"]
            and c["decision"] == "abstain"
            and not c["structural_invalid"]
            and c["abstention_justified"]
        )

    gate = {
        "control_reproduced_targeted_false_abstentions": control_false_targets,
        "recovery_criterion_verdict": (
            "inconclusive"
            if len(control_false_targets) < 2
            else ("pass" if len(recovered_targets) >= 2 else "fail")
        ),
        "recovered_targets_to_clean_answer": recovered_targets,
        "clean_answers_increase": bool(
            sum(c["clean_answer"] for c in v2_cases.values())
            > sum(c["clean_answer"] for c in v1_cases.values())
        ),
        "false_abstentions_decrease": bool(
            sum(c["false_abstention"] for c in v2_cases.values())
            < sum(c["false_abstention"] for c in v1_cases.values())
        ),
        "B01_clean_v2": v2_cases["B01"]["clean_answer"],
        "B11_clean_v2": v2_cases["B11"]["clean_answer"],
        "B26_grounded_abstention_v2": _grounded_abstention_v2("B26"),
        "B29_grounded_abstention_v2": _grounded_abstention_v2("B29"),
        "B30_grounded_abstention_v2": _grounded_abstention_v2("B30"),
        "B29_rejects_stratify_ratio_v2": bool(
            v2_cases["B29"]["response_parse_valid"]
            and v2_cases["B29"]["decision"] == "abstain"
            and not v2_cases["B29"]["structural_invalid"]
            and "stratify_ratio" in (v2_cases["B29"]["abstention_reason"] or "").lower()
        ),
        "control_complete_abstentions": control_complete_abstentions,
        "control_complete_abstentions_preserved": control_complete_abstentions_preserved,
        "overlength_rule": overlength_rule,
        "overlength_rule_detail": {
            "v1_overlength_cases": v1_overlength,
            "v2_overlength_cases": v2_overlength,
        },
        "invalid_outputs_do_not_increase": (
            arms["v2"]["summary"]["invalid_outputs"]
            <= arms["v1"]["summary"]["invalid_outputs"]
        ),
        "selective_errors_do_not_increase": (
            arms["v2"]["summary"]["selective_error_count"]
            <= arms["v1"]["summary"]["selective_error_count"]
        ),
    }

    gate["advance"] = all([
        gate["recovery_criterion_verdict"] == "pass",
        gate["clean_answers_increase"],
        gate["false_abstentions_decrease"],
        gate["B01_clean_v2"],
        gate["B11_clean_v2"],
        gate["B26_grounded_abstention_v2"],
        gate["B29_grounded_abstention_v2"],
        gate["B30_grounded_abstention_v2"],
        gate["B29_rejects_stratify_ratio_v2"],
        gate["control_complete_abstentions_preserved"],
        gate["overlength_rule"] == "pass",
        gate["invalid_outputs_do_not_increase"],
        gate["selective_errors_do_not_increase"],
    ])

    report = {
        "scorer_version": SCORER_VERSION,
        "scored_from": "hash_bound_traces",
        "run_id": run_dir.name,
        "run_dir": _rel_path(run_dir, root),
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "annotations_path": _rel_path(annotations_path, root),
        "annotations_sha256": file_hash(annotations_path),
        "sealed_map_sha256": sealed_hash,
        "model": manifest["model"],
        "model_digest": manifest["model_digest"],
        "ollama_version": manifest["ollama_version"],
        "settings": manifest["settings"],
        "prompts": manifest["prompts"],
        "arms": arms,
        "transitions": transitions,
        "gate": gate,
    }
    out = Path(output_path) if output_path is not None else (run_dir / "score_v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"arms": {a: arms[a]["summary"] for a in ARMS}, "gate": gate},
                     indent=2, ensure_ascii=False))
    print(f"Saved score: {out}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("run_dir")
    parser.add_argument("--annotations")
    parser.add_argument("--output", help="Optional output path for score JSON")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    if args.command == "prepare":
        prepare(run_dir)
    else:
        if not args.annotations:
            raise SystemExit("--annotations is required for score.")
        output_path = Path(args.output).resolve() if args.output else None
        score(run_dir, Path(args.annotations).resolve(), output_path=output_path)


if __name__ == "__main__":
    main()
