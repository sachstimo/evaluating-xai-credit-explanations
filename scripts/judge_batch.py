#!/usr/bin/env python3
"""
Score LLM explanations with the judgeLLM through the Gemini Developer API Batch Mode.

Subcommands:
  build   Write the batch JSONL and a manifest locally, then validate them.
          This is a dry run: it makes no network calls and submits nothing.
  submit  Upload the JSONL and create the batch job. Costs money; needs --confirm.
  status  Show the state of a batch job (free metadata call).
  fetch   Download the results JSONL of a finished job (free).
  parse   Turn a results JSONL into the raw-results format that
          scripts/process_batch_evaluation_results.py reads. No network.

The judge prompt is read from src/xai_pkg/llm_integration/prompts.py without importing
it, so `build` and `parse` run with the standard library only. `submit`, `status` and
`fetch` need the google-genai package and GOOGLE_API_KEY in config/.env.

Prompt modes:
  thesis  Reproduces the thesis batch run byte for byte: the raw EVALUATOR_SYSTEM_PROMPT
          as system instruction (it still contains the literal "{FEATURE_NAME_MAPPING}"
          placeholder and doubled braces, because the thesis cache was built from the
          unformatted string), and the full explanation_text JSON string as the explanation.
  fixed   Fills in the feature list, un-escapes the braces and passes only the
          consumer_explanation text, as the synchronous LangChain judge path does.

Example (dry run):
  python scripts/judge_batch.py build --explanations ~/Downloads/dynamodb_output.json
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_FILE = PROJECT_ROOT / "src" / "xai_pkg" / "llm_integration" / "prompts.py"
UTILS_FILE = PROJECT_ROOT / "src" / "xai_pkg" / "model_explainer" / "utils.py"
DEFAULT_PREDICTIONS = PROJECT_ROOT / "output" / "predictions" / "prediction_results.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output" / "judge_batch"

DEFAULT_MODEL = "gemini-3.8-flash"
THESIS_MODEL = "gemini-2.5-flash"
THESIS_TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 8000  # thesis value; on Gemini 2.5 and later this budget includes thinking
# Gemini 3 thinks longer: in the pilot one request spent 7,680 thinking tokens and was cut
# off at 8,000. Only tokens actually generated are billed, so a high cap costs nothing.
MAX_OUTPUT_TOKENS_GEMINI3 = 32768

# USD per 1M tokens at Batch rates (50% of standard). Thinking tokens bill as output.
# gemini-3.8-flash: introductory standard price $0.75 / $3.75 through 31 Dec 2026,
# $1.50 / $7.50 from 1 Jan 2027 (ai.google.dev/gemini-api/docs/whats-new-gemini-3.8).
BATCH_PRICES = {
    "gemini-3.8-flash": {"input": 0.375, "output": 1.875, "note": "intro price, doubles 1 Jan 2027"},
    "gemini-3.5-flash-lite": {"input": 0.15, "output": 1.25, "note": "from Vertex price list"},
    "gemini-2.5-flash-lite": {"input": 0.05, "output": 0.20, "note": "from Vertex price list"},
}


# ---------------------------------------------------------------------------
# Prompt loading (no imports from the package, so no langchain needed)
# ---------------------------------------------------------------------------

def _module_constants(path: Path, names):
    tree = ast.parse(path.read_text())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    if missing:
        raise RuntimeError(f"Could not read {sorted(missing)} from {path}")
    return found


def load_prompts():
    prompts = _module_constants(PROMPTS_FILE, ["EVALUATOR_SYSTEM_PROMPT", "EVALUATOR_USER_PROMPT"])
    mapping = _module_constants(UTILS_FILE, ["FEATURE_NAME_MAPPING"])["FEATURE_NAME_MAPPING"]
    return prompts["EVALUATOR_SYSTEM_PROMPT"], prompts["EVALUATOR_USER_PROMPT"], mapping


def system_prompt_for(mode: str, raw_system: str, mapping: dict) -> str:
    if mode == "thesis":
        return raw_system
    # Same substitution as JudgeLLM._init_langchain_components, then the brace
    # un-escaping that LangChain's template formatting applies.
    text = raw_system.replace("{FEATURE_NAME_MAPPING}", str(list(mapping.keys())))
    return text.replace("{{", "{").replace("}}", "}")


# A generation that hit the token limit while looping repeats a few sentences dozens of
# times and stops mid-sentence. Milder repetition (a sentence said 2-8 times) is a real
# quality flaw the judge should see, so it is left alone.
RUNAWAY_REPEAT_THRESHOLD = 10


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _norm(sentence):
    return re.sub(r"\s+", " ", sentence.strip().lower())


def dedupe_runaway(explanation_text: str, threshold: int = RUNAWAY_REPEAT_THRESHOLD):
    """Return (new_text, info) for a looping explanation, or (explanation_text, None).

    Keeps the first copy of every sentence in order and drops a trailing fragment without
    end punctuation. explanation_text stays a JSON string when it was one.
    """
    wrapped = None
    text = explanation_text
    if isinstance(text, str) and text.lstrip().startswith("{"):
        try:
            wrapped = json.loads(text)
            text = wrapped.get("consumer_explanation", "")
        except json.JSONDecodeError:
            wrapped = None
    sentences = _sentences(text)
    counts = Counter(_norm(s) for s in sentences)
    if not counts or max(counts.values()) < threshold:
        return explanation_text, None
    seen, kept = set(), []
    for s in sentences:
        key = _norm(s)
        if key not in seen:
            seen.add(key)
            kept.append(s.strip())
    if kept and not re.search(r"[.!?]['\")]*$", kept[-1]):
        kept.pop()
    new_text = " ".join(kept)
    info = {"chars_before": len(text), "chars_after": len(new_text),
            "sentences_before": len(sentences), "sentences_after": len(kept),
            "max_repeats": max(counts.values())}
    if wrapped is not None:
        wrapped["consumer_explanation"] = new_text
        return json.dumps(wrapped, ensure_ascii=False), info
    return new_text, info


def explanation_for(mode: str, explanation_text: str) -> str:
    if mode == "thesis":
        return explanation_text
    if isinstance(explanation_text, str) and explanation_text.lstrip().startswith("{"):
        try:
            return json.loads(explanation_text).get("consumer_explanation", explanation_text)
        except json.JSONDecodeError:
            pass
    return explanation_text


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_explanations(path: Path):
    data = json.loads(Path(path).expanduser().read_text())
    items = data.get("explanations", data) if isinstance(data, dict) else data
    flat = []
    for item in items:
        # DynamoDB items written by store_batch() group explanations per prediction.
        if "explanations" in item and "explanation_text" not in item:
            flat.extend(item["explanations"])
        else:
            flat.append(item)
    return flat


def load_predictions(path: Path):
    data = json.loads(Path(path).expanduser().read_text())
    if isinstance(data, dict) and "predictions" in data:
        return {p["prediction"]["prediction_id"]: p for p in data["predictions"].values()}
    return {p["prediction_id"]: p for p in data}


def prediction_context(pred):
    # Mirrors prepare_batch_jsonl() in src/xai_pkg/evaluator/utils.py.
    if "prediction" in pred:
        outcome = "DECLINED" if pred["prediction"]["prediction"] == 1 else "APPROVED"
        inp = pred["prediction"].get("input_data", {})
    else:
        outcome = "APPROVED" if pred.get("original_prediction", 0) == 0 else "DECLINED"
        inp = pred.get("input_data", {})
    return dict(
        prediction_outcome=outcome,
        age=inp.get("age", 0),
        monthly_income=inp.get("MonthlyIncome", 0),
        debt_ratio=inp.get("DebtRatio", 0),
        revolving_utilization=inp.get("RevolvingUtilizationOfUnsecuredLines", 0),
        number_of_open_credit_lines=inp.get("NumberOfOpenCreditLinesAndLoans", 0),
        number_30_59_late=inp.get("NumberOfTime30-59DaysPastDueNotWorse", 0),
        number_60_89_late=inp.get("NumberOfTime60-89DaysPastDueNotWorse", 0),
        number_90_days_late=inp.get("NumberOfTimes90DaysLate", 0),
    )


# ---------------------------------------------------------------------------
# Optional response schema (off by default: the thesis judge returned free-form JSON)
# ---------------------------------------------------------------------------

UNDERSTANDABILITY_ITEMS = [f"item_{i}" for i in list(range(1, 13)) + list(range(15, 20))]
ACTIONABILITY_ITEMS = [f"item_{i}" for i in range(20, 27)]


def response_json_schema():
    item = {"type": ["integer", "string"], "description": "0, 1, or \"N/A\" where the item allows it"}
    binary = {"type": "object", "properties": {"score": {"type": "integer", "enum": [0, 1]}}, "required": ["score"]}
    return {
        "type": "object",
        "properties": {
            "cemat_evaluation": {
                "type": "object",
                "properties": {
                    "understandability_items": {
                        "type": "object",
                        "properties": {k: item for k in UNDERSTANDABILITY_ITEMS},
                        "required": UNDERSTANDABILITY_ITEMS,
                    },
                    "actionability_items": {
                        "type": "object",
                        "properties": {k: item for k in ACTIONABILITY_ITEMS},
                        "required": ACTIONABILITY_ITEMS,
                    },
                },
                "required": ["understandability_items", "actionability_items"],
            },
            "regulatory_compliance": {
                "type": "object",
                "properties": {
                    "principal_reason_identification": binary,
                    "individual_specific_content": binary,
                    "technical_jargon_check": binary,
                },
                "required": ["principal_reason_identification", "individual_specific_content", "technical_jargon_check"],
            },
            "counterfactual_extraction": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "feature_name": {"type": "string"},
                                "target_value": {"type": ["number", "null"]},
                            },
                            "required": ["feature_name", "target_value"],
                        },
                    }
                },
                "required": ["changes"],
            },
        },
        "required": ["cemat_evaluation", "regulatory_compliance", "counterfactual_extraction"],
    }


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def generation_config(model: str, thinking_level, use_schema: bool):
    cap = MAX_OUTPUT_TOKENS if model.startswith("gemini-2") else MAX_OUTPUT_TOKENS_GEMINI3
    cfg = {"max_output_tokens": cap, "response_mime_type": "application/json"}
    if model.startswith("gemini-2"):
        # Gemini 3 and later reject the old sampling parameters.
        cfg["temperature"] = THESIS_TEMPERATURE
    if thinking_level:
        cfg["thinking_config"] = {"thinking_level": thinking_level}
    if use_schema:
        cfg["response_json_schema"] = response_json_schema()
    return cfg


def build_requests(explanations, predictions, mode, model, thinking_level, use_schema):
    raw_system, user_template, mapping = load_prompts()
    system_text = system_prompt_for(mode, raw_system, mapping)
    gen_cfg = generation_config(model, thinking_level, use_schema)

    lines, skipped = [], []
    for exp in explanations:
        pred_id = exp.get("prediction_id")
        if pred_id not in predictions:
            skipped.append((exp.get("explanation_id"), "prediction_id not in predictions file"))
            continue
        text = exp.get("explanation_text") or ""
        if not text.strip():
            skipped.append((exp.get("explanation_id"), "empty explanation_text"))
            continue
        user_text = user_template.format(
            **prediction_context(predictions[pred_id]),
            consumer_explanation=explanation_for(mode, text),
        )
        lines.append({
            "key": exp["explanation_id"],
            "request": {
                "system_instruction": {"parts": [{"text": system_text}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generation_config": gen_cfg,
            },
        })
    return lines, skipped, system_text


def validate_lines(lines, expected_count, sample=5):
    problems = []
    keys = Counter(l["key"] for l in lines)
    dupes = [k for k, n in keys.items() if n > 1]
    if dupes:
        problems.append(f"{len(dupes)} duplicate keys, e.g. {dupes[:3]}")
    if len(lines) != expected_count:
        problems.append(f"{len(lines)} requests written, {expected_count} explanations given")
    for line in lines[:sample] + lines[-sample:]:
        roundtrip = json.loads(json.dumps(line))
        req = roundtrip["request"]
        if not req["contents"][0]["parts"][0]["text"].strip():
            problems.append(f"{line['key']}: empty user prompt")
        if "{" in req["contents"][0]["parts"][0]["text"].split("**LLM-generated explanation**")[0]:
            problems.append(f"{line['key']}: unfilled placeholder in context block")
    return problems


def estimate_tokens(lines, thinking_tokens, output_tokens):
    # ~4 characters per token for English text and JSON. Good enough for a budget.
    in_chars = sum(len(l["request"]["system_instruction"]["parts"][0]["text"]) +
                   len(l["request"]["contents"][0]["parts"][0]["text"]) for l in lines)
    in_tok = in_chars / 4
    out_tok = len(lines) * (output_tokens + thinking_tokens)
    return in_tok, out_tok


def select_pilot(explanations, n):
    """Spread a pilot over every LLM and include looping explanations when there are any."""
    by_llm = {}
    for e in explanations:
        by_llm.setdefault(e.get("llm_name"), []).append(e)
    looping = [e for e in explanations if dedupe_runaway(e.get("explanation_text") or "")[1]]
    picked = {e["explanation_id"]: e for e in looping[:2]}
    i = 0
    while len(picked) < n and any(i < len(v) for v in by_llm.values()):
        for items in by_llm.values():
            if i < len(items) and len(picked) < n:
                picked.setdefault(items[i]["explanation_id"], items[i])
        i += 1
    return list(picked.values())


def cmd_build(args):
    explanations = load_explanations(args.explanations)
    if args.pilot:
        explanations = select_pilot(explanations, args.pilot)
    elif args.limit:
        explanations = explanations[: args.limit]
    predictions = load_predictions(args.predictions)

    deduped = {}
    if not args.no_dedupe:
        for e in explanations:
            new_text, info = dedupe_runaway(e.get("explanation_text") or "")
            if info:
                e["explanation_text_original_chars"] = len(e["explanation_text"])
                e["explanation_text"] = new_text
                deduped[e["explanation_id"]] = info

    lines, skipped, system_text = build_requests(
        explanations, predictions, args.prompt_mode, args.model, args.thinking_level, args.schema)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl = out_dir / f"judge_requests_{args.prompt_mode}_{stamp}.jsonl"
    with open(jsonl, "w") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    problems = validate_lines(lines, len(explanations) - len(skipped))
    in_tok, out_tok = estimate_tokens(lines, args.est_thinking_tokens, args.est_output_tokens)
    by_llm = Counter(e.get("llm_name") for e in explanations)

    manifest = {
        "created_at": stamp,
        "jsonl": str(jsonl),
        "jsonl_sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
        "jsonl_bytes": jsonl.stat().st_size,
        "explanations_file": str(Path(args.explanations).expanduser()),
        "predictions_file": str(args.predictions),
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "thinking_level": args.thinking_level,
        "response_json_schema": args.schema,
        "generation_config": lines[0]["request"]["generation_config"] if lines else None,
        "system_prompt_sha256": hashlib.sha256(system_text.encode()).hexdigest(),
        "request_count": len(lines),
        "skipped": skipped,
        "deduped_runaway_explanations": deduped,
        "explanations_by_llm": dict(by_llm),
        # Metadata for parse(): rebuilds the thesis results format from the key.
        "metadata": {e["explanation_id"]: {"explanation_id": e["explanation_id"],
                                           "llm_name": e.get("llm_name"),
                                           "prediction_id": e.get("prediction_id")}
                     for e in explanations},
    }
    manifest_path = jsonl.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if deduped:
        # The local metrics (Flesch-Kincaid, SemScore, fidelity) must read the same text
        # the judge saw, so write the explanations as sent.
        sent = jsonl.with_suffix(".explanations.json")
        sent.write_text(json.dumps({"explanations": explanations}, indent=2, ensure_ascii=False))
        print(f"Deduped {len(deduped)} looping explanations; explanations as sent: {sent}")

    print(f"Wrote {len(lines)} requests to {jsonl} ({manifest['jsonl_bytes'] / 1e6:.1f} MB)")
    print(f"Manifest: {manifest_path}")
    print(f"Model {args.model}, prompt mode {args.prompt_mode}, thinking {args.thinking_level or 'model default'}, "
          f"schema {'on' if args.schema else 'off'}")
    print(f"Explanations by LLM: {dict(by_llm)}")
    if skipped:
        print(f"Skipped {len(skipped)}: {skipped[:5]}")
    print(f"Estimated tokens: {in_tok:,.0f} input, {out_tok:,.0f} output incl. thinking")
    price = BATCH_PRICES.get(args.model)
    if price:
        cost = in_tok / 1e6 * price["input"] + out_tok / 1e6 * price["output"]
        print(f"Estimated batch cost: ${cost:,.2f} ({price['note']})")
    if problems:
        print("VALIDATION PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("Validation passed. Nothing was submitted.")
    return 0


# ---------------------------------------------------------------------------
# submit / status / fetch (network; need google-genai and GOOGLE_API_KEY)
# ---------------------------------------------------------------------------

ENV_FILE = None  # set from --env-file


def _read_env_file(path: Path):
    # Minimal KEY=VALUE reader so python-dotenv is not required. Never prints values.
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _client():
    _read_env_file(Path(ENV_FILE) if ENV_FILE else PROJECT_ROOT / "config" / ".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("No GEMINI_API_KEY or GOOGLE_API_KEY. Put it in config/.env or pass --env-file.")
    from google import genai
    return genai.Client(api_key=api_key)


def cmd_submit(args):
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    jsonl = Path(manifest["jsonl"])
    if hashlib.sha256(jsonl.read_bytes()).hexdigest() != manifest["jsonl_sha256"]:
        sys.exit("The JSONL changed since build. Run build again.")
    print(f"About to submit {manifest['request_count']} requests to {manifest['model']} "
          f"(prompt mode {manifest['prompt_mode']}). This is billed.")
    if not args.confirm:
        print("Dry run: pass --confirm to upload and create the batch job.")
        return 0
    client = _client()
    uploaded = client.files.upload(
        file=str(jsonl),
        config={"display_name": jsonl.stem, "mime_type": "jsonl"},
    )
    job = client.batches.create(
        model=manifest["model"],
        src=uploaded.name,
        config={"display_name": f"credit-explanation-judge-{manifest['request_count']}-{manifest['created_at']}"},
    )
    manifest["submitted"] = {"job_name": job.name, "input_file": uploaded.name,
                             "submitted_at": datetime.now(timezone.utc).isoformat()}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Created {job.name} (state {job.state}). Saved to the manifest.")
    return 0


def _job_name(args):
    if args.job:
        return args.job
    return json.loads(Path(args.manifest).read_text())["submitted"]["job_name"]


def cmd_status(args):
    client = _client()  # keep a reference: the SDK closes an unreferenced client
    job = client.batches.get(name=_job_name(args))
    print(f"{job.name}: {job.state.name}")
    for attr in ("create_time", "update_time", "end_time"):
        if getattr(job, attr, None):
            print(f"  {attr}: {getattr(job, attr)}")
    stats = getattr(job, "batch_stats", None) or getattr(job, "completion_stats", None)
    if stats:
        print(f"  stats: {stats}")
    if getattr(job, "error", None):
        print(f"  error: {job.error}")
    return 0


def cmd_fetch(args):
    client = _client()
    job = client.batches.get(name=_job_name(args))
    if job.state.name != "JOB_STATE_SUCCEEDED":
        sys.exit(f"Job is {job.state.name}; nothing to fetch yet.")
    out = Path(args.out or Path(args.manifest).with_suffix("").with_suffix(".results.jsonl"))
    content = client.files.download(file=job.dest.file_name)
    out.write_bytes(content)
    print(f"Saved {out}")
    return 0


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------

def _response_text(response):
    try:
        parts = response["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return None
    # Skip thought parts; keep the answer text.
    texts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    return "".join(texts) if texts else None


def _loads_lenient(text):
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    cleaned = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return json.loads(cleaned)


def _validate(data):
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    try:
        from xai_pkg.llm_integration.extraction_models import EvaluationResult
    except Exception:
        for k in ("cemat_evaluation", "regulatory_compliance", "counterfactual_extraction"):
            if k not in data:
                raise ValueError(f"missing {k}")
        return data
    reg = data.get("regulatory_compliance", {})
    if isinstance(reg, dict) and "technical_jargon_check" not in reg:
        reg["technical_jargon_check"] = {"score": 0}  # same patch as JudgeLLM.get_batch_results
    result = EvaluationResult(**data)
    return result.model_dump() if hasattr(result, "model_dump") else result.dict()


def cmd_parse(args):
    manifest = json.loads(Path(args.manifest).read_text())
    meta = manifest["metadata"]
    results, failures, usage = [], [], Counter()
    with open(args.results) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("key")
            if "error" in row or "response" not in row:
                failures.append({"key": key, "reason": row.get("error") or row.get("status") or "no response"})
                continue
            resp = row["response"]
            for k, v in (resp.get("usageMetadata") or resp.get("usage_metadata") or {}).items():
                if isinstance(v, (int, float)):
                    usage[k] += v
            text = _response_text(resp)
            finish = (resp.get("candidates") or [{}])[0].get("finishReason")
            if finish == "MAX_TOKENS":
                failures.append({"key": key, "reason": "MAX_TOKENS: output cut off; rebuild with a higher cap"})
                continue
            if text is None:
                reason = (resp.get("candidates") or [{}])[0].get("finishReason", "no text")
                failures.append({"key": key, "reason": f"no answer text ({reason})"})
                continue
            try:
                evaluation = _validate(_loads_lenient(text))
            except Exception as e:
                failures.append({"key": key, "reason": f"parse error: {e}", "text": text[:500]})
                continue
            results.append({
                "evaluation_result": evaluation,
                "metadata": meta.get(key, {"explanation_id": key}),
                "batch_index": i,
            })

    expected = manifest["request_count"]
    missing = sorted(set(meta) - {r["metadata"]["explanation_id"] for r in results} - {f["key"] for f in failures})
    out = Path(args.out or Path(args.results).with_suffix(".raw.json"))
    out.write_text(json.dumps({
        "job_info": {"job_id": manifest.get("submitted", {}).get("job_name"),
                     "request_count": expected,
                     "model": manifest["model"],
                     "prompt_mode": manifest["prompt_mode"],
                     "thinking_level": manifest["thinking_level"],
                     "token_usage": dict(usage),
                     "timestamp": int(time.time())},
        "results": results,
        "failures": failures,
        "missing_keys": missing,
    }, indent=2))
    print(f"Parsed {len(results)}/{expected}; {len(failures)} failed; {len(missing)} missing from the output.")
    if usage:
        print(f"Token usage: {dict(usage)}")
    print(f"Wrote {out}. Feed it to scripts/process_batch_evaluation_results.py "
          f"(without --dynamo: that flag deletes the evaluation_results table).")
    return 0 if not failures and not missing else 2


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="write and validate the batch JSONL (dry run, no network)")
    b.add_argument("--explanations", required=True, help="explanations JSON: {'explanations': [...]} or a list")
    b.add_argument("--predictions", default=str(DEFAULT_PREDICTIONS),
                   help="predictions JSON with input_data (default: all 10,000 predictions)")
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--prompt-mode", choices=["thesis", "fixed"], default="thesis")
    b.add_argument("--thinking-level", choices=["low", "medium", "high"], default=None,
                   help="omit to use the model default (medium on gemini-3.8-flash)")
    b.add_argument("--schema", action="store_true", help="add response_json_schema (off: thesis used free JSON)")
    b.add_argument("--limit", type=int, help="only the first N explanations")
    b.add_argument("--pilot", type=int, help="N explanations spread over all LLMs, incl. 2 looping ones")
    b.add_argument("--no-dedupe", action="store_true", help="send looping explanations unshortened")
    b.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    b.add_argument("--est-output-tokens", type=int, default=460, help="answer tokens per request, for the estimate (pilot mean)")
    b.add_argument("--est-thinking-tokens", type=int, default=1820, help="thinking tokens per request, for the estimate (pilot mean)")
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("submit", help="upload and create the batch job (billed; needs --confirm)")
    s.add_argument("--manifest", required=True)
    s.add_argument("--confirm", action="store_true")
    s.set_defaults(func=cmd_submit)

    for name, func, helptext in (("status", cmd_status, "show job state"), ("fetch", cmd_fetch, "download results")):
        c = sub.add_parser(name, help=helptext)
        c.add_argument("--manifest", required=True)
        c.add_argument("--job", help="batch job name; defaults to the one saved in the manifest")
        if name == "fetch":
            c.add_argument("--out")
        c.set_defaults(func=func)

    r = sub.add_parser("parse", help="convert a results JSONL to the thesis raw-results format")
    r.add_argument("--manifest", required=True)
    r.add_argument("--results", required=True)
    r.add_argument("--out")
    r.set_defaults(func=cmd_parse)

    for name in ("submit", "status", "fetch"):
        sub.choices[name].add_argument("--env-file", help="path to a .env with GEMINI_API_KEY")

    args = p.parse_args()
    global ENV_FILE
    ENV_FILE = getattr(args, "env_file", None)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
