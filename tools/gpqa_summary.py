#!/usr/bin/env python3
"""Benchmark GPQA Diamond: 24 requests/concurrency 8 or 48/concurrency 16.

Run against an already running server. For 48 requests, launch the server
with --max-num-seqs 16. This script does not change server settings.
"""

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace


DATASET_REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"
ROOT = Path(__file__).resolve().parent.parent


def predict(text):
    text = text.replace("**", "").replace("__", "").rstrip()
    token = r"(?:\([ABCD]\)|<[ABCD]>|[ABCD])"
    matches = list(re.finditer(
        rf"(?im)^[ \t]*(?:\#{{1,6}}[ \t]+)?Final answer"
        rf"[ \t]*(?::[ \t]*(?:\n(?:[ \t]*\n)*[ \t]*)?|\n(?:[ \t]*\n)*[ \t]*)"
        rf"({token})[. \t]*$", text
    ))
    if matches:
        answers = {m.group(1).strip("()<>").upper() for m in matches}
        if matches[-1].end() == len(text) and len(answers) == 1:
            return answers.pop()
        return None
    if re.fullmatch(rf"\s*{token}[.\s]*", text):
        return re.search("[ABCD]", text).group()
    return None


def generate(example, settings, base, max_tokens=None):
    import requests

    payload = {**settings, **example.payload}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    row = {
        "id": example.example_id,
        "expected": example.reference["answer"],
        "request": payload,
    }
    text, reasoning, event_times = [], [], []
    finish = None
    usage = {}
    started = time.perf_counter()
    deadline = started + 2400
    try:
        with requests.post(
            base + "/v1/chat/completions", json=payload,
            stream=True, timeout=(30, 2400),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                now = time.perf_counter()
                if now > deadline:
                    raise TimeoutError("Request exceeded 2400 seconds")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                emitted = False
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    text.append(content)
                    reasoning.append(thought)
                    emitted |= bool(content or thought)
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
                if emitted:
                    event_times.append(now - started)

        if finish not in {"stop", "length", "max_tokens"}:
            raise RuntimeError(f"Incomplete stream: finish_reason={finish!r}")
        row.update(
            text="".join(text), reasoning="".join(reasoning),
            finish_reason=finish, usage=usage,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            e2e_latency_ms=(time.perf_counter() - started) * 1000,
            ttft_ms=event_times[0] * 1000 if event_times else None,
            itls_ms=[(b - a) * 1000 for a, b in zip(event_times, event_times[1:])],
        )
        row["predicted"] = predict(row["text"])
        row["accuracy"] = float(row["predicted"] == row["expected"])
    except Exception as exc:
        row.update(
            text="".join(text), reasoning="".join(reasoning),
            error=repr(exc), elapsed_ms=(time.perf_counter() - started) * 1000,
            accuracy=0.0,
        )
    return row


def stats(values):
    import numpy as np

    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "count": len(values), "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95, method="linear")),
        "p99": float(np.percentile(values, 99, method="linear")),
        "max": float(np.max(values)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-requests", type=int, choices=(24, 48), default=24,
                        help="24 selects concurrency 8; 48 selects concurrency 16")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", type=Path,
                        help="Frozen study manifest.json; reuse all prompts and generation settings")
    parser.add_argument("--model", default="qwen4-baseline")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "experiment_results")
    return parser.parse_args()


def main():
    args = parse_args()
    concurrency = args.num_requests // 3
    base = args.base_url.rstrip("/")

    import requests

    root = ROOT
    if (root / "src" / "llm_optimizer").is_dir():
        sys.path.insert(0, str(root / "src"))
    indices = None
    manifest = None
    settings = {
        "model": args.model, "max_tokens": 15000,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "presence_penalty": 1.5, "repetition_penalty": 1.0,
        "seed": 2026, "ignore_eos": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True, "stream_options": {"include_usage": True},
    }
    if args.manifest:
        from llm_optimizer.experiment.v4.datasets import FrozenManifest
        manifest = FrozenManifest.load(args.manifest.expanduser().resolve().parent)
        doc = manifest.document
        if doc["task"] != "gpqa_diamond" or doc["role"] != "train":
            raise SystemExit("Choose a GPQA training manifest, not a held-out workload.")
        if len(doc["examples"]) != args.num_requests:
            raise SystemExit(
                f"Manifest has {len(doc['examples'])} requests; "
                f"--num-requests is {args.num_requests}. No subsampling performed."
            )
        # Use the v4 request builder to preserve every supported generation field.
        from llm_optimizer.experiment.v4.runtime import Generation, VLLMRuntimeV4
        runtime = VLLMRuntimeV4(
            doc["model"], runtime_version="external-server",
            thinking_template_verified=True,
        )
        generation = Generation(**doc["generation"])
        payloads = [
            runtime.payload(e, generation, served_model=args.model)
            for e in doc["examples"]
        ]
        settings = {k: v for k, v in payloads[0].items() if k != "messages"}
        references = manifest.references
        examples = [
            SimpleNamespace(
                example_id=e["example_id"],
                payload={"messages": payload["messages"]},
                reference=references[e["example_id"]],
            )
            for e, payload in zip(doc["examples"], payloads)
        ]
    else:
        from datasets import load_dataset
        from llm_optimizer.experiment.v4.datasets import adapt
        dataset = load_dataset(
            "Idavidrein/gpqa", "gpqa_diamond",
            revision=DATASET_REVISION, split="train",
        )
        indices = random.Random(2026).sample(range(len(dataset)), args.num_requests)
        examples = [
            adapt(dataset[i], "gpqa_diamond", example_id=str(i), seed=2026)
            for i in indices
        ]
    requests.get(base + "/health", timeout=10).raise_for_status()
    out = args.output_root.expanduser() / (
        f"gpqa-baseline-c{concurrency}-n{args.num_requests}-"
        + time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "settings.json").write_text(json.dumps({
        "dataset": "Idavidrein/gpqa", "dataset_config": "gpqa_diamond",
        "dataset_revision": manifest.document["revision"] if manifest else DATASET_REVISION,
        "indices": indices,
        "manifest": manifest.signature if manifest else None,
        "example_ids": [e.example_id for e in examples],
        "num_requests": args.num_requests, "concurrency": concurrency,
        "generation": settings, "base_url": base,
        "percentile_method": "numpy linear",
        "scorer": "bundled strict final-answer parser (GPQA v4.2 behavior)",
    }, indent=2))
    if manifest:
        (out / "source-manifest.json").write_text(manifest.document_json)
        (out / "source-references.json").write_text(manifest.references_json)

    print(f"Concurrency: {concurrency}; requests: {args.num_requests}; results: {out}", flush=True)
    print("Warmup: one request, excluded from measurements", flush=True)
    warmup = generate(examples[0], settings, base, max_tokens=32)
    (out / "warmup.json").write_text(json.dumps(warmup, indent=2))
    if "error" in warmup:
        raise SystemExit(f"Warmup failed: {warmup['error']}")

    rows = []
    started = time.perf_counter()
    with (out / "responses.jsonl").open("w") as stream:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(generate, e, settings, base) for e in examples]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"{len(rows)}/{args.num_requests}", {
                    k: row.get(k) for k in (
                        "id", "expected", "predicted", "accuracy",
                        "e2e_latency_ms", "ttft_ms", "output_tokens", "error",
                    )
                }, flush=True)
    duration = time.perf_counter() - started

    successful = [r for r in rows if "error" not in r]
    tokens = [r.get("output_tokens") for r in successful]
    summary = {
        "concurrency": concurrency, "requests": len(rows),
        "successful": len(successful), "failed": len(rows) - len(successful),
        "correct": sum(r["accuracy"] for r in rows),
        "accuracy": sum(r["accuracy"] for r in rows) / len(rows),
        "unparsed": sum(r.get("predicted") is None for r in successful),
        "truncated": sum(r["finish_reason"] in {"length", "max_tokens"} for r in successful),
        "benchmark_duration_s": duration,
        "request_throughput": len(successful) / duration,
        "output_throughput_tok_s": (
            sum(tokens) / duration
            if successful and all(t is not None for t in tokens) else None
        ),
        "e2e_latency_ms": stats([r["e2e_latency_ms"] for r in successful]),
        "ttft_ms": stats([r["ttft_ms"] for r in successful]),
        "inter_stream_event_latency_ms": stats([
            value for r in successful for value in r["itls_ms"]
        ]),
    }
    summary["p95_e2e_latency_ms"] = (
        summary["e2e_latency_ms"]["p95"] if successful else None
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Results:", out)


if __name__ == "__main__":
    main()
