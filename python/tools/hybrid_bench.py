"""Run the 50-task hybrid rubric benchmark through a live Outfall gateway.

Adopts the 2026-12-27 test-run harness patches (H1-H6) so the same run can be
reproduced without the problems that were fixed during testing:

- H1: the frontier request carries **no** ``max_tokens`` (ADR-016 default is
  uncapped; a reasoning model can spend a small caller cap on hidden reasoning
  and return empty content).
- H2: the client timeout is 900 s and each task result is written as soon as it
  finishes, so missing or timed-out tasks can be rerun and merged.
- H3: fresh free ports per run; starts its own llama-server and gateway; kills
  both process trees in ``finally``; deletes the run config (which references a
  provider key) after the run.
- H4: deterministic rubric evaluation (``min_words``, ``max_words``,
  ``must_match`` regex groups, ``must_not`` patterns).
- H5: per-run ``summary.json``/``summary.md`` plus an aggregate line.
- H6: result files never contain the provider config or API key.

Usage (from the repo root; ``--config`` is an Outfall config JSON holding the
providers/delegation sections and a key; it is read, copied into the run
directory, and deleted in ``finally``):

    cd python
    uv run python tools/hybrid_bench.py --label qwen3.5-4b \
        --model-path /models/Qwen3.5-4B-Q4_K_M.gguf \
        --config /path/to/outfall.config.json \
        --llama-server /path/to/llama-server \
        --out-dir ../evidence/hybrid-bench/qwen3.5-4b

    uv run python tools/hybrid_bench.py --label granite-4.2-3b \
        --model-path /models/granite-4.2-3b-Q4_K_M.gguf \
        --config ../outfall.config.example.json \
        --llama-server llama-server --tasks tools/hybrid_tasks50.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
PYTHON_DIR = HERE.parent
REPO_DIR = PYTHON_DIR.parent
DEFAULT_TASKS = HERE / "hybrid_tasks50.json"
SCREEN_TASKS = HERE / "hybrid_tasks_screen10.json"
CLIENT_TIMEOUT_S = 900.0
FRONTIER_FORBIDDEN = "No specialist returned a usable answer"
GUARD_REFUSAL = "Nothing was sent to a specialist"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def kill_tree(proc: subprocess.Popen[bytes] | None) -> None:
    """Kill a subprocess and its children (Windows tree kill; POSIX terminate)."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:  # noqa: BLE001 — cleanup must not mask the run result
        pass


def classify(rec: dict[str, Any]) -> str:
    """Classify one response row into usable / guard refusal / failure."""
    if rec.get("status") != 200:
        return "timeout_or_error"
    content = rec.get("content") or ""
    if not content.strip():
        return "empty"
    if FRONTIER_FORBIDDEN in content:
        return "frontier_no_usable"
    if GUARD_REFUSAL in content:
        return "refused_handover"
    return "usable"


def evaluate(content: str, checks: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the deterministic rubric checks for one task."""
    total = 0
    passed = 0
    failures: list[str] = []
    text = content or ""
    words = len(text.split())
    if checks.get("min_words") is not None:
        total += 1
        if words >= int(checks["min_words"]):
            passed += 1
        else:
            failures.append(f"min_words({words}<{checks['min_words']})")
    if checks.get("max_words") is not None:
        total += 1
        if words <= int(checks["max_words"]):
            passed += 1
        else:
            failures.append(f"max_words({words}>{checks['max_words']})")
    for group in checks.get("must_match", []) or []:
        total += 1
        alts = group if isinstance(group, list) else [group]
        if any(re.search(pattern, text, re.I | re.S) for pattern in alts):
            passed += 1
        else:
            failures.append("missing:" + (alts[0][:50] if alts else "?"))
    for pattern in checks.get("must_not", []) or []:
        total += 1
        if not re.search(pattern, text, re.I | re.S):
            passed += 1
        else:
            failures.append("forbidden:" + pattern[:50])
    return {
        "checks_passed": passed,
        "checks_total": total,
        "checks_ok": total > 0 and passed == total,
        "failures": failures,
    }


def _wait_health(url: str, proc: subprocess.Popen[bytes], seconds: int, interval: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return True
        except Exception:  # noqa: BLE001 — not healthy yet
            pass
        time.sleep(interval)
    return False


def _run_config(
    *,
    base_cfg: dict[str, Any],
    model_path: str,
    llama_port: int,
    out_dir: Path,
    n_ctx: int,
    n_gpu_layers: int,
    temperature: float,
    worker_max_output: int,
) -> dict[str, Any]:
    """Build the per-run config; provider/delegation sections come from --config."""
    return {
        "local": {
            "provider": "completions",
            "baseUrl": f"http://127.0.0.1:{llama_port}/v1",
            "modelPath": model_path,
            "temperature": temperature,
            "nCtx": n_ctx,
            "nGpuLayers": n_gpu_layers,
            "flashAttention": True,
            "maxOutputTokens": worker_max_output,
            "grammar": False,
        },
        "providers": base_cfg.get("providers", []),
        "delegation": base_cfg.get("delegation", {}),
        "teacher": base_cfg.get("teacher", {}),
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(out_dir / "audit.jsonl"),
            "crossingLogPath": str(out_dir / "crossings.jsonl"),
        },
        "requestLog": {"enabled": True, "path": str(out_dir / "requests.jsonl")},
    }


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    return {
        "tasks": total,
        "http_200": sum(1 for r in results if r.get("status") == 200),
        "usable": sum(1 for r in results if r.get("classification") == "usable"),
        "refused_handover": sum(1 for r in results if r.get("classification") == "refused_handover"),
        "frontier_no_usable": sum(1 for r in results if r.get("classification") == "frontier_no_usable"),
        "timeout_or_error": sum(1 for r in results if r.get("classification") == "timeout_or_error"),
        "empty": sum(1 for r in results if r.get("classification") == "empty"),
        "crossed": sum(1 for r in results if (r.get("outfall") or {}).get("crossed")),
        "local_usable": sum(
            1
            for r in results
            if r.get("classification") == "usable" and (r.get("outfall") or {}).get("route") != "remote"
        ),
        "remote_usable": sum(
            1
            for r in results
            if r.get("classification") == "usable" and (r.get("outfall") or {}).get("route") == "remote"
        ),
        "rubric_pass": sum(1 for r in results if r.get("pass")),
        "checks_passed": sum(int(r.get("checks_passed") or 0) for r in results),
        "checks_total": sum(int(r.get("checks_total") or 0) for r in results),
        "avg_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in results) / max(1, total), 1),
    }


def _write_summary_md(out_dir: Path, status: dict[str, Any], results: list[dict[str, Any]]) -> None:
    agg = status.get("aggregate") or {}
    lines = [
        f"# Hybrid rubric benchmark — {status.get('label')}",
        "",
        f"- model: `{status.get('model_path')}`",
        f"- tasks: {status.get('tasks_file')} ({status.get('n_tasks')} tasks)",
        "",
        "| tasks | http 200 | usable | local | remote | crossed | refused | no usable | timeout "
        "| rubric pass | checks |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        "| {tasks} | {http} | {usable} | {local} | {remote} | {crossed} | {refused} | {no} | {timeout} | "
        "{passed} | {cp}/{ct} |".format(
            tasks=agg.get("tasks", 0),
            http=agg.get("http_200", 0),
            usable=agg.get("usable", 0),
            local=agg.get("local_usable", 0),
            remote=agg.get("remote_usable", 0),
            crossed=agg.get("crossed", 0),
            refused=agg.get("refused_handover", 0),
            no=agg.get("frontier_no_usable", 0),
            timeout=agg.get("timeout_or_error", 0),
            passed=agg.get("rubric_pass", 0),
            cp=agg.get("checks_passed", 0),
            ct=agg.get("checks_total", 0),
        ),
        "",
    ]
    by_cat: dict[str, dict[str, int]] = {}
    for row in results:
        cat = str(row.get("category") or "?")
        bucket = by_cat.setdefault(cat, {"tasks": 0, "usable": 0, "pass": 0, "refused": 0})
        bucket["tasks"] += 1
        if row.get("classification") == "usable":
            bucket["usable"] += 1
        if row.get("classification") == "refused_handover":
            bucket["refused"] += 1
        if row.get("pass"):
            bucket["pass"] += 1
    if by_cat:
        lines += ["| category | tasks | usable | pass | refused |", "|---|---:|---:|---:|---:|"]
        for cat, bucket in sorted(by_cat.items()):
            lines.append(f"| {cat} | {bucket['tasks']} | {bucket['usable']} | {bucket['pass']} | {bucket['refused']} |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_model(
    *,
    label: str,
    model_path: str,
    base_cfg: dict[str, Any],
    tasks_file: Path,
    out_dir: Path,
    llama_server: str,
    n_ctx: int,
    n_gpu_layers: int,
    threads: int,
    temperature: float,
    worker_max_output: int,
    timeout: float,
    gateway_api_key: str,
) -> dict[str, Any]:
    """Start llama-server + gateway on fresh ports, run the task file, clean up."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    llama_port = free_port()
    gateway_port = free_port()
    cfg = _run_config(
        base_cfg=base_cfg,
        model_path=model_path,
        llama_port=llama_port,
        out_dir=out_dir,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        temperature=temperature,
        worker_max_output=worker_max_output,
    )
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    llama_log = open(out_dir / "llama.log", "w", encoding="utf-8")  # noqa: SIM115
    gw_log = open(out_dir / "gateway.log", "w", encoding="utf-8")  # noqa: SIM115
    llama_proc: subprocess.Popen[bytes] | None = None
    gw_proc: subprocess.Popen[bytes] | None = None
    status: dict[str, Any] = {
        "label": label,
        "model_path": model_path,
        "tasks_file": tasks_file.name,
        "n_tasks": len(tasks),
    }
    try:
        llama_proc = subprocess.Popen(
            [
                llama_server,
                "-m",
                model_path,
                "--host",
                "127.0.0.1",
                "--port",
                str(llama_port),
                "-ngl",
                str(n_gpu_layers),
                "--ctx-size",
                str(n_ctx),
                "-np",
                "1",
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "-t",
                str(threads),
            ],
            stdout=llama_log,
            stderr=subprocess.STDOUT,
        )
        if not _wait_health(f"http://127.0.0.1:{llama_port}/health", llama_proc, 360, 3.0):
            status["error"] = "llama-server did not become healthy"
            return status

        gw_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "outfall.cli",
                "serve",
                "--config",
                str(cfg_path),
                "--port",
                str(gateway_port),
                "--api-key",
                gateway_api_key,
            ],
            cwd=str(PYTHON_DIR),
            stdout=gw_log,
            stderr=subprocess.STDOUT,
        )
        if not _wait_health(f"http://127.0.0.1:{gateway_port}/health", gw_proc, 60, 2.0):
            status["error"] = "gateway did not become healthy"
            return status

        results: list[dict[str, Any]] = []
        base = f"http://127.0.0.1:{gateway_port}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {gateway_api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=timeout) as client:
            for task in tasks:
                task_id = task["id"]
                # ADR-016: no max_tokens field on the frontier request.
                payload = {
                    "model": "router",
                    "messages": [{"role": "user", "content": task["prompt"]}],
                    "temperature": temperature,
                }
                started = time.time()
                error: str | None = None
                data: dict[str, Any] | None = None
                http_status: int | None = None
                try:
                    response = client.post(base, headers=headers, json=payload)
                    http_status = response.status_code
                    try:
                        parsed = response.json()
                        data = parsed if isinstance(parsed, dict) else None
                    except Exception:  # noqa: BLE001 — non-JSON error body
                        data = None
                except Exception as err:  # noqa: BLE001 — recorded as a failed row
                    error = str(err)[:300]
                elapsed = round(time.time() - started, 2)
                rec: dict[str, Any] = {
                    "id": task_id,
                    "category": task.get("category"),
                    "difficulty": task.get("difficulty"),
                    "prompt": task["prompt"],
                    "status": http_status,
                    "elapsed_s": elapsed,
                    "error": error,
                }
                if data is not None:
                    rec["model"] = data.get("model")
                    rec["usage"] = data.get("usage")
                    rec["outfall"] = data.get("outfall")
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    rec["content"] = message.get("content")
                    rec["finish_reason"] = choice.get("finish_reason")
                    if data.get("error") is not None:
                        rec["error_body"] = data.get("error")
                content = rec.get("content") or ""
                rec["classification"] = classify(rec)
                evaluation = evaluate(content, task.get("checks") or {})
                rec.update(evaluation)
                rec["pass"] = rec["classification"] == "usable" and evaluation["checks_ok"]
                (out_dir / f"{task_id}.json").write_text(
                    json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                results.append(rec)
                print(
                    f"[{label}] {task_id} {http_status} route={(rec.get('outfall') or {}).get('route')} "
                    f"crossed={(rec.get('outfall') or {}).get('crossed')} cls={rec['classification']} "
                    f"checks={evaluation['checks_passed']}/{evaluation['checks_total']} "
                    f"pass={rec['pass']} t={elapsed}s",
                    flush=True,
                )

        status["aggregate"] = _aggregate(results)
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "tasks": [
                        {
                            key: row.get(key)
                            for key in (
                                "id",
                                "category",
                                "difficulty",
                                "status",
                                "model",
                                "outfall",
                                "classification",
                                "pass",
                                "checks_passed",
                                "checks_total",
                                "failures",
                                "elapsed_s",
                            )
                        }
                        for row in results
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_summary_md(out_dir, status, results)
        return status
    finally:
        for proc in (gw_proc, llama_proc):
            kill_tree(proc)
        time.sleep(1.0)
        llama_log.close()
        gw_log.close()
        with contextlib.suppress(OSError):
            cfg_path.unlink()  # never leave a config with a provider key behind


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="run label, e.g. granite-4.2-3b")
    parser.add_argument("--model-path", required=True, help="path to the local GGUF model")
    parser.add_argument(
        "--config",
        required=True,
        help="Outfall config JSON carrying providers/delegation (a key is read, never copied to results)",
    )
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS), help="task file (default: 50-task rubric suite)")
    parser.add_argument(
        "--out-dir", default="", help="output directory (default: <repo>/evidence/hybrid-bench/<label>)"
    )
    parser.add_argument("--llama-server", default="llama-server", help="llama-server executable")
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--worker-max-output", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=CLIENT_TIMEOUT_S, help="per-task client timeout (900 s)")
    parser.add_argument("--gateway-api-key", default="test-token", help="local gateway auth token")
    args = parser.parse_args(argv)

    tasks_path = Path(args.tasks)
    if not tasks_path.is_absolute():
        tasks_path = (Path.cwd() / tasks_path).resolve()
    base_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else REPO_DIR / "evidence" / "hybrid-bench" / args.label
    status = run_model(
        label=args.label,
        model_path=args.model_path,
        base_cfg=base_cfg,
        tasks_file=tasks_path,
        out_dir=out_dir,
        llama_server=args.llama_server,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        threads=args.threads,
        temperature=args.temperature,
        worker_max_output=args.worker_max_output,
        timeout=args.timeout,
        gateway_api_key=args.gateway_api_key,
    )
    print("== DONE", args.label, json.dumps(status.get("aggregate", status), ensure_ascii=False), flush=True)
    return 0 if "aggregate" in status else 1


if __name__ == "__main__":
    raise SystemExit(main())
