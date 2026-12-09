"""Command line for sftmill tasks and generate."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from sftmill.dataset import JsonlDatasetWriter
from sftmill.generate.local_traces import generate_local_trace
from sftmill.generate.synthesize_tasks import synthesize_tasks
from sftmill.generate.traces import generate_trace
from sftmill.generate.trajectories import generate_trajectory
from sftmill.local_llama import (
    LlamaChatClient,
    LlamaServerError,
    LocalLlamaServer,
    sha256_file,
)
from sftmill.logits_dataset import ProbabilityParquetWriter, require_pyarrow
from sftmill.log import configure_logging
from sftmill.progress import ProgressReporter
from sftmill.schema import load_jsonl
from sftmill.teachers.openai_compat import OpenAICompatibleTeacher, TeacherPool


DEFAULT_JOBS_PER_URL = 3


def parse_teacher_endpoints(
    base_urls: list[str],
    jobs: list[int] | None,
) -> list[tuple[str, int]]:
    """Pair ``--base-url`` values with ``--jobs`` counts.

    One ``--jobs`` applies to every URL. Repeating ``--jobs`` once per URL
    sets concurrency for that server. ``--jobs`` defaults to 3 per URL.
    """
    urls = [str(url).strip() for url in base_urls if str(url).strip()]
    if not urls:
        raise ValueError("at least one --base-url is required")
    if jobs is None:
        counts = [DEFAULT_JOBS_PER_URL] * len(urls)
    elif len(jobs) == 1:
        counts = [jobs[0]] * len(urls)
    elif len(jobs) == len(urls):
        counts = list(jobs)
    else:
        raise ValueError(
            f"--jobs must be given once (applied to every --base-url) or once per "
            f"--base-url (got {len(jobs)} --jobs and {len(urls)} --base-url)"
        )
    for url, count in zip(urls, counts):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"--jobs must be a positive integer (got {count} for {url})")
    return list(zip(urls, counts))


def _teachers_from_args(args) -> tuple[list[tuple[str, int]], list[OpenAICompatibleTeacher]]:
    endpoints = parse_teacher_endpoints(args.base_url, args.jobs)
    total = sum(count for _, count in endpoints)
    stream_to = _Discard() if total > 1 else None
    teachers: list[OpenAICompatibleTeacher] = []
    for url, count in endpoints:
        for _ in range(count):
            teachers.append(
                OpenAICompatibleTeacher(
                    base_url=url,
                    model=args.model,
                    api_key=args.api_key,
                    temperature=args.temperature,
                    timeout=getattr(args, "timeout", 120),
                    stream=getattr(args, "stream", True),
                    stream_to=stream_to,
                    max_tokens=getattr(args, "max_tokens", 8192),
                )
            )
    return endpoints, teachers


def _teacher_pool_from_args(args) -> TeacherPool:
    endpoints, teachers = _teachers_from_args(args)
    logging.getLogger("sftmill.generate").info(
        "teacher pool: %s (total jobs=%s)",
        ", ".join(f"{count} @ {url}" for url, count in endpoints),
        len(teachers),
    )
    return TeacherPool(teachers)


def _add_teacher_args(
    parser: argparse.ArgumentParser,
    *,
    max_tokens_default: int = 8192,
    jobs_help: str | None = None,
) -> None:
    parser.add_argument(
        "--base-url",
        action="append",
        required=True,
        metavar="URL",
        help="OpenAI-compatible API root. Repeat for each server (same --model).",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-tokens", type=int, default=max_tokens_default)
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--jobs",
        type=int,
        action="append",
        default=None,
        metavar="N",
        help=jobs_help
        or "in-flight calls for the matching --base-url (default 3). Repeat once per URL.",
    )


class _Discard:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        return None


def cmd_tasks(args) -> int:
    pool = _teacher_pool_from_args(args)
    progress = ProgressReporter("tasks", interval=args.progress_interval)
    progress.start()
    try:
        rows, shortfalls = synthesize_tasks(
            args.curriculum,
            pool,
            args.out,
            batch_size=args.batch_size,
            jobs=pool.size,
            progress=progress,
        )
    finally:
        progress.stop()
    print(f"wrote {len(rows)} tasks to {args.out}", flush=True)
    for message in shortfalls:
        print(message, flush=True)
    return 1 if shortfalls else 0


def _generate_one(task: dict, teacher, args):
    kind = task.get("kind", "trace")
    if args.kind in {"trace", "both"} and kind == "trace":
        return generate_trace(task, teacher)
    if args.kind in {"trajectory", "both"} and kind == "trajectory":
        return generate_trajectory(task, teacher, max_steps=args.max_steps)
    return None


def cmd_generate(args) -> int:
    log = logging.getLogger("sftmill.generate")
    tasks = load_jsonl(args.tasks)
    slots = _teacher_pool_from_args(args)
    selected = [
        task for task in tasks
        if (args.kind in {"trace", "both"} and task.get("kind", "trace") == "trace")
        or (args.kind in {"trajectory", "both"} and task.get("kind") == "trajectory")
    ]
    progress = ProgressReporter("generate", interval=args.progress_interval)
    progress.set(total=len(selected), processed=0, kept=0, failed=0)
    progress.start()
    written = 0
    write_lock = threading.Lock()
    workers = slots.size
    try:
        with JsonlDatasetWriter(args.out, shard_size=args.shard_size) as writer:
            def run(task: dict):
                try:
                    with slots.borrow() as teacher:
                        row = _generate_one(task, teacher, args)
                except Exception:
                    log.exception("generate failed task=%s", task.get("id"))
                    progress.bump("failed")
                    progress.bump("processed")
                    progress.set(last=task.get("id", "?"))
                    return 0
                progress.bump("processed")
                progress.set(last=task.get("id", "?"))
                if row is None:
                    return 0
                with write_lock:
                    writer.write(row)
                    count = writer.written
                progress.bump("kept")
                progress.set(written=count)
                log.info("appended %s task=%s total=%s", task.get("kind", "trace"), task.get("id"), count)
                return 1

            if workers == 1 or len(selected) <= 1:
                written = sum(run(task) for task in selected)
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(selected))) as executor:
                    written = sum(executor.map(run, selected))
    finally:
        progress.stop()
    print(f"wrote {written} rows under {args.out}", flush=True)
    return 0


def cmd_generate_local(args) -> int:
    """Generate local trace SFT rows and an optional token-probability sidecar."""
    log = logging.getLogger("sftmill.generate.local")
    if args.temperature < 0:
        log.error("--temperature must be non-negative")
        return 2
    if not 0.0 < args.top_p <= 1.0:
        log.error("--top-p must be greater than 0 and at most 1")
        return 2
    if args.max_tokens < 1:
        log.error("--max-tokens must be positive")
        return 2
    if args.build_jobs is not None and args.build_jobs < 1:
        log.error("--build-jobs must be positive")
        return 2
    if args.probs_out:
        try:
            require_pyarrow()
        except RuntimeError as exc:
            log.error("%s", exc)
            return 2

    tasks = load_jsonl(args.tasks)
    selected = [task for task in tasks if task.get("kind", "trace") == "trace"]
    run_id = uuid.uuid4().hex
    progress = ProgressReporter("generate-local", interval=args.progress_interval)
    progress.set(total=len(selected), processed=0, kept=0, failed=0)
    progress.start()
    written = 0
    probability_rows = 0
    try:
        with LocalLlamaServer(
            args.model,
            backend=args.gpu_backend,
            build_jobs=args.build_jobs,
            server_path=args.server_path,
            lora_path=args.lora,
            cache_type_k=args.cache_type_k,
            cache_type_v=args.cache_type_v,
            ctx_size=args.ctx_size,
            chat_template=args.chat_template,
        ) as server:
            manifest = None
            if args.probs_out:
                model_path = Path(args.model).expanduser().resolve()
                template_text = str(server.props.get("chat_template") or "")
                manifest = {
                    "schema_version": "top-probabilities-v1",
                    "run_id": run_id,
                    "model_filename": model_path.name,
                    "model_size_bytes": model_path.stat().st_size,
                    "model_sha256": sha256_file(model_path),
                    "llama_cpp_commit": server.server_commit,
                    "llama_cpp_build_info": server.props.get("build_info"),
                    "llama_cpp_server_path": str(server.server_executable),
                    "lora_path": str(server.lora_path) if server.lora_path else None,
                    "build_backend": args.gpu_backend,
                    "cache_type_k": args.cache_type_k,
                    "cache_type_v": args.cache_type_v,
                    "ctx_size": args.ctx_size,
                    "vocab_size": server.vocab_size,
                    "chat_template_source": server.chat_template_source,
                    "chat_template_sha256": hashlib.sha256(
                        template_text.encode("utf-8")
                    ).hexdigest(),
                    "generation": {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "seed": args.seed,
                        "max_tokens": args.max_tokens,
                            "chat_template_kwargs": (
                                {"enable_thinking": False} if args.disable_thinking else {}
                            ),
                        "probability_source": "full-vocabulary pre-sampling softmax",
                        "top_k": 256,
                        "post_sampling_probs": False,
                    },
                }
            probability_context = (
                ProbabilityParquetWriter(args.probs_out, manifest)
                if args.probs_out
                else nullcontext(None)
            )
            client = LlamaChatClient(
                server.base_url,
                capture_probs=bool(args.probs_out),
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                max_tokens=args.max_tokens,
                chat_template_kwargs=(
                    {"enable_thinking": False} if args.disable_thinking else None
                ),
                timeout=args.timeout,
            )
            with probability_context as probability_writer:
                with JsonlDatasetWriter(args.out, shard_size=args.shard_size) as writer:
                    for index, task in enumerate(selected):
                        task_id = str(task.get("id") or task.get("task_id") or index)
                        example_id = f"{run_id}:{index:08d}:{task_id}"
                        try:
                            example, turn_rows = generate_local_trace(
                                task,
                                client,
                                run_id=run_id,
                                example_id=example_id,
                                capture_probs=bool(args.probs_out),
                            )
                        except LlamaServerError:
                            raise
                        except Exception:
                            log.exception("local generation failed task=%s", task_id)
                            progress.bump("failed")
                            progress.bump("processed")
                            progress.set(last=task_id)
                            continue
                        progress.bump("processed")
                        progress.set(last=task_id)
                        if example is None:
                            continue
                        if probability_writer is not None:
                            for turn_row in turn_rows:
                                probability_writer.write(turn_row)
                            probability_rows += len(turn_rows)
                        writer.write(example)
                        written += 1
                        progress.bump("kept")
                        progress.set(written=written)
                        log.info("local trace kept task=%s total=%s", task_id, written)
        log.info("local model server stopped")
    except (LlamaServerError, OSError, ValueError, RuntimeError) as exc:
        log.error("local generation could not continue: %s", exc)
        return 2
    finally:
        progress.stop()
    suffix = f"; wrote {probability_rows} probability turns to {args.probs_out}" if args.probs_out else ""
    print(f"wrote {written} SFT rows under {args.out}{suffix}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sftmill")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more logging (-vv for debug)")
    parser.add_argument("--log-level", default=None, help="override log level (INFO, DEBUG, ...)")
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="write traces and trajectories from a teacher")
    generate.add_argument("--tasks", required=True)
    generate.add_argument("--out", required=True)
    _add_teacher_args(
        generate,
        max_tokens_default=32768,
        jobs_help="in-flight teacher calls for the matching --base-url (default 3). Repeat once per URL.",
    )
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--kind", choices=["trace", "trajectory", "both"], default="both")
    generate.add_argument("--max-steps", type=int, default=4)
    generate.add_argument(
        "--shard-size",
        type=int,
        default=1000,
        help="when --out is a directory, start a new part-XXXXXX.jsonl every N rows",
    )
    generate.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="seconds between progress lines on stderr (0 disables periodic reports)",
    )
    generate.set_defaults(func=cmd_generate)

    local_generate = sub.add_parser(
        "generate-local",
        help="generate trace SFT rows with a local llama.cpp server",
    )
    local_generate.add_argument("--tasks", required=True)
    local_generate.add_argument("--out", required=True)
    local_generate.add_argument("--model", required=True, help="path to a local GGUF model")
    local_generate.add_argument(
        "--probs-out",
        default=None,
        help="optional Parquet sidecar path for top-256 per-token probabilities",
    )
    local_generate.add_argument(
        "--gpu-backend",
        choices=["cpu", "cuda", "hip", "metal", "vulkan"],
        default="cpu",
        help="backend used when building llama.cpp (default: cpu)",
    )
    local_generate.add_argument(
        "--build-jobs",
        type=int,
        default=None,
        help="parallel C++ build jobs when llama.cpp has not been built yet",
    )
    local_generate.add_argument(
        "--server-path",
        default=None,
        help="use this existing llama-server executable instead of building the bundled source",
    )
    local_generate.add_argument(
        "--lora",
        default=None,
        help="optional GGUF LoRA adapter to load alongside the GGUF model",
    )
    cache_types = ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]
    local_generate.add_argument(
        "--cache-type-k",
        choices=cache_types,
        default="f16",
        help="K cache type passed to llama-server (default: f16)",
    )
    local_generate.add_argument(
        "--cache-type-v",
        choices=cache_types,
        default="f16",
        help="V cache type passed to llama-server (default: f16)",
    )
    local_generate.add_argument(
        "--ctx-size",
        type=int,
        default=None,
        help="optional context window size passed to llama-server",
    )
    local_generate.add_argument(
        "--chat-template",
        default=None,
        help="llama.cpp built-in template name or path to a Jinja template file",
    )
    local_generate.add_argument("--temperature", type=float, default=1.0)
    local_generate.add_argument("--top-p", type=float, default=1.0)
    local_generate.add_argument("--seed", type=int, default=None)
    local_generate.add_argument(
        "--disable-thinking",
        action="store_true",
        help="pass enable_thinking=false to compatible chat templates",
    )
    local_generate.add_argument("--max-tokens", type=int, default=32768)
    local_generate.add_argument("--timeout", type=float, default=600)
    local_generate.add_argument("--shard-size", type=int, default=1000)
    local_generate.add_argument("--progress-interval", type=float, default=30.0)
    local_generate.set_defaults(func=cmd_generate_local)

    tasks = sub.add_parser("tasks", help="synthesize tasks.jsonl from a curriculum YAML")
    tasks.add_argument("--curriculum", required=True)
    tasks.add_argument("--out", required=True)
    _add_teacher_args(
        tasks,
        jobs_help="in-flight categories for the matching --base-url (default 3). Repeat once per URL.",
    )
    tasks.add_argument("--temperature", type=float, default=0.7)
    tasks.add_argument("--batch-size", type=int, default=5)
    tasks.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="seconds between progress lines on stderr (0 disables periodic reports)",
    )
    tasks.set_defaults(func=cmd_tasks)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"tasks", "generate"}:
        try:
            parse_teacher_endpoints(args.base_url, args.jobs)
        except ValueError as exc:
            parser.error(str(exc))
    configure_logging(getattr(args, "log_level", None), getattr(args, "verbose", 0))
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
