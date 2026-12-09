"""Generate local trace rows and their optional token-probability records."""

from __future__ import annotations

import json
import logging

from sftmill.generate.filters import accept
from sftmill.generate.interpret import extract_graded_answer, interpret_teacher
from sftmill.generate.traces import _open_assistant, _student_system, _user_turns
from sftmill.logits_dataset import TOP_K, token_positions_from_response
from sftmill.schema import validate_example

logger = logging.getLogger("sftmill.generate.local_traces")


def _initial_messages(task: dict, student_system: str | None) -> list[dict]:
    messages = [dict(message) for message in task.get("messages") or [] if message.get("role") != "user"]
    if task.get("match") == "open":
        messages = [message for message in messages if message.get("role") != "system"]
        if student_system:
            messages.insert(0, {"role": "system", "content": student_system})
    elif student_system and not any(message.get("role") == "system" for message in messages):
        messages.insert(0, {"role": "system", "content": student_system})
    return messages


def _completion_text(raw: dict) -> str:
    content = raw.get("content")
    if isinstance(content, str) and content:
        return content
    pieces = [
        str(token.get("token") or "")
        for token in raw.get("token_probabilities") or []
        if isinstance(token, dict)
    ]
    return "".join(pieces)


def generate_local_trace(
    task: dict,
    client,
    *,
    run_id: str,
    example_id: str,
    capture_probs: bool,
) -> tuple[dict | None, list[dict]]:
    """Generate one trace; return the accepted SFT example and turn sidecars."""
    if task.get("kind", "trace") != "trace":
        return None, []
    task_id = str(task.get("id") or task.get("task_id") or "?")
    messages = _initial_messages(task, _student_system(task))
    turns = _user_turns(task)
    if not turns:
        logger.warning("local trace rejected task=%s (no user turns)", task_id)
        return None, []

    sidecars: list[dict] = []
    for turn_index, turn in enumerate(turns):
        messages.append({"role": "user", "content": turn})
        context = [dict(message) for message in messages]
        raw = client.complete(context)
        accept_truncated = (
            task.get("match") == "open"
            and task.get("allow_truncated_teacher") is True
        )
        if raw.get("finish_reason") == "length" and not accept_truncated:
            logger.warning("local trace rejected task=%s turn=%s (hit max_tokens)", task_id, turn_index)
            return None, []
        if raw.get("tool_calls"):
            logger.warning("local trace rejected task=%s turn=%s (unexpected tool call)", task_id, turn_index)
            return None, []

        if task.get("match") == "open":
            # A fixed-length continuation is a complete distillation target
            # even when it ends at the requested token cap. Keep this opt-in
            # narrow to open-ended tasks so ordinary trace filtering retains
            # its existing completeness check.
            accepted_raw = (
                {**raw, "finish_reason": "stop"}
                if accept_truncated and raw.get("finish_reason") == "length"
                else raw
            )
            assistant = _open_assistant(accepted_raw)
        else:
            assistant = interpret_teacher(raw)
            if task.get("match") == "contains" and task.get("answer") is not None:
                assistant["content"] = extract_graded_answer(raw, str(task["answer"]))
        if assistant is None:
            logger.warning("local trace rejected task=%s turn=%s", task_id, turn_index)
            return None, []
        messages.append(assistant)

        if capture_probs:
            positions = token_positions_from_response(
                raw.get("token_probabilities") or [],
                top_k=TOP_K,
            )
            sidecars.append(
                {
                    "run_id": run_id,
                    "example_id": example_id,
                    "task_id": task_id,
                    "group_id": str(task["group_id"]) if task.get("group_id") else None,
                    "turn_index": turn_index,
                    "context_json": json.dumps(context, ensure_ascii=False),
                    "generated_text": _completion_text(raw),
                    "stored_sft_text": json.dumps(assistant, ensure_ascii=False),
                    "positions": positions,
                }
            )

    example = {
        "kind": "trace",
        "task_id": task_id,
        "example_id": example_id,
        "messages": messages,
    }
    if task.get("group_id"):
        example["group_id"] = task["group_id"]
    if task.get("answer") is not None:
        example["answer"] = task["answer"]
    if not accept(example, task):
        logger.warning("local trace rejected task=%s by task filters", task_id)
        return None, []
    return validate_example(example), sidecars
