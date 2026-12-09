import json
import math
from types import SimpleNamespace

import pytest

from sftmill.generate.local_traces import generate_local_trace
from sftmill.local_llama import (
    LlamaChatClient,
    _extract_vocab_size,
    read_gguf_chat_template,
)
from sftmill.logits_dataset import ProbabilityParquetWriter, token_positions_from_response


def _token(token_id, logprob, candidates):
    return {
        "id": token_id,
        "token": f"t{token_id}",
        "logprob": logprob,
        "top_logprobs": [
            {"id": candidate_id, "token": f"t{candidate_id}", "logprob": candidate_logprob}
            for candidate_id, candidate_logprob in candidates
        ],
    }


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.contexts = []

    def complete(self, messages):
        self.contexts.append([dict(message) for message in messages])
        return self.responses.pop(0)


def test_token_positions_keep_target_and_full_vocab_tail():
    response = [
        _token(7, math.log(0.1), [(1, math.log(0.6)), (2, math.log(0.25))]),
    ]
    positions = token_positions_from_response(response)
    position = positions[0]
    assert position["token_id"] == 7
    assert position["target_logprob"] == pytest.approx(math.log(0.1), rel=1e-6)
    assert position["top_token_ids"] == [1, 2]
    assert position["top_probs"][0] <= 0.6
    assert position["top_probs"][1] <= 0.25
    assert position["tail_mass"] == pytest.approx(
        1.0 - sum(position["top_probs"]), abs=1e-7
    )
    assert sum(position["top_probs"]) + position["tail_mass"] == pytest.approx(1.0, abs=1e-7)


def test_token_positions_reject_duplicate_candidate_ids():
    response = [_token(7, math.log(0.1), [(1, math.log(0.6)), (1, math.log(0.2))])]
    with pytest.raises(ValueError, match="duplicate candidate"):
        token_positions_from_response(response)


def test_token_positions_limit_candidates_to_top_256():
    candidates = [(token_id, math.log(1 / 300)) for token_id in range(300)]
    positions = token_positions_from_response(
        [_token(0, math.log(1 / 300), candidates)]
    )
    assert len(positions[0]["top_token_ids"]) == 256
    assert positions[0]["top_token_ids"] == list(range(256))


def test_token_positions_preserve_returned_eos_token_id():
    eos = _token(2, math.log(0.01), [(2, math.log(0.01)), (3, math.log(0.8))])
    eos["token"] = "</s>"
    positions = token_positions_from_response([eos])
    assert positions[0]["token_id"] == 2


def test_local_trace_emits_every_turn_and_linked_sidecars():
    client = FakeClient(
        [
            {
                "content": "I will check the premise. The result is 42.",
                "finish_reason": "stop",
                "token_probabilities": [
                    _token(5, math.log(0.7), [(5, math.log(0.7)), (6, math.log(0.2))])
                ],
            },
            {
                "content": "The final value is 42. It follows directly.",
                "finish_reason": "stop",
                "token_probabilities": [
                    _token(8, math.log(0.8), [(8, math.log(0.8)), (9, math.log(0.1))])
                ],
            },
        ]
    )
    task = {
        "id": "dialogue-01",
        "kind": "trace",
        "match": "open",
        "turns": ["Work through the first part.", "Now give the conclusion."],
        "messages": [],
    }

    example, sidecars = generate_local_trace(
        task,
        client,
        run_id="run",
        example_id="run:0:dialogue-01",
        capture_probs=True,
    )

    assert example is not None
    assert [message["role"] for message in example["messages"]] == [
        "system", "user", "assistant", "user", "assistant"
    ]
    assert len(sidecars) == 2
    assert [row["turn_index"] for row in sidecars] == [0, 1]
    assert all(row["example_id"] == example["example_id"] for row in sidecars)
    second_context = json.loads(sidecars[1]["context_json"])
    assert second_context[-1]["content"] == "Now give the conclusion."
    assert second_context[-2]["content"] == "I will check the premise. The result is 42."


def test_local_trace_rejects_bad_answer_and_ignores_trajectories():
    client = FakeClient([{"content": "not it", "finish_reason": "stop"}])
    task = {
        "id": "needle-01",
        "kind": "trace",
        "match": "exact",
        "answer": "42",
        "messages": [{"role": "user", "content": "Compute 6*7"}],
    }
    example, sidecars = generate_local_trace(
        task, client, run_id="run", example_id="e1", capture_probs=False
    )
    assert example is None
    assert sidecars == []

    trajectory = {**task, "kind": "trajectory"}
    example, sidecars = generate_local_trace(
        trajectory, client, run_id="run", example_id="e2", capture_probs=False
    )
    assert example is None
    assert sidecars == []
    assert len(client.contexts) == 1


def test_local_chat_client_requests_pre_sampling_probabilities(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "ok"},
                            "finish_reason": "stop",
                            "logprobs": {"content": [_token(1, -0.2, [(1, -0.2)])]},
                        }
                    ]
                }
            ).encode()

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LlamaChatClient(
        "http://127.0.0.1:8080",
        capture_probs=True,
        temperature=0.8,
        top_p=0.9,
        seed=17,
        max_tokens=32,
    )
    result = client.complete([{"role": "user", "content": "hi"}])
    assert captured["payload"]["logprobs"] is True
    assert captured["payload"]["top_logprobs"] == 256
    assert captured["payload"]["post_sampling_probs"] is False
    assert captured["payload"]["seed"] == 17
    assert result["content"] == "ok"
    assert len(result["token_probabilities"]) == 1


def test_extract_vocab_size_reads_model_metadata():
    assert _extract_vocab_size({"models": [{"meta": {"n_vocab": 32000}}]}) == 32000
    assert _extract_vocab_size({"data": [{"meta": {"n_vocab": 5}}]}) == 5
    assert _extract_vocab_size({"models": []}) is None


def test_read_gguf_chat_template_and_missing_metadata(tmp_path):
    import struct

    def string(value):
        encoded = value.encode()
        return struct.pack("<Q", len(encoded)) + encoded

    model = tmp_path / "template.gguf"
    model.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + string("tokenizer.chat_template")
        + struct.pack("<I", 8)
        + string("{{ messages }}")
    )
    assert read_gguf_chat_template(model) == "{{ messages }}"

    no_template = tmp_path / "no-template.gguf"
    no_template.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    assert read_gguf_chat_template(no_template) is None


def test_probability_parquet_round_trip_and_manifest(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "probabilities.parquet"
    manifest = {"run_id": "run", "vocab_size": 32000}
    row = {
        "run_id": "run",
        "example_id": "run:0:t1",
        "task_id": "t1",
        "group_id": None,
        "turn_index": 0,
        "context_json": '[{"role":"user","content":"hello"}]',
        "generated_text": "ok",
        "stored_sft_text": '{"role":"assistant","content":"ok"}',
        "positions": token_positions_from_response(
            [_token(3, math.log(0.2), [(3, math.log(0.6)), (4, math.log(0.2))])]
        ),
    }

    with ProbabilityParquetWriter(path, manifest, batch_size=1) as writer:
        writer.write(row)

    table = pq.read_table(path)
    positions = table.column("positions")[0].as_py()[0]
    assert table.schema.field("positions").type.value_type.field("top_probs").type.value_type == pa.float16()
    assert table.schema.field("positions").type.value_type.field("target_logprob").type == pa.float32()
    assert positions["token_id"] == 3
    assert positions["top_token_ids"] == [3, 4]
    assert positions["tail_mass"] == pytest.approx(1 - sum(positions["top_probs"]), abs=1e-7)
    saved_manifest = json.loads((tmp_path / "probabilities.parquet.manifest.json").read_text())
    assert saved_manifest["run_id"] == "run"
    assert saved_manifest["sidecar_rows"] == 1
