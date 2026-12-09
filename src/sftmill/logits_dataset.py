"""Typed Parquet sidecar for per-token local model probabilities."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

TOP_K = 256


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet logits output requires PyArrow. Install it with: "
            "pip install 'sftmill[logits]'"
        ) from exc
    return pa, pq


def _as_float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _as_float16_down(value: float) -> float:
    """Round a probability down to an exactly representable IEEE float16."""
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"probability must be finite and in [0, 1], got {value!r}")
    encoded = struct.pack("<e", value)
    rounded = struct.unpack("<e", encoded)[0]
    if rounded > value:
        bits = struct.unpack("<H", encoded)[0]
        rounded = struct.unpack("<e", struct.pack("<H", bits - 1))[0]
    return rounded


def _probability_from_logprob(value) -> float:
    if value is None:
        return 0.0
    logprob = float(value)
    if math.isnan(logprob) or logprob > 1e-6:
        raise ValueError(f"invalid normalized log-probability {value!r}")
    if logprob == -math.inf:
        return 0.0
    try:
        return math.exp(logprob)
    except OverflowError as exc:
        raise ValueError(f"invalid normalized log-probability {value!r}") from exc


def token_positions_from_response(
    token_probabilities: list[dict],
    *,
    top_k: int = TOP_K,
) -> list[dict]:
    """Convert llama-server logprobs into normalized probability positions."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not token_probabilities:
        raise ValueError("llama-server did not return token probabilities")

    positions: list[dict] = []
    for index, token in enumerate(token_probabilities):
        if not isinstance(token, dict) or token.get("id") is None:
            raise ValueError(f"missing target token ID at output position {index}")
        target_logprob = token.get("logprob")
        if target_logprob is None:
            raise ValueError(f"missing target log-probability at output position {index}")
        target_logprob = float(target_logprob)
        if math.isnan(target_logprob) or target_logprob > 1e-6:
            raise ValueError(f"invalid normalized target log-probability at output position {index}")

        candidates = token.get("top_logprobs")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"missing top-token candidates at output position {index}")
        candidates = candidates[:top_k]
        candidate_ids: list[int] = []
        candidate_probs: list[float] = []
        seen: set[int] = set()
        for candidate in candidates:
            if not isinstance(candidate, dict) or candidate.get("id") is None:
                raise ValueError(f"missing candidate token ID at output position {index}")
            token_id = int(candidate["id"])
            if token_id in seen:
                raise ValueError(f"duplicate candidate token ID {token_id} at position {index}")
            seen.add(token_id)
            candidate_ids.append(token_id)
            candidate_probs.append(_as_float16_down(_probability_from_logprob(candidate.get("logprob"))))

        sum_top = math.fsum(candidate_probs)
        if sum_top > 1.0:
            raise ValueError(
                f"top-token probabilities exceed one at output position {index}: {sum_top}"
            )
        positions.append(
            {
                "token_id": int(token["id"]),
                "target_logprob": _as_float32(target_logprob),
                "top_token_ids": candidate_ids,
                "top_probs": candidate_probs,
                "tail_mass": _as_float32(max(0.0, 1.0 - sum_top)),
            }
        )
    return positions


class ProbabilityParquetWriter:
    """Stream one Parquet row per accepted assistant response turn."""

    def __init__(
        self,
        path: str | Path,
        manifest: dict,
        *,
        batch_size: int = 64,
    ):
        pa, pq = require_pyarrow()
        self.pa = pa
        self.pq = pq
        self.path = Path(path)
        if self.path.suffix.lower() != ".parquet":
            raise ValueError("--probs-out must name a .parquet file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        position_type = pa.struct(
            [
                pa.field("token_id", pa.int32(), nullable=False),
                pa.field("target_logprob", pa.float32(), nullable=False),
                pa.field("top_token_ids", pa.list_(pa.int32()), nullable=False),
                pa.field("top_probs", pa.list_(pa.float16()), nullable=False),
                pa.field("tail_mass", pa.float32(), nullable=False),
            ]
        )
        self.schema = pa.schema(
            [
                pa.field("run_id", pa.string(), nullable=False),
                pa.field("example_id", pa.string(), nullable=False),
                pa.field("task_id", pa.string(), nullable=False),
                pa.field("group_id", pa.string()),
                pa.field("turn_index", pa.int32(), nullable=False),
                pa.field("context_json", pa.large_string(), nullable=False),
                pa.field("generated_text", pa.large_string(), nullable=False),
                pa.field("stored_sft_text", pa.large_string(), nullable=False),
                pa.field("positions", pa.large_list(position_type), nullable=False),
            ],
            metadata={
                b"sftmill_schema": b"top-probabilities-v1",
                b"sftmill_manifest": json.dumps(manifest, sort_keys=True).encode("utf-8"),
            },
        )
        self.writer = pq.ParquetWriter(
            self.path,
            self.schema,
            compression="zstd",
            version="2.6",
        )
        self.manifest = manifest
        self.batch_size = max(1, int(batch_size))
        self.rows: list[dict] = []
        self.written = 0

    @property
    def manifest_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".manifest.json")

    def write(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        table = self.pa.Table.from_pylist(self.rows, schema=self.schema)
        self.writer.write_table(table)
        self.written += len(self.rows)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()
        temporary = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({**self.manifest, "sidecar_rows": self.written}, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)

    def __enter__(self) -> ProbabilityParquetWriter:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
