"""Build and manage the pinned local llama.cpp server."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from sftmill.teachers.openai_compat import messages_for_chat_api

logger = logging.getLogger("sftmill.local_llama")

UPSTREAM_COMMIT = (
    Path(__file__).resolve().parent / "_vendor" / "llama.cpp" / "UPSTREAM_COMMIT"
).read_text(encoding="utf-8").strip()
SUPPORTED_BACKENDS = {"cpu", "cuda", "hip", "metal", "vulkan"}
SUPPORTED_CACHE_TYPES = {
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"
}
_GGUF_FIXED_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


class LlamaServerError(RuntimeError):
    """A build, startup, or request failure from the bundled llama.cpp server."""


def _read_exact(handle, size: int) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise ValueError("truncated GGUF metadata")
    return value


def _read_u64(handle) -> int:
    import struct

    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _read_gguf_string(handle, *, materialize: bool) -> bytes | None:
    length = _read_u64(handle)
    if length > 1_073_741_824:
        raise ValueError("GGUF string length is unreasonably large")
    if not materialize:
        handle.seek(length, os.SEEK_CUR)
        return None
    if length > 8 * 1024 * 1024:
        raise ValueError("GGUF chat template is larger than 8 MiB")
    return _read_exact(handle, length)


def _skip_gguf_value(handle, value_type: int) -> None:
    import struct

    if value_type == 8:
        _read_gguf_string(handle, materialize=False)
        return
    if value_type == 9:
        element_type = struct.unpack("<I", _read_exact(handle, 4))[0]
        count = _read_u64(handle)
        if element_type == 8:
            for _ in range(count):
                _read_gguf_string(handle, materialize=False)
            return
        element_size = _GGUF_FIXED_SIZES.get(element_type)
        if element_size is None:
            raise ValueError(f"unsupported GGUF array element type {element_type}")
        handle.seek(element_size * count, os.SEEK_CUR)
        return
    size = _GGUF_FIXED_SIZES.get(value_type)
    if size is None:
        raise ValueError(f"unsupported GGUF metadata type {value_type}")
    handle.seek(size, os.SEEK_CUR)


def read_gguf_chat_template(path: str | Path) -> str | None:
    """Read tokenizer.chat_template from a GGUF metadata header."""
    import struct

    with Path(path).open("rb") as handle:
        if _read_exact(handle, 4) != b"GGUF":
            raise ValueError("file does not have a GGUF header")
        version = struct.unpack("<I", _read_exact(handle, 4))[0]
        if version not in {2, 3}:
            raise ValueError(f"unsupported GGUF version {version}")
        _read_exact(handle, 8)  # tensor count
        metadata_count = _read_u64(handle)
        if metadata_count > 1_000_000:
            raise ValueError("GGUF metadata entry count is unreasonably large")
        file_size = Path(path).stat().st_size
        for _ in range(metadata_count):
            key_bytes = _read_gguf_string(handle, materialize=True)
            key = key_bytes.decode("utf-8", errors="replace")
            value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
            if key == "tokenizer.chat_template" and value_type == 8:
                template = _read_gguf_string(handle, materialize=True)
                return template.decode("utf-8", errors="replace") if template else None
            _skip_gguf_value(handle, value_type)
            if handle.tell() > file_size:
                raise ValueError("GGUF metadata extends past end of file")
    return None


def _cache_root() -> Path:
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "sftmill"
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "sftmill" / "cache"
    return Path.home() / ".cache" / "sftmill"


def _server_candidates(build_dir: Path) -> list[Path]:
    names = ["llama-server.exe", "llama-server"] if os.name == "nt" else ["llama-server"]
    candidates = [
        build_dir / "bin" / name for name in names
    ] + [
        build_dir / "bin" / "Release" / name for name in names
    ]
    candidates.extend(
        path for path in build_dir.rglob("*")
        if path.is_file() and path.name in names
    )
    return candidates


def _tail(path: Path, lines: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def build_llama_server(
    backend: str = "cpu",
    *,
    build_jobs: int | None = None,
) -> Path:
    """Build the pinned llama-server on demand and return its executable path."""
    backend = str(backend).lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"unsupported llama.cpp backend {backend!r}")
    source = Path(__file__).resolve().parent / "_vendor" / "llama.cpp"
    if not (source / "CMakeLists.txt").is_file():
        raise LlamaServerError("bundled llama.cpp source is missing from this installation")

    build_dir = _cache_root() / "llama.cpp" / UPSTREAM_COMMIT / backend
    existing = next((path for path in _server_candidates(build_dir) if path.is_file()), None)
    if existing:
        return existing
    if not shutil.which("cmake"):
        raise LlamaServerError(
            "CMake is required to build the local inference server. "
            "Install CMake and a C++ compiler, then retry."
        )

    build_dir.parent.mkdir(parents=True, exist_ok=True)
    build_log = build_dir.parent / f"{backend}-build.log"
    cmake_flags = {
        "GGML_CUDA": "OFF",
        "GGML_HIP": "OFF",
        "GGML_METAL": "OFF",
        "GGML_VULKAN": "OFF",
    }
    backend_flag = {
        "cuda": "GGML_CUDA",
        "hip": "GGML_HIP",
        "metal": "GGML_METAL",
        "vulkan": "GGML_VULKAN",
    }.get(backend)
    if backend_flag:
        cmake_flags[backend_flag] = "ON"
    configure = [
        "cmake",
        "-S", str(source),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_COMMON=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DLLAMA_OPENSSL=OFF",
        *[f"-D{name}={value}" for name, value in cmake_flags.items()],
    ]
    build = ["cmake", "--build", str(build_dir), "--config", "Release", "--target", "llama-server"]
    if build_jobs is None:
        build_jobs = min(8, max(1, os.cpu_count() or 1))
    build.extend(["--parallel", str(max(1, int(build_jobs)))])

    logger.info("building pinned llama.cpp server backend=%s commit=%s", backend, UPSTREAM_COMMIT)
    with build_log.open("w", encoding="utf-8") as log:
        for command in (configure, build):
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            try:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            except FileNotFoundError as exc:
                raise LlamaServerError("CMake could not be started") from exc
            except subprocess.CalledProcessError as exc:
                details = _tail(build_log)
                raise LlamaServerError(
                    f"llama.cpp build failed (see {build_log}).\n{details}"
                ) from exc

    executable = next((path for path in _server_candidates(build_dir) if path.is_file()), None)
    if executable is None:
        raise LlamaServerError(f"CMake completed but llama-server was not found under {build_dir}")
    if os.name != "nt":
        executable.chmod(executable.stat().st_mode | 0o111)
    return executable


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _get_json(url: str, *, timeout: float = 2.0) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise LlamaServerError(f"unexpected JSON response from {url}")
    return value


def sha256_file(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalLlamaServer:
    """Managed localhost llama-server process for a single GGUF model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        backend: str = "cpu",
        build_jobs: int | None = None,
        server_path: str | Path | None = None,
        lora_path: str | Path | None = None,
        cache_type_k: str = "f16",
        cache_type_v: str = "f16",
        ctx_size: int | None = None,
        chat_template: str | None = None,
        startup_timeout: float = 900,
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        self.backend = backend
        self.build_jobs = build_jobs
        self.server_path = (
            Path(server_path).expanduser().absolute() if server_path is not None else None
        )
        self.lora_path = Path(lora_path).expanduser().resolve() if lora_path is not None else None
        self.cache_type_k = str(cache_type_k).lower()
        self.cache_type_v = str(cache_type_v).lower()
        self.ctx_size = int(ctx_size) if ctx_size is not None else None
        self.chat_template = chat_template
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self.base_url = ""
        self.props: dict = {}
        self.vocab_size: int | None = None
        self.chat_template_source = ""
        self.server_executable: Path | None = None
        self.server_commit: str | None = None

    def _server_command(self, executable: Path, port: int) -> list[str]:
        command = [
            str(executable),
            "--model", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", "sftmill-local",
            "--parallel", "1",
            "--jinja",
            "--gpu-layers", "0" if self.backend == "cpu" else "all",
            "--cache-type-k", self.cache_type_k,
            "--cache-type-v", self.cache_type_v,
        ]
        if self.ctx_size is not None:
            command.extend(["--ctx-size", str(self.ctx_size)])
        if self.lora_path is not None:
            command.extend(["--lora", str(self.lora_path)])
        if self.chat_template:
            template_path = Path(self.chat_template).expanduser()
            if template_path.is_file():
                command.extend(["--chat-template-file", str(template_path.resolve())])
            else:
                command.extend(["--chat-template", self.chat_template])
        return command

    @staticmethod
    def _revision_for_executable(executable: Path) -> str | None:
        for root in executable.resolve().parents:
            if not (root / ".git").exists():
                continue
            try:
                result = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            return result.stdout.strip() or None
        return None

    def __enter__(self) -> LocalLlamaServer:
        if self.cache_type_k not in SUPPORTED_CACHE_TYPES:
            raise ValueError(f"unsupported KV cache K type {self.cache_type_k!r}")
        if self.cache_type_v not in SUPPORTED_CACHE_TYPES:
            raise ValueError(f"unsupported KV cache V type {self.cache_type_v!r}")
        if self.ctx_size is not None and self.ctx_size < 1:
            raise ValueError("ctx_size must be positive")
        if self.lora_path is not None and not self.lora_path.is_file():
            raise LlamaServerError(f"GGUF LoRA adapter does not exist: {self.lora_path}")
        if not self.model_path.is_file():
            raise LlamaServerError(f"GGUF model file does not exist: {self.model_path}")
        if not self.chat_template:
            try:
                embedded_template = read_gguf_chat_template(self.model_path)
            except (OSError, ValueError) as exc:
                raise LlamaServerError(f"could not read GGUF chat-template metadata: {exc}") from exc
            if not embedded_template or not embedded_template.strip():
                raise LlamaServerError(
                    "the GGUF has no embedded chat template; pass --chat-template with "
                    "a llama.cpp template name or Jinja template file"
                )
        if self.server_path is None:
            executable = build_llama_server(self.backend, build_jobs=self.build_jobs)
            self.server_commit = UPSTREAM_COMMIT
        else:
            executable = self.server_path
            if not executable.is_file():
                raise LlamaServerError(f"llama-server executable does not exist: {executable}")
            if os.name != "nt" and not os.access(executable, os.X_OK):
                raise LlamaServerError(f"llama-server is not executable: {executable}")
            self.server_commit = self._revision_for_executable(executable)
        self.server_executable = executable
        port = _free_local_port()
        self.base_url = f"http://127.0.0.1:{port}"
        command = self._server_command(executable, port)

        log_dir = _cache_root() / "server-logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"llama-server-{port}.log"
        log_handle = self.log_path.open("w", encoding="utf-8")
        try:
            server_env = os.environ.copy()
            resolved_executable_dir = executable.resolve().parent
            if any(resolved_executable_dir.glob("*.so")):
                library_dir = str(resolved_executable_dir)
                existing_library_path = server_env.get("LD_LIBRARY_PATH")
                server_env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    part for part in (library_dir, existing_library_path) if part
                )
            self.process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=server_env,
            )
        finally:
            log_handle.close()

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                details = _tail(self.log_path)
                self.close()
                raise LlamaServerError(
                    f"llama-server exited during startup (see {self.log_path}).\n{details}"
                )
            try:
                _get_json(self.base_url + "/health", timeout=2)
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(0.25)
        else:
            details = _tail(self.log_path)
            self.close()
            raise LlamaServerError(
                f"llama-server did not become ready within {self.startup_timeout:g}s "
                f"(see {self.log_path}).\n{details}"
            )

        try:
            self.props = _get_json(self.base_url + "/props", timeout=10)
            if not str(self.props.get("chat_template") or "").strip():
                raise LlamaServerError("llama-server did not report an active chat template")
            model_info = _get_json(self.base_url + "/v1/models", timeout=10)
            self.vocab_size = _extract_vocab_size(model_info)
            self.chat_template_source = (
                "override" if self.chat_template else "gguf-metadata"
            )
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def _extract_vocab_size(model_response: dict) -> int | None:
    models = list(model_response.get("models") or [])
    models.extend(model_response.get("data") or [])
    for model in models:
        meta = model.get("meta") or {}
        if meta.get("n_vocab") is not None:
            return int(meta["n_vocab"])
    return None


class LlamaChatClient:
    """Non-streaming chat client that requests token probabilities when enabled."""

    def __init__(
        self,
        base_url: str,
        *,
        capture_probs: bool,
        temperature: float,
        top_p: float,
        seed: int | None,
        max_tokens: int,
        chat_template_kwargs: dict | None = None,
        timeout: float = 600,
    ):
        self.base_url = base_url.rstrip("/")
        self.capture_probs = capture_probs
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.max_tokens = max_tokens
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.timeout = timeout

    def complete(self, messages: list[dict]) -> dict:
        payload: dict = {
            "model": "sftmill-local",
            "messages": messages_for_chat_api(messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        if self.capture_probs:
            payload.update(
                {
                    "logprobs": True,
                    "top_logprobs": 256,
                    "post_sampling_probs": False,
                }
            )
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise LlamaServerError(f"llama-server returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LlamaServerError(f"could not reach llama-server: {exc}") from exc
        try:
            choice = body["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlamaServerError("llama-server returned an invalid chat response") from exc
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise LlamaServerError("local trace generation currently requires a text response")
        probs = (choice.get("logprobs") or {}).get("content") or []
        if self.capture_probs and not isinstance(probs, list):
            raise LlamaServerError("llama-server returned an invalid logprobs payload")
        return {
            "content": content or "",
            "reasoning_content": message.get("reasoning_content"),
            "tool_calls": message.get("tool_calls"),
            "finish_reason": choice.get("finish_reason"),
            "token_probabilities": probs,
            "usage": body.get("usage"),
            "timings": body.get("timings"),
        }
