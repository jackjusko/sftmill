import pytest

from sftmill.local_llama import LlamaServerError, LocalLlamaServer


def test_external_server_command_uses_cache_types_and_template(tmp_path):
    model = tmp_path / "model.gguf"
    server = tmp_path / "llama-server"
    template = tmp_path / "chat.jinja"
    lora = tmp_path / "adapter.gguf"
    model.touch()
    server.touch()
    lora.touch()
    template.write_text("template")

    managed = LocalLlamaServer(
        model,
        backend="cuda",
        server_path=server,
        lora_path=lora,
        cache_type_k="q8_0",
        cache_type_v="q5_1",
        ctx_size=17408,
        chat_template=template,
    )

    command = managed._server_command(server, 8111)
    assert command[0] == str(server)
    assert command[command.index("--gpu-layers") + 1] == "all"
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "q5_1"
    assert command[command.index("--ctx-size") + 1] == "17408"
    assert command[command.index("--lora") + 1] == str(lora.resolve())
    assert command[command.index("--chat-template-file") + 1] == str(template)


def test_invalid_cache_type_is_rejected_before_model_validation(tmp_path):
    managed = LocalLlamaServer(tmp_path / "missing.gguf", cache_type_k="q3_k")

    with pytest.raises(ValueError, match="unsupported KV cache K type"):
        managed.__enter__()


def test_server_path_must_exist_when_starting(tmp_path):
    model = tmp_path / "model.gguf"
    model.touch()
    managed = LocalLlamaServer(
        model,
        server_path=tmp_path / "missing-server",
        chat_template="qwen3",
    )

    with pytest.raises(LlamaServerError, match="llama-server executable does not exist"):
        managed.__enter__()
