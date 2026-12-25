import runpy
import sys
from pathlib import Path

import pytest
import torch
import transformers
from transformers import FalconConfig, FalconForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def tiny_falcon():
    torch.manual_seed(0)
    config = FalconConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        bos_token_id=1, eos_token_id=2,
    )
    return FalconForCausalLM(config).eval()


@pytest.mark.parametrize("requested, cuda, bitsandbytes, expected", [
    (True, True, True, "4bit"),
    (True, True, False, None),
    (True, False, True, "dynamic"),
    (True, False, False, "dynamic"),
    (False, True, True, None),
    (False, False, False, None),
])
def test_method_follows_the_hardware(requested, cuda, bitsandbytes, expected):
    from quantization import choose_quantization
    assert choose_quantization(requested, cuda, bitsandbytes) == expected


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
@pytest.mark.parametrize("quantize", [True, False])
def test_generated_app_quantizes_every_layer_on_cpu(tmp_path, monkeypatch, system, quantize):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    # Published Falcon weights are stored as bfloat16
    original = tiny_falcon()
    original.to(torch.bfloat16).save_pretrained(tmp_path / "model")

    import deploy
    source = deploy.setup_flask_api(str(tmp_path / "model"), 8500, quantize, 0)
    deploy.write_script(source, "app.py", str(tmp_path))
    app = runpy.run_path(str(tmp_path / "app.py"))
    app["load_model"]()

    model = app["load_model"].__globals__["model"]
    linear = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    quantized = [m for m in model.modules() if type(m) is torch.ao.nn.quantized.dynamic.Linear]
    assert (len(linear), len(quantized)) == ((0, 9) if quantize else (9, 0))
    tokens = torch.tensor([[3, 4, 5]])
    assert model.generate(tokens, max_length=6, attention_mask=torch.ones_like(tokens)).shape[0] == 1
    if quantize:
        with torch.no_grad():
            expected = original.float()(tokens).logits.flatten()
            actual = model(tokens).logits.flatten()
        assert torch.nn.functional.cosine_similarity(actual, expected, dim=0) > 0.99


def test_gpu_memory_is_keyed_by_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (1000, 2000))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    seen = {}
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained",
        lambda *a, **k: seen.update(k) or tiny_falcon(),
    )
    import deploy
    app_path = deploy.write_script(deploy.setup_flask_api("x", 8500, False, 0), "app.py", str(tmp_path))
    runpy.run_path(app_path)["load_model"]()
    assert {k: v for k, v in seen["max_memory"].items() if k != "cpu"} == {0: 900, 1: 900}
