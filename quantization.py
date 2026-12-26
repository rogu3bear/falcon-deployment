"""Choose and apply quantization from what the machine can do, not from its name."""
import importlib.util
import logging

import torch


def choose_quantization(requested, cuda_available=None, bitsandbytes_installed=None):
    """
    Return "4bit" (bitsandbytes on an NVIDIA GPU), "dynamic" (8-bit on the CPU,
    including macOS), or None when quantization was not requested or is impossible.
    """
    if not requested:
        return None
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if bitsandbytes_installed is None:
        bitsandbytes_installed = importlib.util.find_spec("bitsandbytes") is not None
    if cuda_available:
        if bitsandbytes_installed:
            return "4bit"
        logging.warning("Install bitsandbytes to quantize on an NVIDIA GPU. Proceeding without quantization.")
        return None
    if any(engine != "none" for engine in torch.backends.quantized.supported_engines):
        return "dynamic"
    logging.warning("This PyTorch build has no quantization engine. Proceeding without quantization.")
    return None


def quantize_linear_layers(model):
    """
    Convert every linear layer to dynamic 8-bit, in place, and return how many changed.

    Falcon's layers are a subclass of torch.nn.Linear, which
    torch.quantization.quantize_dynamic skips, so each one is rebuilt as a plain
    linear layer first. Going layer by layer keeps only one layer in float32.
    """
    count = _quantize_children(model)
    # Quantized layers exchange float32 values, so the few remaining weights must match.
    model.float()
    return count


def _quantize_children(module):
    count = 0
    for name, child in module.named_children():
        if isinstance(child, torch.nn.Linear):
            plain = torch.nn.Linear(
                child.in_features, child.out_features, bias=child.bias is not None, device="meta"
            )
            plain.weight = torch.nn.Parameter(child.weight.detach().float(), requires_grad=False)
            if child.bias is not None:
                plain.bias = torch.nn.Parameter(child.bias.detach().float(), requires_grad=False)
            quantized = torch.quantization.quantize_dynamic(
                torch.nn.Sequential(plain), {torch.nn.Linear}, dtype=torch.qint8, inplace=True
            )
            setattr(module, name, quantized[0])
            count += 1
        else:
            count += _quantize_children(child)
    return count
