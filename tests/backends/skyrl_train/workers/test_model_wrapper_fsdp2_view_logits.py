"""HFModelWrapper forward/backward under FSDP2 when the model returns its logits as a view (CPU, two gloo ranks).

A model whose head is padded past the real vocab and whose forward slices the logits back returns a view. FSDP2
all-gathers the root module's parameters (here ``lm_head``) in a pre-backward hook registered on that output tensor.
"""

import copy
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import LlamaConfig, LlamaForCausalLM

WORLD_SIZE = 2
VOCAB, PADDED_VOCAB = 100, 128
NUM_ACTIONS = 6


class PaddedVocabLlama(LlamaForCausalLM):
    """Llama whose head has ``PADDED_VOCAB`` rows; the forward drops the padding rows, so its logits are a view."""

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        out.logits = out.logits[..., :VOCAB]
        return out


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, port, padded_vocab, temperature, failures):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD_SIZE)
    from torch.distributed.device_mesh import init_device_mesh

    from skyrl.backends.skyrl_train.distributed.fsdp_utils import apply_fsdp2
    from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper
    from skyrl.train.config.config import FSDPConfig

    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    config = LlamaConfig(
        vocab_size=PADDED_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = (PaddedVocabLlama if padded_vocab else LlamaForCausalLM)(config)
    reference = HFModelWrapper(copy.deepcopy(model))
    sequences = torch.randint(0, VOCAB, (2, 12))
    attention_mask = torch.ones_like(sequences)
    reference(sequences, NUM_ACTIONS, attention_mask=attention_mask, temperature=temperature).sum().backward()
    expected_grad = reference.model.lm_head.weight.grad

    wrapper = HFModelWrapper(model)
    # SkyRL passes reshard_after_forward explicitly (FSDPStrategy), so the root module reshards too.
    apply_fsdp2(wrapper.model, {"mesh": mesh, "reshard_after_forward": True}, FSDPConfig())
    errors = []
    try:
        wrapper(sequences, NUM_ACTIONS, attention_mask=attention_mask, temperature=temperature).sum().backward()
        # Every rank runs the same batch, so the averaged FSDP gradient equals the single-process one.
        if not torch.allclose(wrapper.model.lm_head.weight.grad.full_tensor(), expected_grad, atol=1e-6):
            errors.append("lm_head grad differs from the unsharded model's")
    except RuntimeError as e:
        errors.append(f"backward raised {e}")
    failures[rank] = errors
    dist.destroy_process_group()


@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("padded_vocab", [False, True], ids=["plain_logits", "view_logits"])
def test_backward_under_fsdp2(padded_vocab, temperature):
    # Fresh processes per case: after a failed backward, FSDP2 state left in the process can hide a later failure.
    with mp.Manager() as manager:
        failures = manager.dict()
        mp.spawn(_worker, args=(_free_port(), padded_vocab, temperature, failures), nprocs=WORLD_SIZE, join=True)
        assert dict(failures) == {rank: [] for rank in range(WORLD_SIZE)}


@pytest.mark.parametrize("padded_vocab", [False, True], ids=["plain_logits", "view_logits"])
def test_returned_logits_are_temperature_scaled(padded_vocab):
    from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper

    config = LlamaConfig(
        vocab_size=PADDED_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    model = (PaddedVocabLlama if padded_vocab else LlamaForCausalLM)(config)
    sequences = torch.randint(0, VOCAB, (2, 12))
    attention_mask = torch.ones_like(sequences)
    with torch.no_grad():
        unscaled = model(sequences, attention_mask=attention_mask).logits
        _, output = HFModelWrapper(model)(
            sequences, NUM_ACTIONS, attention_mask=attention_mask, temperature=0.5, return_output=True
        )
    assert torch.allclose(output["logits"], unscaled / 0.5, atol=1e-5)
