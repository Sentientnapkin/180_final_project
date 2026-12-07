"""TeaCache for the Wan 2.1 Diffusers transformer block stack."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch


# Wan 2.1 14B timestep-projection coefficients from TeaCache4Wan2.1.
COEFFICIENTS = (-303318.725, 49053.7029, -2655.35115, 58.7365115, -0.315583525)
THRESHOLD = 0.2


@dataclass
class Branch:
    projection: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    distance: float = 0.0


class CacheBlocks(torch.nn.ModuleList):
    def __init__(self, blocks, should_skip):
        super().__init__(blocks)
        self.should_skip = should_skip

    def __iter__(self):
        return iter(()) if self.should_skip() else super().__iter__()


@contextmanager
def teacache(model, steps):
    """Cache separate conditional and unconditional block residuals for one pass."""
    branches = (Branch(), Branch())
    state = {"forward": 0, "skip": False, "input": None, "branch": None}

    def remember_input(_module, _inputs, output):
        state["input"] = output.flatten(2).transpose(1, 2)

    def choose_path(_module, _inputs, outputs):
        index = state["forward"]
        branch = branches[index % 2]
        projection = outputs[1].detach().float()
        skip = False
        if 10 <= index < 2 * (steps - 1) and branch.residual is not None:
            previous = branch.projection
            relative = ((projection - previous).abs().mean() / previous.abs().mean().clamp_min(1e-8)).item()
            distance = 0.0
            for coefficient in COEFFICIENTS:
                distance = distance * relative + coefficient
            branch.distance += max(0.0, distance)
            skip = branch.distance < THRESHOLD
        if not skip:
            branch.distance = 0.0
        branch.projection = projection
        state.update(branch=branch, skip=skip)

    def finish_blocks(_module, inputs):
        hidden = inputs[0]
        branch = state["branch"]
        if state["skip"]:
            hidden = hidden + branch.residual
        else:
            branch.residual = (hidden - state["input"].float()).detach()
        state.update(forward=state["forward"] + 1, input=None, skip=False)
        return (hidden, *inputs[1:])

    original = {"blocks": model.blocks}
    if hasattr(model, "vace_blocks"):
        original["vace_blocks"] = model.vace_blocks
    hooks = []
    try:
        hooks.extend((
            model.patch_embedding.register_forward_hook(remember_input),
            model.condition_embedder.register_forward_hook(choose_path),
            model.norm_out.register_forward_pre_hook(finish_blocks),
        ))
        for name, blocks in original.items():
            setattr(model, name, CacheBlocks(blocks, lambda: state["skip"]))
        yield
        if state["forward"] != steps * 2:
            raise RuntimeError(f"TeaCache expected {2 * steps} forwards, got {state['forward']}")
    finally:
        for name, blocks in original.items():
            setattr(model, name, blocks)
        for hook in hooks:
            hook.remove()
