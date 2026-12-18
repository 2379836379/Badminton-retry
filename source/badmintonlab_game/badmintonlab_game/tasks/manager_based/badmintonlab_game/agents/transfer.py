"""Load a previous stage's actor without importing its reward/training state."""

import torch


def initialize_actor(policy, checkpoint: dict) -> None:
    """Validate everything before mutation; retain fresh critic and exploration noise."""
    source = checkpoint["model_state_dict"]
    target = policy.state_dict()
    keys = [k for k in target if k.startswith(("actor.", "actor_obs_normalizer."))]
    if not any(k.startswith("actor.") for k in keys):
        raise ValueError("Policy contains no actor parameters")
    for key in keys:
        if key not in source or source[key].shape != target[key].shape:
            raise ValueError(f"Actor transfer mismatch: {key}; observation/action interfaces must match")
        if not torch.isfinite(source[key]).all():
            raise ValueError(f"Non-finite source actor state: {key}")
    target.update({k: source[k] for k in keys})
    policy.load_state_dict(target, strict=True)
