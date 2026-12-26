import os
import torch
import torch.distributed as dist

def initialize_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

def wrap_fsdp2(model, activation_checkpointing=False):
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper, CheckpointImpl
    )
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                     reduce_dtype=torch.float32,
                                     output_dtype=torch.bfloat16)
    if activation_checkpointing:
        for idx, block in enumerate(model.layers):
            model.layers[idx] = checkpoint_wrapper(
                block, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            )
    for block in model.layers:
        fully_shard(block, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)
    return model
