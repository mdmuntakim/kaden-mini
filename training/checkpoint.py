from pathlib import Path
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

def save_checkpoint(model, optimizer, step, output_dir, rank):
    path = Path(output_dir) / f"step-{step:08d}"
    path.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "step": torch.tensor(step, dtype=torch.int64)}
    dcp.save(state, checkpoint_id=path)
    if rank == 0:
        (Path(output_dir) / "latest").write_text(path.name, encoding="utf-8")

def load_checkpoint(model, optimizer, checkpoint_dir):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "step": torch.tensor(0, dtype=torch.int64)}
    dcp.load(state, checkpoint_id=Path(checkpoint_dir))
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return int(state["step"].item())
