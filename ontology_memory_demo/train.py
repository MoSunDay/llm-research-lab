"""Train the frozen-kernel candidate on dynamic training worlds only."""

import argparse
import os
import time

import torch

from common import parameter_sha256, resolve_device, save_checkpoint, seed_everything, write_json
from memory import compile_world
from model import init_params
from reader import query_tensors, training_losses
from worlds import (
    assert_split_isolation,
    fixed_worlds,
    make_queries,
    make_world,
    train_world_seed,
)


def _train_world_step(step, params, optimizer, config, device):
    """Train one world; its symbol cache and compiled graph die on return."""
    seed = config["seed"]
    world = make_world(
        "train", train_world_seed(seed, step), n=config["train_world_size"],
        entity_pool=config["entity_pool"], relation_pool=config["relation_pool"],
    )
    queries = make_queries(world, config["batch_size"], seed * 100000 + step)
    batch = query_tensors(queries, device)
    cache = {}
    memory = compile_world(world, params, cache)
    losses = training_losses(memory, params, batch)
    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
    optimizer.step()
    return {name: float(value.detach().cpu()) for name, value in losses.items()}


def train_model(output_dir, requested_device="auto", smoke=False, steps=None, seed=1234):
    device = resolve_device(requested_device)
    seed_everything(seed)
    steps = (8 if smoke else 10000) if steps is None else int(steps)
    batch_size = 16 if smoke else 128
    world_size = 32 if smoke else 64
    config = {
        "dim": 64,
        "hidden": 128,
        "relations": 8,
        "candidates": 16,
        "k": 8,
        "steps": steps,
        "batch_size": batch_size,
        "train_world_size": world_size,
        "eval_world_size": 32 if smoke else 64,
        "learning_rate": 0.0003,
        "seed": seed,
        "smoke": bool(smoke),
        "entity_pool": 256,
        "relation_pool": 64,
    }
    params = init_params(config["dim"], config["hidden"], seed, device)
    optimizer = torch.optim.Adam(params.values(), lr=config["learning_rate"])
    train_probes = [
        make_world(
            "train", train_world_seed(seed, step), n=world_size,
            entity_pool=config["entity_pool"], relation_pool=config["relation_pool"],
        )
        for step in (1, 2)
    ]
    val_probe = fixed_worlds("val", 1, seed=8000, n=32)
    test_probe = fixed_worlds("test", 1, seed=9000, n=32)
    assert_split_isolation({"train": train_probes, "val": val_probe, "test": test_probe})
    history = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        losses = _train_world_step(step, params, optimizer, config, device)
        if step == 1 or step == steps or step % (1 if smoke else 100) == 0:
            row = {"step": step}
            row.update(losses)
            row["seconds"] = time.perf_counter() - started
            history.append(row)
            print("step %d/%d loss %.4f answer %.4f" % (
                step, steps, row["total"], row["answer"]
            ), flush=True)
    os.makedirs(output_dir, exist_ok=True)
    checkpoint = os.path.join(output_dir, "checkpoint.pt")
    save_checkpoint(checkpoint, params, config, steps)
    result = {
        "checkpoint": os.path.abspath(checkpoint),
        "device": device,
        "history": history,
        "parameter_sha256": parameter_sha256(params),
        "synthetic_benchmark": True,
        "train_split": "dynamic train worlds; val/test never used for gradients",
    }
    write_json(os.path.join(output_dir, "train_results.json"), result)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/train")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    checkpoint = train_model(args.output_dir, args.device, args.smoke, args.steps, args.seed)
    print("checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
