"""Teacher-forced training and strict predicted-address inference."""

import torch
import torch.nn.functional as F

from memory import read_hop


def query_tensors(queries, device):
    return {
        "start": torch.tensor([q["start"] for q in queries], dtype=torch.long, device=device),
        "r1": torch.tensor([q["r1"] for q in queries], dtype=torch.long, device=device),
        "r2": torch.tensor([q["r2"] for q in queries], dtype=torch.long, device=device),
        "middle": torch.tensor([q["middle"] for q in queries], dtype=torch.long, device=device),
        "answer": torch.tensor([q["answer"] for q in queries], dtype=torch.long, device=device),
        "candidates": torch.tensor([q["candidates"] for q in queries], dtype=torch.long, device=device),
        "correct_slot": torch.tensor([q["correct_slot"] for q in queries], dtype=torch.long, device=device),
    }


def candidate_logits(hop2_output, memory, candidates):
    vectors = memory["entity_vectors"][candidates]
    return (hop2_output.unsqueeze(1) * vectors).sum(dim=-1) / (vectors.shape[-1] ** 0.5)


def forward_batch(memory, params, batch, teacher_forcing):
    """Only teacher forcing uses gold middle; inference never reads that field."""
    hop1 = read_hop(memory, params, batch["start"], batch["r1"])
    hop2_current = batch["middle"] if teacher_forcing else hop1["object"]
    hop2 = read_hop(memory, params, hop2_current, batch["r2"])
    logits = candidate_logits(hop2["output"], memory, batch["candidates"])
    prediction = batch["candidates"].gather(1, logits.argmax(dim=-1, keepdim=True)).squeeze(1)
    return {
        "hop1": hop1,
        "hop2": hop2,
        "logits": logits,
        "prediction": prediction,
        "reads": hop1["reads"] + hop2["reads"],
    }


def training_losses(memory, params, batch):
    output = forward_batch(memory, params, batch, teacher_forcing=True)
    hop1_loss = F.cross_entropy(output["hop1"]["logits"], batch["r1"])
    hop2_loss = F.cross_entropy(output["hop2"]["logits"], batch["r2"])
    answer_loss = F.cross_entropy(output["logits"], batch["correct_slot"])
    total = hop1_loss + hop2_loss + answer_loss
    return {"total": total, "hop1": hop1_loss, "hop2": hop2_loss, "answer": answer_loss}


def activation_shapes(output, candidates):
    return {
        "hop1_query": list(output["hop1"]["query"].shape),
        "hop_keys": list(output["hop1"]["keys_shape"]),
        "hop_values": list(output["hop1"]["values_shape"]),
        "attention": list(output["hop1"]["logits"].shape),
        "candidate_logits": list(output["logits"].shape),
        "candidates": list(candidates.shape),
    }
