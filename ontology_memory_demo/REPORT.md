# Ontology Memory Demo Report

This is a synthetic two-hop benchmark, not a general LLM result.
All numbers below were produced by this evaluation run.

- Checkpoint: `/root/llm-research-lab/ontology_memory_demo/artifacts/final-candidate/checkpoint.pt`
- Checkpoint smoke: `False`
- Evaluation smoke: `False`
- Trained steps / train seed: `10000` / `1234`
- Independent test worlds / seeds: `16` / `[9000, 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012, 9013, 9014, 9015]`
- Source SHA256: `29577507b5652d9b086908d49e254dc673dca8ee29ce5c2019fc445d1a5484f0`
- Parameter SHA256: `f3956d18b4ee648bfe240a298eb5732e06831281be1bb06754d51d86ffc9aa57`
- Parameters unchanged by all memory updates: `True`

## Memory modes

N/A means the path metric is undefined for empty memory.
Query counts: validation full=64; full=4096; no=4096; oracle=1024; paired counterfactual=256.

| Mode | Queries | Answer | Hop1 object | Hop1 slot | Hop2 object | Hop2 slot | Full path | Slot visits/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 4096 | 0.9968 | 0.9976 | 0.9976 | 0.9949 | 0.9973 | 0.9949 | 16.00 |
| oracle | 1024 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.02 |
| no | 4096 | 0.0671 | N/A | N/A | N/A | N/A | N/A | 0.00 |

Full per-world answer range: 0.9492..1.0000; non-perfect worlds: [(9011, 0.949219)].

## Wrong memory and local hot update (one paired trial set)

- Wrong and hot_update use identical queries and pre/post predictions: `True`.
- Paired trials / attempts / skipped (first-hop support would change): 256 / 257 / 1
- Edit target: authoritative gold `(middle, r2)` plus its permutation donor; no claim that a model-selected attention slot was edited.
- Baseline original-answer accuracy: 0.9961 (255/256)
- Wrong original-answer accuracy (post still outputs old): 0.0000 (0/256)
- Counterfactual compliance (post outputs new): 0.9961 (255/256)
- Baseline new-answer rate: 0.0000 (0/256)
- Compliance given baseline did not output new: 0.9961 (255/256)
- Baseline hop-1 accuracy (all trials, errors retained): 1.0000 (256/256)
- Old-to-new flip, conditioned on baseline==old: 1.0000 (255/255)
- Stale post==old, conditioned on baseline==old: 0.0000 (0/255)
- Prediction change rate (all paired trials): 0.9961 (255/256)
- Gold-support-disjoint answer accuracy delta (256 probes): 0.0000
- Local edit: [2] triples/update, optimizer steps=0; median 0.815 ms (range 0.792..0.934).

Slot visits count valid attention slots over both hops, not unique triples. Support-disjoint probes measure final-answer stability, not identical activations.

## Scaling measurements

- PyTorch: `2.7.1+cu126`; device: `cuda:0`
- Raw independent repeats and median/min/max are stored in `results.json`.

| Entities | Triples | Build ms (median) | Inference ms/batch (median) | Slot visits/query |
|---:|---:|---:|---:|---:|
| 64 | 512 | 7.483 | 2.154 | 16 |
| 256 | 2048 | 24.612 | 2.140 | 16 |
| 1024 | 8192 | 92.908 | 2.115 | 16 |
| 4096 | 32768 | 364.129 | 2.138 | 16 |

Scaling timings are measurements, not a proof of constant wall-clock time.
Read shapes stay at batch x 8 x 64 per hop; compiled storage grows with N.
Any smoke flag makes this a non-research run; otherwise interpret only this synthetic benchmark and its actual training/evaluation setup.
