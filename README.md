# adaptive-sync-rl

Distributed reinforcement learning prototype with centralized PPO and Adaptive Policy Synchronization (APS).

## Quick Start

```bash
pip install -r requirements.txt
python scripts/train_local.py --config configs/cartpole.yaml
```

## Architecture

- **Learner**: Central PPO trainer, versioned weight store
- **Workers**: Vectorized env rollouts with local policy copies
- **Sync modes**: `sync`, `periodic`, `aps` (KL-triggered)

## Benchmark

```bash
python scripts/benchmark_sync_modes.py --config configs/cartpole.yaml
```

## Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Tests

```bash
pytest tests/ -v
```

## TensorBoard

```bash
tensorboard --logdir results/runs
```