# DreamerV3 Distributed Parallel Training

> Scale DreamerV3 world-model reinforcement learning across multiple processes and machines using distributed actor-learner-replay architecture.

## Overview

### What is this?

This workflow implements distributed training for [DreamerV3](https://danijar.com/dreamerv3), a general reinforcement learning agent that learns a world model of its environment and uses imagination to plan actions. Instead of running everything in a single process, this system splits training into independent processes — environments, a policy server, a gradient learner, a replay buffer, and a metrics logger — that communicate over the network.

### Why use this?

Single-process DreamerV3 training becomes a bottleneck when:

- **Environments are expensive** — physics simulations or rendered games take significant CPU time per step.
- **The model is large** — GPU time per gradient step is substantial, leaving environments idle during training.
- **You need many parallel environments** — a single process cannot efficiently manage 16+ environment instances alongside GPU training.

Distributed training decouples data collection from learning, allowing environments to step continuously while the GPU performs gradient updates. This eliminates idle time on both sides and can increase throughput by 2-5x depending on the workload.

### When to use this?

Use this workflow when:

- Single-process training is GPU-bound or CPU-bound (not both simultaneously)
- You have access to multi-core machines or clusters
- You need more than ~8 parallel environments
- You want to run environments on different machines from the learner
- You need the replay buffer on a high-memory node separate from the GPU node

**Example use cases:**
- Training DreamerV3 on Atari games with 16 parallel environments and a large model
- Running expensive DeepMind Control Suite tasks across a CPU cluster with a GPU learner
- Scaling to 64+ parallel environments for high-throughput research experiments
- Multi-machine training with environments on CPU nodes and the learner on a GPU node

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (for JAX)
- The [DreamerV3](https://github.com/danijar/dreamerv3) package and its dependencies (`elements`, `embodied`, `portal`, `ninjax`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-danijar-dreamerv3-distributed-parallel-training.git
cd workflow-danijar-dreamerv3-distributed-parallel-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Launch distributed training with default config (single machine)
python scripts/train_distributed.py --config config/default.yaml

# Train on a specific environment with fewer workers
python scripts/train_distributed.py \
    --config config/default.yaml \
    --task dmc_walker_walk \
    --envs 8 \
    --eval-envs 2

# Resume training from an existing log directory
python scripts/train_distributed.py \
    --config config/default.yaml \
    --logdir logs/dmc_walker_walk/20240101T120000
```

---

## Project Structure

```
workflow-danijar-dreamerv3-distributed-parallel-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and distributed settings
├── src/
│   ├── __init__.py
│   ├── orchestrator/             # Configuration and process lifecycle
│   │   ├── __init__.py
│   │   ├── config_loader.py      # YAML config parsing and CLI override merging
│   │   └── launcher.py           # Process spawning and address resolution
│   ├── processes/                # One module per distributed role
│   │   ├── __init__.py
│   │   ├── agent_host.py         # Host process: spawns actor + learner threads
│   │   ├── actor.py              # Batched policy inference server
│   │   ├── learner.py            # Gradient update loop with checkpoint management
│   │   ├── replay_server.py      # Experience buffer with rate-limited sampling
│   │   ├── logger_server.py      # Centralized metrics aggregation and writing
│   │   └── env_worker.py         # Independent environment step loop
│   ├── communication/            # Inter-process coordination
│   │   ├── __init__.py
│   │   ├── rate_limiter.py       # SamplesPerInsert ratio enforcement
│   │   └── clock.py              # Wall-clock schedulers for periodic actions
│   └── utils/                    # Shared helpers
│       ├── __init__.py
│       ├── metrics.py            # Dictionary prefixing and lightweight aggregation
│       └── serialization.py      # Cloudpickle wrappers for cross-process transfer
└── scripts/
    ├── train_distributed.py      # Main entry point: full distributed training
    ├── launch_envs.py            # Remote environment workers (multi-machine)
    └── launch_replay.py          # Remote replay server (multi-machine)
```

**Why this structure?**

The repository follows a distributed systems convention where each process role gets its own module under `src/processes/`. This mirrors the actual runtime architecture — each file maps to one OS process or thread. The `communication/` package isolates the coordination primitives (rate limiting, clocks) that govern inter-process behavior. The `orchestrator/` package handles the one-time setup logic (config loading, process spawning) separately from the steady-state process loops.

---

## Architecture

The distributed training pipeline decomposes into five process roles:

```
┌─────────────────┐     observations     ┌─────────────────┐
│   Environment    │ ──────────────────>  │     Actor        │
│   Workers (N)    │ <──────────────────  │  (BatchServer)   │
│                  │      actions         │                  │
└─────────────────┘                      └────────┬─────────┘
                                                  │ transitions
                                                  v
┌─────────────────┐     sample batches   ┌─────────────────┐
│    Learner       │ <──────────────────  │  Replay Server   │
│  (GPU training)  │ ──────────────────>  │  (rate-limited)  │
│                  │    priority updates  │                  │
└────────┬─────────┘                      └─────────────────┘
         │ metrics
         v
┌─────────────────┐
│  Logger Server   │  <── metrics from all processes
│  (aggregation)   │
└─────────────────┘
```

- **Environment Workers**: Each env runs as an independent OS process. Steps the environment, sends observations to the actor, receives actions.
- **Actor**: Batched policy inference server. Gathers observations from multiple envs, runs a single batched policy forward pass, returns actions. Forwards transitions to replay.
- **Learner**: Continuous gradient update loop. Fetches batches from replay, runs `agent.train()`, sends priority updates back. Shares the agent object with the actor via threading.
- **Replay Server**: Manages training and evaluation replay buffers. Enforces the training ratio via a `SamplesPerInsert` rate limiter that blocks either inserts or samples when one side runs ahead.
- **Logger Server**: Receives metrics from all processes, reconstructs episode statistics from individual transitions, and periodically writes to JSONL/TensorBoard/WandB.

---

## Configuration

All settings are in `config/default.yaml`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | Environment task (`suite_name` format) | `dmc_walker_walk` |
| `batch_size` | Training batch size | `16` |
| `batch_length` | Sequence length per batch element | `64` |
| `run.train_ratio` | Gradient steps per environment step | `32.0` |
| `run.envs` | Number of parallel training environments | `16` |
| `run.eval_envs` | Number of parallel evaluation environments | `4` |
| `run.actor_batch` | Observations batched per policy call (-1 = auto) | `-1` |
| `run.actor_addr` | Actor server address (`{auto}` = free port) | `localhost:{auto}` |
| `run.replay_addr` | Replay server address | `localhost:{auto}` |
| `run.logger_addr` | Logger server address | `localhost:{auto}` |
| `run.agent_process` | Isolate agent in separate OS process | `false` |
| `run.remote_envs` | Skip local env spawning (launch separately) | `false` |
| `run.remote_replay` | Skip local replay spawning (launch separately) | `false` |
| `run.save_every` | Seconds between checkpoint saves | `900` |
| `run.log_every` | Seconds between metric writes | `120` |
| `run.report_every` | Seconds between evaluation reports | `300` |

---

## Detailed Usage

### Single-Machine Training

The simplest setup runs all processes on one machine:

```bash
python scripts/train_distributed.py --config config/default.yaml --task atari_pong
```

This auto-assigns free ports for the actor, replay, and logger servers, spawns all environment workers, and begins training.

### Multi-Machine Training

For multi-machine setups, launch each component separately:

**Machine 1 (GPU — agent + logger):**
```bash
python scripts/train_distributed.py \
    --config config/default.yaml \
    --actor-addr 0.0.0.0:5000 \
    --replay-addr machine2:5001 \
    --logger-addr 0.0.0.0:5002 \
    --task atari_pong
```

Set `remote_envs: true` and `remote_replay: true` in the config to skip spawning those locally.

**Machine 2 (high memory — replay):**
```bash
python scripts/launch_replay.py \
    --config config/default.yaml \
    --replay-addr 0.0.0.0:5001 \
    --logger-addr machine1:5002 \
    --logdir /data/replay
```

**Machine 3+ (CPU — environments):**
```bash
python scripts/launch_envs.py \
    --config config/default.yaml \
    --actor-addr machine1:5000 \
    --logger-addr machine1:5002 \
    --envs 16 --eval-envs 4
```

### Fine-Tuning from a Checkpoint

```bash
python scripts/train_distributed.py \
    --config config/default.yaml \
    --from-checkpoint /path/to/pretrained/ckpt/agent \
    --task dmc_quadruped_walk
```

### Rate Limiting

The `SamplesPerInsert` rate limiter ensures the learner and actor maintain the target training ratio. If the learner falls behind, environment inserts are temporarily blocked. If the actor falls behind, batch sampling is blocked. The `tolerance` parameter (default: `4 * batch_size`) controls how much drift is allowed before blocking.

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The codebase follows standard Python conventions with type hints on all function signatures. Use `black` for formatting and `ruff` for linting:

```bash
black src/ scripts/
ruff check src/ scripts/
```

---

## References

- **DreamerV3 Paper**: [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023)
- **DreamerV3 Repository**: [github.com/danijar/dreamerv3](https://github.com/danijar/dreamerv3)
- **DreamerV3 Project Page**: [danijar.com/dreamerv3](https://danijar.com/dreamerv3)
- **Portal RPC Framework**: Used for inter-process communication
- **Elements Library**: Configuration, logging, and checkpointing utilities

---

## License

This project is provided for educational and research purposes. See the [DreamerV3 repository](https://github.com/danijar/dreamerv3) for the original implementation license.
