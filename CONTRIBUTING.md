# Contributing

Thanks for contributing.

## Development Principles

- Keep changes reproducible and traceable.
- Do not fake progress or metrics.
- Keep Dice and HD95 both visible for any training-related change.
- Prefer small, reviewable pull requests.

## Setup

1. Create environment (`environment.yml` or `requirements.txt`).
2. Ensure nnUNet paths are configured.
3. Verify GPU and CUDA availability.

## Pull Requests

When your PR changes training behavior, include:

- What changed and why.
- Before/after metrics (`Dice`, `HD95`, `epoch_time`).
- Exact command and environment variables used.
- Any failure modes observed (OOM, dataloader worker crash, etc.).

## Code Style

- Python 3.10+
- Keep scripts explicit and operationally robust.
- Add comments only for non-obvious logic.

## Safety

- Do not commit secrets or credentials.
- Do not remove useful logs/checkpoints unless explicitly intended.
