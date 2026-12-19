# Contributing to moe-serving-sim

Thanks for considering a contribution.

## Ground rules

- Open an issue before a large change; describe the problem, the criterion it will be judged by, and how it can be verified without trusting the author.
- One logical change per pull request. Keep the diff reviewable.
- Every behavioural change needs a test or a reproducible measurement. "Looks better" is not a criterion.
- Do not commit credentials, hostnames, local paths, or model weights.

## Development setup

```bash
git clone https://github.com/chenkekun/moe-serving-sim.git
cd moe-serving-sim
```

Run the project's verification command before opening a pull request. If the repository declares a CI workflow, the pull request must pass it.

## Commit messages

Use a short imperative subject line (<= 72 chars), optionally prefixed by a conventional scope (`fix:`, `docs:`, `chore:`). Explain *why* in the body when the change is non-obvious.

## Review

Maintainers aim to respond within a few working days. Review focuses on correctness, reproducibility, and scope.
