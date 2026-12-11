## What changed

<!-- One paragraph. Link the issue if there is one. -->

## Why

<!-- The behavior or problem this addresses. -->

## Verification

- [ ] `uv run pytest -q`
- [ ] `uv run ruff check .`
- [ ] Ran a live request against a local index (describe the request)

Retrieval changes only:

- [ ] `uv run python scripts/evaluate.py --top-k 5` before / after
      — Recall@5, Hit@5, MRR@5

## Checklist

- [ ] Tests cover the new or changed behavior
- [ ] `README.md` or `docs/` updated when defaults, endpoints, or behavior changed
- [ ] No secrets, `.env` files, model caches, or `data/raw` content committed
- [ ] Commit messages follow Conventional Commits
