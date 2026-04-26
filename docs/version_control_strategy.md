# Version Control and Branching Strategy

## Branches

- `main`: Production-ready code
- `dev`: Integration branch for validated features
- `feature/<name>`: Isolated feature development branch

## Flow

1. Create branch from `dev` as `feature/<ticket-or-feature>`
2. Commit and push changes
3. Open pull request into `dev`
4. Run CI checks and code review
5. Merge `dev` to `main` for release

## Tags

- Use semantic tags for model-serving releases: `vMAJOR.MINOR.PATCH`
- Store matching model artifact metadata under `artifacts/`
