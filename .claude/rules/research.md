---
paths:
  - "research/**"
  - "experiments_log/**"
---
# Radar research

For current point-gauge work, start with RESEARCH_ROADMAP.md and the protocol for the active study.

For the original radar-grid benchmark, use the contract in experiments_log/01-tel-aviv/STEERING.md. Collect with python3 research/prepare.py and run research/study.py using the replay environment described in README.md. The parent process appends JSONL runs to research/runs.jsonl. Preserve all banked runs and freeze the finalist before opening the test split. Reproduce the verdict with python3 research/judge.py research/01-results/judge-input.json. The local research/data archive is read-only once frozen. Commit at program close with user approval. The user reviews any promotion or merge.
