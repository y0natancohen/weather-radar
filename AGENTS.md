# Local worktrees

Keep every linked worktree under `./.worktrees/` in the main checkout. The first entry in `git worktree list` identifies that checkout, even when another worktree has the `main` branch checked out.

Run one of these commands from the main checkout root. Always specify the path so the rule applies on machines with different Worktrunk defaults.

- Git — `git worktree add -b codex/example .worktrees/codex-example`
- Worktrunk — `wt switch --create codex/example --path .worktrees/codex-example`

# Rain evaluation and approval

Every new evaluation and champion decision must use the sum of five complete minute readings from target −2 through +2. Use `research/rain_target.py` and the frozen `v2-centered` benchmark for Coast comparisons. Historical results from other windows cannot qualify a model. Rescore the incumbent and candidate on identical eligible rows. Never substitute a missing minute with zero.

If a change affects evaluation methods, labels, thresholds, scoring, datasets used for decisions, or a champion, obtain the user's explicit approval for that specific change before merge or activation. This approval is required in addition to the review loop below, including for autonomous releases.

# Publish from current evidence

Decide and publish in the same release using the best verified data available. Never wait for additional observations, run a shadow deployment, split traffic, or run an A/B test. Use retrospective comparisons and document uncertainty. Keep the incumbent when the candidate loses. A scientific uncertainty alone must not delay publication. Approval, review, CI and production verification still apply.

Rank binary champions by Brier score alone. Run the [decision pipeline](research/coast-benchmark/DECISIONS.md) and fit the F1-maximizing rain threshold per product and horizon on all eligible out-of-training predictions for the selected model. Keep the probability unchanged. Publish the model, thresholds and matching readers together.

# Pull request merges

Every PR must complete the following review loop before merge. This includes documentation, tests, CI workflows and autonomous releases.

1. Assign an independent subagent to run the `code-review` skill on the full diff between the current base and head commits.
2. If the subagent reports findings, fix all of them. Have the subagent run the `code-review` skill again on the full updated diff after each round of fixes. Continue until the subagent confirms there are no unresolved findings and explicitly approves the current commit pair.
3. Record both commit IDs, the subagent's verdict and the validation results on the PR. If either commit changes before merge, restart the loop at step 1.

The subagent chooses validation based on what could break. Verify that the affected behavior works and that changed tests and CI still catch regressions. If a check cannot run, record the gap and the evidence from alternative validation.

Block the merge until the review loop is complete, CI and all required checks pass, and the user has given any required approval. Keep the merge blocked if any material risk remains unverified.

# Autonomous releases

When asked to release a change, the agent owns the process from review through production verification. Run the review loop, fix findings, run the relevant checks, merge the reviewed changes into the default branch, and deploy the merged revision. Proceed through routine release decisions and recoverable failures autonomously. Verify the public forecast in a signed-out browser and observe a newer forecast issue arrive through the scheduled publisher. Report any outstanding blocker that requires access or a decision outside the authorized scope.

# Research sessions

Read [the research roadmap](RESEARCH_ROADMAP.md) before choosing a baseline, interpreting a score or opening a new experiment. It links the frozen fits, the evaluation contract and the next research question. Record each completed decision in [the ledger](experiments_log/DECISIONS.md). Update the roadmap when the decision changes what the next session should do.

# One serving champion

Serve exactly one configured champion at a time. Select it in serving/champion.json. Each replacement must implement ChampionPredictor, pass the shared prediction and reader contracts, and ship with matching decision thresholds. An ensemble may use multiple internal experts. Publish one immutable forecast per issue through that predictor. Derive every client view from it. Never expose an expert as an independent serving choice. Keep research comparisons offline and require explicit approval before changing the deployed champion.
