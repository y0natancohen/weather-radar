# Rain evaluation and approval

Every new evaluation and champion decision must use the sum of five complete minute readings from target −2 through +2. Use `research/rain_target.py` and the frozen `v2-centered` benchmark for Coast comparisons. Historical results from other windows cannot qualify a model. Rescore the incumbent and candidate on identical eligible rows. Never substitute a missing minute with zero.

An independently approved PR with passing checks may merge. If it changes evaluation methods, labels, thresholds, scoring, datasets used for decisions, or a champion, also obtain the user's explicit approval for that specific change before merge or activation. Review approval and a better score cannot grant that permission. This rule applies to autonomous releases.

# Pull request merges

Before every merge, delegate the review to an independent subagent using the `code-review` skill. The review agent owns sign-off for this project, including changes to tests and CI workflows. The explicit approval rule above applies even after independent sign-off.

The agent chooses validation based on what could break. Verify that the affected behavior works and that changed tests and CI still catch regressions. When a check cannot run, record the gap and the evidence from any alternative validation. Keep the merge blocked while a required check is failing or a material risk remains unverified.

Fix required findings and have the agent review the updated diff. Repeat until the agent approves the current head against the current base. Record both commit IDs, the verdict, and the validation results on the pull request. Re-run the review if either commit changes before merge.

# Autonomous releases

When asked to release a change, the agent owns the process from review through production verification. Run the review loop, fix findings, run the relevant checks, merge the reviewed changes into the default branch, and deploy the merged revision. Proceed through routine release decisions and recoverable failures autonomously. Verify the public forecast in a signed-out browser and observe a newer forecast issue arrive through the scheduled publisher. Report any outstanding blocker that requires access or a decision outside the authorized scope.

# Research sessions

Read [the research roadmap](RESEARCH_ROADMAP.md) before choosing a baseline, interpreting a score or opening a new experiment. It links the frozen fits, the evaluation contract and the next research question. Record each completed decision in [the ledger](experiments_log/DECISIONS.md). Update the roadmap when the decision changes what the next session should do.
