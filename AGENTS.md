# Pull request merges

Before every merge, delegate the review to an independent subagent using the `code-review` skill. The review agent owns sign-off for this project, including changes to tests and CI workflows. This project requires no human sign-off.

The agent chooses validation based on what could break. Verify that the affected behavior works and that changed tests and CI still catch regressions. When a check cannot run, record the gap and the evidence from any alternative validation. Keep the merge blocked while a required check is failing or a material risk remains unverified.

Fix required findings and have the agent review the updated diff. Repeat until the agent approves the current head against the current base. Record both commit IDs, the verdict, and the validation results on the pull request. Re-run the review if either commit changes before merge.
