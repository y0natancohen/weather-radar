# Pull request merges

Before every merge, delegate the pull request review to a subagent and have it use the `code-review` skill. Fix the findings that require changes, then have the subagent review the updated diff. Repeat until the subagent reports no outstanding required changes on the commit being merged. If the code or merge target changes after review, run the review again.

Record the reviewed head commit and the final review result on the pull request before merging. Follow the repository's existing approval and CI requirements.
