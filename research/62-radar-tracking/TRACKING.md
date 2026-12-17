# Standalone radar benchmark

The score is **mean FSS**. A perfect spatial match scores 1. The [research champion](tracker_champion.json) starts with `combined`, the Phase 62 projection reference using mask Lucas–Kanade, growth and smoothing. The [historical replay](tracker_history.json) leaves it in place. A tracker comprises one projection method at all three horizons. Its score measures predicted echo locations. It cannot certify individual velocity vectors, intensities or rainfall at the surface.

| Method | +15 | +30 | +60 | Mean FSS |
|---|---:|---:|---:|---:|
| Persistence | .27035 | .16371 | .10153 | .17853 |
| Combined | .49262 | .31418 | .27487 | .36055 |
| Rank Lucas–Kanade | .56196 | .40548 | .32239 | .42994 |

Rank gained .06939 over combined. We chose this comparison after seeing the original [confirmation scores](confirmation.json). Of three active groups, only two had observed echoes in both zones at every horizon. Only 90.08% of paired draws supported the comparison. The interval on those draws cannot establish a promotion. This retrospective window is closed. The original [per-lead experiment](PROTOCOL.md) and its frozen rain transfer remain unchanged.

## Scoring contract

Version `mean-fss9-v1` uses only radar. Each method gets the same four scans ending at S. Compare forecasts with S+25, S+40 and S+70 to allow ten minutes for receipt. Each horizon uses every available target on identical issues across methods. Missing scans contribute no dry labels. A horizon with no observations stops evaluation.

For forecast coverage ≥0.5 and observed rank ≥1, compute 9×9 neighborhood echo fractions F and O. Within each zone and horizon pool across all eligible issues and pixels before dividing. FSS equals 1 − Σ(F − O)² / Σ(F² + O²). Weight the inner 16×16 square by 0.6 and the disjoint outer ring by 0.4. The only ranking number is the arithmetic mean of those three horizon scores. An undefined denominator makes the score unavailable. Neither issue counts nor storm counts weight the three horizons.

Use the existing [strict storm split](splits.py). Six continuously observed clear hours separate events. Purge storms crossing either boundary. Include quiet days as separate groups. In each of 5,000 paired bootstrap draws (seed 62), resample entire groups once for all methods and horizons. Recompute the pooled scores and their mean difference. The interval uses the 2.5th and 97.5th percentiles of defined draws.

## When the champion changes

For each challenge register one method against the current champion, combined and persistence. Compare each distinct reference once. **Every condition must pass.** These are the proposed v1 safeguards for future decisions.

- Require at least ten distinct storm groups with observations of echoes in both zones at each horizon. Quiet days and predicted echoes cannot satisfy this minimum.
- Require a mean FSS gain of at least .01 over each reference, at least 95% defined bootstrap draws, a positive lower interval bound and a positive gain after deleting any single group. An undefined deletion fails.
- At each horizon allow at most .01 absolute loss in each of FSS, central critical success index (CSI) and weighted rank ≥9 CSI. CSI counts hits divided by hits plus false alarms and misses. Missing scores fail the check.

## Run and review

From the repository root, print all twelve historical scores without private data. To repeat the three-method comparison, first follow the [archive and inventory instructions](README.md#reproduce). Use a separate worktree for a different archive.

```sh
s=research/62-radar-tracking
uv run --locked python "$s/tracker.py" standings
uv run --locked python "$s/tracker.py" historical --workers 4
```

Both commands are read-only. For an independent challenge use a previously unexamined archive with context before and after the window. The first usable start is December 18, 2026, after the work used to design this benchmark. Dates use local YYYYMMDD, start inclusive and end exclusive. Document the choice of candidate and dates before opening outcomes. A reviewer must check that nobody selected them from that window's scores.

1. Run `uv run --locked python "$s/tracker.py" nominate "$candidate" "$start" "$end"`. Before writing a nomination, the command checks the decoded images and requires at least one eligible target at every horizon. It pins the archive index, decoded inputs, code and dependency lock. Review and sign a commit containing the nomination in `tracker_champion.json` and the exact implementation.
2. Run `uv run --locked python "$s/tracker.py" evaluate`. It requires the nomination and implementation to match the commit, regenerates all forecasts and prints the proposed decision and digest. The command leaves the registry untouched. Keep one writer per checkout. If interrupted, repeat the command. If hashes differ, restore the registered inputs and code before retrying.
3. Obtain explicit owner approval of the specific decision. Run `uv run --locked python "$s/tracker.py" record --approve "$digest"`. This repeats the evaluation and writes the registry atomically only on a matching digest. The digest binds approval to a result. It cannot authenticate a person. Record approval on the PR. Commit the registry and update the decision ledger. Review the entire diff and rerun CI.
4. Both a win and a retention consume the window. The next start must be at least the prior end. The registry keeps both types of decision in order. Use `tracker.champion_forecast(frames)` in offline research to get the selected coverage, ranks and boundary flags.

The tracker registry is independent of `serving/champion.json`. Using a projection in rain forecasts requires a separate paired rain comparison under the centered five-minute Brier policy and explicit approval. No tracker command deploys a model or contacts a provider.
