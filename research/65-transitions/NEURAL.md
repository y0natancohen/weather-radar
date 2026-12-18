# Four neural challengers

Freeze four alternatives before validation. Use shared parameters across leads and a lead indicator. Fit on issues in the intersection of all three training splits with complete centered observations at Now, +15, +30 and +60. Treat missing labels as ineligible. Targets use only the regional panel's verified labels. Every predictor input comes from the issue-time radar scans.

| Member | Training target | Inputs |
|---|---|---|
| nn_binary | Future wet | Current projection, two local strengths, lead-specific echo and motion neighborhood, rank and combined Lucas–Kanade fields |
| nn_joint | Joint four-state | Same as nn_binary |
| nn_context | Joint four-state | nn_joint plus multiscale coverage, rank, recent motion and disagreement from Phase 63 patches |
| nn_dual | Joint four-state | nn_joint plus Phase 63 dual-flow neural coverage at the point and in its neighborhood |

Joint labels distinguish dry, onset, clearing and continuing rain. Add the probabilities of onset and continuing rain for the forecast. Current gauge state never enters inference. To avoid overlaps with the original radar training period, restrict nn_dual fitting to issues from 2025-04-02 UTC onwards. This arm changes both features and training history.

Each network has eight tanh units and a linear connection from inputs to class scores. Minimize sampling-weighted cross entropy with equal contributions across leads and an L2 penalty of 3 on weights. Average three initializations with seeds 65, 165 and 265. Select no hyperparameters on the replay. Export predictions on both regional and frozen comparison panels from the same fit. Compare weighted Brier on validation only here. The common Phase 65 scorer owns the held-out comparisons.
