# Interrupted continuation: incomplete

Libor "Burny" Burian · Hypercurious Lab · burian.lib@gmail.com · 2026-12-06

The earlier execution was interrupted after main generation 100 and control generation 31, with 19 candidates saved in the next control population. Its deadline (2026-11-08T18:50:55.807504+00:00) expired during the outage; that attempt remains incomplete. The separately registered recovery grants at most 10 hours, including 7 for unfinished control training and 3 for final work, capped by the original whole-week deadline. This amends the pretrained-stage allocation and may displace later studies. The main checkpoint is reused unchanged. The initially rewritten recovery checkpoint was subsequently overwritten. Its complete initialization state cannot now be verified. Training hours add the recorded phase intervals before and after restart; the offline gap is excluded from these intervals, but remains part of the expired attempt's wall-clock history. Model-execution elapsed time refers to the recovery clock. The earlier execution allowance was not met, regardless of recovery completion.

No paired generation-100 endpoint was available under the expired allowance. The recovery registration was published before any fresh held-out evaluation. The source files and original deadlines remain immutable in [`restart-parent/`](https://huggingface.co/datasets/BurnyCoder/novelty-es-continuation-seed0-gen100-artifacts/tree/64ca85166e198f2e064f51b70f2228228d65e814/restart-parent).

[Original continuation registration](preregistration-continuation.md). [Recovery registration](preregistration-recovery.md). [Pinned source evidence](../configs/continuation-recovery.json). [Recovered continuation report](experiment-continuation-seed0-gen100.md).
