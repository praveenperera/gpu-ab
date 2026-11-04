# Scope

gpu-ab does one thing: a paired timing comparison of two frozen binaries on a repo's own bench, with every arm's output checked, ending in the playbook's ACCEPT, REJECT or INCONCLUSIVE. Its value is that the procedure is fixed, so a verdict from one run means the same as a verdict from any other. Keep it narrow.

These are deliberately out of scope. When a hill-climb needs one, put it where the table says, not in gpu-ab:

| Wanted | Where it belongs |
|---|---|
| Several benches, guard workloads or variants in one job | Separate gpu-ab runs as separate steps of one queue job |
| Building the binaries | The worker's build step; freezing only means something if building stays outside |
| Submitting to the queue, waiting, retrying | homebased; gpu-ab only writes `job.json` and prints the submit command |
| Per-layer timing, nsys, ncu, kernel counters | Each repo's profiling helpers in `~/code/private-workbench/ops/<repo>/hill-climb/` |
| Early stopping, resuming a killed run, extra pairs after the fact | Prepare a fresh run; a resumed run mixes GPU states |
| Re-confirming a winner | A second run, as the playbook's re-confirm step |
| Accuracy suites, tolerances, reference math | The adapter's `gate` script |
| Analysis in Python or another language | Read `result.json`; no language bindings |
| Repo-specific logic | The repo's adapter TOML and gate scripts, never code in gpu-ab |

Changing the procedure needs Praveen's approval before any code: the ABBA schedule, warmup, `MIN_PAIRS`, the pair statistics, the verdict rule, freezing, the output checks, or what makes an arm invalid. The rule lives in `~/code/private-workbench/playbooks/gpu-hill-climb.md` (section 4 step 5) and must change there in the same change. Bug fixes that keep the procedure as documented don't need approval.

If a feature seems to need a new module, a plugin point, a daemon or a config layer, stop and ask instead.

# Adapters

The live adapters are in `~/code/private-workbench/ops/<repo>/hill-climb/gpu-ab.toml`, because the bench repos are public. The copies in `docs/adapters/` are examples; when a live adapter changes in a way the README describes, update its copy too.

# Checks

`just ci` runs fmt, clippy and the tests, as CI does. The end-to-end tests use a fake bench and a fake `nvidia-smi` on Linux or `ioreg` on macOS, so they need no GPU; CI runs them on both. Anything that does need a GPU goes through the homebased queue.

# Release

Commit, `just bump <part>`, commit the bump, push, `just release`, then `just release-watch`. The Release workflow builds a static x86_64 Linux binary and an arm64 macOS one and publishes them with `install.sh`.
