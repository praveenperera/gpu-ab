# gpu-ab

`gpu-ab` decides whether a GPU performance change is a real win. It times two frozen bench binaries, a control and an experiment, in ABBA-ordered pairs inside one GPU queue job. Every arm's output is checked against the control's, and GPU state is recorded around each arm. The per-pair ratios then go through the acceptance rule of the GPU hill-climb playbook (`~/code/private-workbench/playbooks/gpu-hill-climb.md`, section 4 step 5): ACCEPT, REJECT or INCONCLUSIVE.

It does one thing: a paired timing comparison of two binaries on the repo's own bench. It has no per-layer gates, reference math, locking or plugins. Profiling, parity suites and guard workloads stay in each repo's own tooling.

## Install

On an x86_64 Linux NVIDIA host or an Apple silicon Mac, install or update the latest release into `~/.local/bin`:

```sh
gh release download --repo praveenperera/gpu-ab --pattern install.sh -O - | bash
```

From a checkout, `just install` does the same, and `just release local` builds the checkout and installs it there instead. `~/.local/bin` must come before any older `cargo install` copy in `~/.cargo/bin` on `PATH`; `install.sh` warns when it doesn't.

The workspace has two crates:

- `gpu-ab-core` (library `gpu_ab`): adapters, scheduling, statistics, the verdict rule, records and the job spec. Other tools can reuse it.
- `gpu-ab` (binary): a thin CLI over it.

## How a run works

1. **Prepare.** `gpu-ab prepare` creates a run directory and copies the control and experiment binaries (and `gpu-ab` itself) into `bin/`, recording their sha256. It then writes `plan.json` and `job.json`, a homebased queue spec with one step, and prints the submit command with a job id chosen up front. Only the copies run, so a rebuild while the job waits can't change what it measures.
2. **Submit.** Paste the printed `homebased --json resource job submit --job-id <uuid> --spec <run>/job.json`. gpu-ab never talks to the queue itself.
3. **Run.** Inside the job, `gpu-ab run <run>` runs every arm back to back: by default 2 uncounted warmup arms (control, then experiment), then 6 pairs in ABBA order (`AB BA AB BA AB BA`). For each arm it:
   - records GPU state and the host load average before and after the arm: on Linux, `nvidia-smi` clocks, temperature, power, utilization, throttle reasons and compute processes; on macOS, the readings in [Apple silicon](#apple-silicon);
   - runs the bench in a fresh process with the adapter's argv, env and working directory, and fails the run if it exits nonzero;
   - checks the output: the hash command's output must equal the first control arm's, and the gate command, if any, must exit 0. A mismatch stops the run with an error naming the arm, and no verdict is written;
   - reads the metric from the arm's files;
   - marks the arm invalid if any compute process was on the GPU before or after it, or, on macOS, if other processes used the GPU for at least 1% of the arm. Pairs with an invalid arm are left out of the statistics.
4. **Decide.** It writes `result.json` and `LOG-entry.md`, a ready-to-paste entry in the playbook's section 6 format, and prints the verdict. Lines it can't know (hypothesis, ceiling, guards, cause, decision) are left as `<fill in>`.

An A/A run (`--aa`) times the control against a second copy of itself to measure paired noise. Its noise figure is the standard deviation of the per-pair ratios. Pass it to later A/B runs with `--noise-from <aa run dir>`, or as a number with `--noise 0.2%`. `--noise-from` takes only a completed A/A run with at least 6 valid pairs, on the same adapter and bench.

### The verdict

Each pair's ratio is a speedup, above 1 when the experiment wins: control ÷ experiment for lower-is-better metrics such as wall time, and experiment ÷ control for higher-is-better ones such as RTFx. Over the valid pairs, gpu-ab takes the mean and a 95% t-interval (df = pairs − 1). With `bar = 1 + 2 × noise`:

| Verdict | Rule |
|---|---|
| ACCEPT | interval's lower end above 1, and mean at least `bar` |
| REJECT | interval's upper end below `bar`: the data rule out a gain that clears it, including any significant slowdown |
| INCONCLUSIVE | anything else, or fewer than 6 valid pairs, or no noise figure (then only a slowdown with the whole interval below 1 is REJECT) |

A/A runs use their own spread as the noise when none is supplied. They should never come out ACCEPT.

The playbook still applies on top: re-confirm a winner in a fresh job, and run the full accuracy gate and the guards before keeping anything.

## Example

```sh
# A/A: paired noise for speakrs Cuda mode
gpu-ab prepare --adapter speakrs --bench sg --label aa \
  --ctl _scratch/climb/bin/speakrs-bm-ctl --ctl-src . --aa \
  --run-dir _scratch/climb/runs/aa
homebased --json resource job submit --job-id <printed uuid> --spec _scratch/climb/runs/aa/job.json

# A/B against that noise
gpu-ab prepare --adapter speakrs --bench sg --label exp07 \
  --ctl _scratch/climb/bin/speakrs-bm-ctl --ctl-src . \
  --exp _scratch/climb/bin/speakrs-bm-exp07 --exp-src ../speakrs.wt/exp07 \
  --noise-from _scratch/climb/runs/aa --run-dir _scratch/climb/runs/exp07
homebased --json resource job submit --job-id <printed uuid> --spec _scratch/climb/runs/exp07/job.json

# after the job: the entry is in runs/exp07/LOG-entry.md; re-decide with another noise figure
gpu-ab report _scratch/climb/runs/exp07 --noise 0.15%
```

A real A/A run of scriptrs LibriSpeech b1 (`gpu0` job `0657f6e7`, 2026-10-30), as the job log shows it:

```
[ 1/14] 00-w-ctl   LS b1 warm wall 12.8511 s  wall 28.6s
[ 2/14] 01-w-exp   LS b1 warm wall 12.6951 s  wall 28.6s
[ 3/14] 02-p0-ctl  LS b1 warm wall 12.7402 s  wall 28.5s
...
[14/14] 13-p5-ctl  LS b1 warm wall 12.7618 s  wall 28.1s

REJECT: 95% CI x0.9932-1.0007 lies below the bar x1.0072 (2x A/A noise)

## 2026-10-30 15:17 CT aa1 scriptrs ls-b1 A/A: noise 0.360%, REJECT
- Base 895bbe9f; ctl bin a172b038, exp bin a172b038
- A/A: gpu0 job 0657f6e7, 6 valid of 6 pairs ABBA (+2 warmup), mean x0.9970, 95% CI x0.9932-1.0007, sd 0.360%; A/A noise 0.360% (this run); REJECT: 95% CI x0.9932-1.0007 lies below the bar x1.0072 (2x A/A noise)
- Metric: LS b1 warm wall (lower is better), median ctl 12.7373 s, exp 12.7699 s; 0 invalid arms
- Accuracy: output fingerprint 99d15f9a identical on all 14 arms
- Env: NVIDIA GeForce RTX 5090, driver 595.99.02, CUDA 13.2; SM 2895-2917 MHz after arms; 49-62 C; no thermal or hardware slowdown; host load <= 6.63
- Record: <run>/result.json
```

The same control against a build whose transcripts were uppercased (`gpu0` job `2c54a3a9`) stopped at the first experiment arm, and the job failed:

```
[ 1/14] 00-w-ctl   LS b1 warm wall 12.7290 s  wall 28.2s
gpu-ab: run refused: arm 01-w-exp (exp): output fingerprint 0a798883e8eb differs from the control's 99d15f9a6f85 (arm 00-w-ctl); refusing to time a run whose output changed. Compare <run>/arms/01-w-exp/out with the control arm's out/
```

`--adapter` takes a file path, or a repo name looked up as `$GPU_AB_ADAPTERS/<name>/hill-climb/gpu-ab.toml` (default root `~/code/private-workbench/ops`). Other options: `--pairs`, `--warmup`, `--ctl-env KEY=VALUE` and `--exp-env KEY=VALUE` for per-arm environment, `--resource` (default `gpu0`), `--priority` (default `medium`) and `--timeout`. See `gpu-ab prepare --help`.

A run directory runs once. `gpu-ab run` refuses a directory that already has arms; prepare a new one instead of re-running a settled case.

## Apple silicon

On macOS, gpu-ab reads the GPU without root. Before and after every arm it records:

- every Metal process's cumulative GPU time, from `ioreg`'s per-client `accumulatedGPUTime`, and the instantaneous `Device Utilization %`;
- GPU performance-state residency and GPU and Neural Engine energy, from IOReport, the counters behind `powermetrics`;
- the thermal pressure level (`notifyutil -g com.apple.system.thermalpressurelevel`) and the power mode (`pmset -g`).

`result.json` keeps the raw readings in each snapshot's `apple` field, and each arm's `apple` field holds the difference: other processes' GPU time and its share of the arm's wall time, WindowServer's share, the GPU's active share and mean frequency (from the P-state table in `ioreg`'s power manager), and GPU and Neural Engine power. The `Env` line of the log entry summarizes them across arms.

**Other GPU users.** The queue can't see iOS simulators, browsers or other projects' Core ML jobs, and CPU load doesn't show them: one pushed a Core ML call from 168 to 250 ms. An arm is invalid when processes other than the bench together used the GPU for at least 1% of the time between the `ioreg` readings around it, which is the arm plus about 50 ms. WindowServer is recorded but exempt, because it composites the display all the time and the apps that keep it busy have GPU clients of their own. GPU time is counted per Metal client, keyed by its registry id, so a reused pid can't hide anything. A client's time is the sum over its open command queues, so closing a queue makes it go down; when that happens to a client that submitted work during the arm, how much it used can't be known, and the arm is invalid too. A client that closes before the second reading isn't seen, so a process that exits during the arm is missed.

**Noise.** Run-to-run medians drift 2-7% on the Mac, so measure A/A noise there before trusting the bar; pairing in one job cancels most of the drift. Each arm already runs in a fresh process. Thermal pressure above nominal and the power mode are recorded but never invalidate an arm, as NVIDIA throttle reasons are.

The sam3rs Metal adapter ([copy](docs/adapters/sam3rs-metal.toml)) has its own name, `sam3rs-metal`, so its noise figures never apply to the CUDA benches; pass its path to `--adapter`.

## Adapter format

One TOML file per repo. The live adapters are in `~/code/private-workbench/ops/<repo>/hill-climb/gpu-ab.toml`, because the repos are public. Copies are in [docs/adapters/](docs/adapters/) for [speakrs](docs/adapters/speakrs.toml), [scriptrs](docs/adapters/scriptrs.toml), [sam3rs](docs/adapters/sam3rs.toml) and [sam3rs on Metal](docs/adapters/sam3rs-metal.toml).

```toml
name = "scriptrs"                       # used in job names and log entries
repo = "/home/praveen/code/scriptrs"    # absolute; {repo}, and the default working directory

[bench.ls-b1]                           # one table per bench, picked with --bench
description = "LibriSpeech test-clean b1 FP16 v3, warm pass wall, identical transcripts"
argv = ["{bin}", "--models", "/shared/models/scriptrs-native", "--version", "v3",
        "--repeats", "2", "--out", "{out}/ls.json"]   # no shell; must use {bin}
# cwd = "{repo}"                        # optional
# env = { RUST_LOG = "info" }           # optional, on top of the inherited environment

# the timed number: name, unit, which direction is better, and where to find it
metric = { name = "LS b1 warm wall", unit = "s", better = "lower", file = "{out}/ls.json", json = "/walls_s/1" }

# the output check: hash, gate, or both
fingerprint = { hash = ["sh", "-c", "sha256sum < {out}/ls.texts.json"] }
```

**Placeholders**, usable in `argv`, `cwd`, `env` values, `metric.file` and the fingerprint commands:

| Placeholder | Expands to |
|---|---|
| `{bin}` | the frozen binary for this arm |
| `{out}` | an empty per-arm output directory |
| `{arm_dir}` | the per-arm directory holding `stdout.txt`, `stderr.txt` and `out/` |
| `{stdout}` | the arm's captured stdout |
| `{ctl_out}` | the reference control arm's `out/`, for gates that compare |
| `{run_dir}` | the run directory |
| `{repo}` | the adapter's `repo` |

Only `{name}` with lowercase letters and underscores is a placeholder, and `${NAME}` is left alone, so shell snippets pass through. An unknown placeholder fails at prepare time.

**Metric.** `file` defaults to `{stdout}` and may be a glob that matches exactly one file. Read the value with either `regex`, whose first capture group is the number, or `json`, a JSON pointer such as `/implementations/cuda/measurement/time_seconds`. `better` is `lower` or `higher`. The value must be a positive, finite number.

**Fingerprint.**

- `hash`: a command whose trimmed stdout identifies the output. Every arm must match the first control arm. Keep paths out of its output: `sha256sum FILE` prints the per-arm path, so use `sha256sum < FILE` or `cat ... | sha256sum`. Empty output, or the sha256 of empty input (a glob that matched nothing), is an error.
- `gate`: a command that must exit 0, typically comparing `{out}` with `{ctl_out}` against accuracy limits. Use a gate rather than a hash for changes to arithmetic, where outputs may legitimately differ within limits. speakrs's `der_gate.py` is an example.

## Run directory

```
plan.json         resolved bench, frozen binaries with sha256 and source commits, settings
job.json          homebased queue spec
bin/              control, experiment, gpu-ab
arms/NN-p<k>-ctl/ stdout.txt, stderr.txt, fingerprint.txt, gate.txt, out/
result.json       environment, every arm with GPU snapshots, pairs, statistics, noise, verdict
LOG-entry.md      draft LOG.md entry
```

`result.json` is rewritten after every arm while the run is in progress (status `running`), so a killed job leaves a partial record. A refused run has status `failed`, the error, and no statistics.

## Development

```sh
just ci   # fmt check, clippy, tests; what CI runs
```

To release: commit, `just bump patch` (or `minor`, `major`), commit the bump, push, then `just release` and `just release-watch`. The Release workflow publishes a static `x86_64-unknown-linux-musl` binary, an `aarch64-apple-darwin` binary and `install.sh`.

[AGENTS.md](AGENTS.md) lists what gpu-ab deliberately leaves out and where those needs belong instead.

### Tests

Unit tests cover the t-interval, the verdict rule, ABBA order and placeholder expansion. `crates/gpu-ab/tests/end_to_end.rs` runs the CLI against a fake bench script and a fake `nvidia-smi` (Linux) or `ioreg` (macOS), with no GPU: an A/A run, an A/B run that accepts a clear win, a broken experiment refused by its hash, one refused by its gate, and a busy GPU that invalidates every arm. CI runs them on both.
