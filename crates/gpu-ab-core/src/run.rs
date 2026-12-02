//! Executes a prepared run: every arm back to back, then every arm's output checked
//! before any timing counts
//!
//! Timing and checking are separate phases so a queue job can hand the GPU back as soon
//! as the last arm ends and run the checks, which can take many CPU seconds per arm, as
//! a CPU task afterwards. Every arm's output stays in its `out/` until then

use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    time::Instant,
};

use eyre::{Result, WrapErr, bail, eyre};
use regex::Regex;

use crate::{
    adapter::{MetricSpec, Vars},
    gpu::{self, AppleArm, BenchSampler, GpuSnapshot},
    plan::{OutputCheck, Plan},
    record::{ArmRecord, RunResult, Status},
    schedule::{Arm, Slot, abba},
    time::now_ct,
};

/// Variables that pick a GPU; checks run without the arm's values for them, since in
/// the queue they run as a CPU task after the GPU has gone to the next job
const GPU_SELECTORS: [&str; 4] = [
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
];

/// sha256 of empty input: a hash command whose glob matched nothing prints this
const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// When a run checks its arms' outputs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckPhase {
    /// Right after the last timed arm, in the same process
    AfterTiming,
    /// Later, through [`check`]; the run stops at status `timed`
    Deferred,
}

/// Runs every arm of the plan in `run_dir`, writing `result.json` as it goes, then checks
/// the outputs and decides unless `phase` defers the checks
///
/// A failed command or an output mismatch stops the run: the result is written with
/// status `failed` and the error is returned. `progress` receives one line per arm
pub fn execute(run_dir: &Path, phase: CheckPhase, progress: &mut dyn FnMut(&str)) -> Result<RunResult> {
    let run_dir = run_dir
        .canonicalize()
        .wrap_err_with(|| format!("run directory {}", run_dir.display()))?;
    let plan = Plan::load(&run_dir)?;
    let arms_dir = run_dir.join("arms");
    if arms_dir.exists() {
        bail!(
            "{} already ran; prepare a fresh run directory instead of re-running it",
            run_dir.display()
        );
    }

    fs::create_dir(&arms_dir)?;
    let mut result = RunResult::new(plan, run_dir);
    if let Err(err) = run_arms(&mut result, progress) {
        return fail(result, err);
    }

    if phase == CheckPhase::Deferred && result.plan.output.compares() {
        result.status = Status::Timed;
        result.write()?;
        progress(&format!(
            "timed {} arms; outputs are checked by `gpu-ab check {}`",
            result.arms.len(),
            result.run_dir.display()
        ));
        return Ok(result);
    }

    check_and_decide(result, progress)
}

/// Checks the outputs of a run that stopped at status `timed`, then decides
///
/// A mismatch fails the run exactly as it would have inside `execute`
pub fn check(run_dir: &Path, progress: &mut dyn FnMut(&str)) -> Result<RunResult> {
    let run_dir = run_dir
        .canonicalize()
        .wrap_err_with(|| format!("run directory {}", run_dir.display()))?;
    let result = RunResult::load(&run_dir)?;
    if result.status != Status::Timed {
        bail!(
            "{} has status {}; only a run timed with `run --defer-check` waits for its check",
            run_dir.display(),
            result.status
        );
    }

    check_and_decide(result, progress)
}

fn check_and_decide(mut result: RunResult, progress: &mut dyn FnMut(&str)) -> Result<RunResult> {
    match check_outputs(&mut result) {
        Ok(Some(line)) => progress(&line),
        Ok(None) => {}
        Err(err) => return fail(result, err),
    }

    result.status = Status::Complete;
    result.finished = Some(now_ct());
    result.summarize(None);
    result.write()?;
    Ok(result)
}

fn fail(mut result: RunResult, err: eyre::Report) -> Result<RunResult> {
    result.status = Status::Failed;
    result.error = Some(format!("{err:#}"));
    result.finished = Some(now_ct());
    result.write()?;
    Err(err)
}

fn run_arms(result: &mut RunResult, progress: &mut dyn FnMut(&str)) -> Result<()> {
    result.environment = Some(gpu::environment().wrap_err("reading the GPU environment")?);
    result.write()?;

    let slots = abba(result.plan.warmup, result.plan.pairs);
    if slots.first().is_some_and(|s| s.arm != Arm::Control) {
        bail!("the first arm must be a control arm");
    }

    let total = slots.len();
    for slot in slots {
        let arm = run_arm(result, &slot).wrap_err_with(|| format!("arm {} ({})", slot.label(), slot.arm.short()))?;
        progress(&format!(
            "[{:>2}/{total}] {:<10} {} {:.4}{}  wall {:.1}s{}",
            slot.index + 1,
            arm.label,
            result.plan.bench.metric.name,
            arm.metric,
            result
                .plan
                .bench
                .metric
                .unit
                .as_deref()
                .map(|u| format!(" {u}"))
                .unwrap_or_default(),
            arm.wall_s,
            arm.invalid_reason
                .as_deref()
                .map(|r| format!("  INVALID: {r}"))
                .unwrap_or_default(),
        ));
        result.arms.push(arm);
        result.write()?;
    }

    Ok(())
}

/// What an arm's commands see: placeholders, working directory and environment
struct ArmContext {
    vars: Vars,
    cwd: PathBuf,
    env: BTreeMap<String, String>,
}

impl ArmContext {
    /// `ctl_out` is the reference control arm's `out/`, the arm's own for the first arm
    fn new(result: &RunResult, slot: &Slot, ctl_out: Option<&Path>) -> Result<Self> {
        let plan = &result.plan;
        let arm_dir = arm_dir(result, slot);
        let out = arm_dir.join("out");
        let (frozen, arm_env) = plan.arm(slot.arm);
        let mut vars = Vars::new();
        vars.set("bin", path_str(&frozen.path))
            .set("out", path_str(&out))
            .set("arm_dir", path_str(&arm_dir))
            .set("stdout", path_str(&arm_dir.join("stdout.txt")))
            .set("ctl_out", path_str(ctl_out.unwrap_or(&out)))
            .set("run_dir", path_str(&result.run_dir))
            .set("repo", path_str(&plan.repo));

        let cwd = match &plan.bench.cwd {
            Some(c) => PathBuf::from(vars.expand(c)?),
            None => plan.repo.clone(),
        };
        let env = plan
            .bench
            .env
            .iter()
            .chain(arm_env)
            .map(|(k, v)| Ok((k.clone(), vars.expand(v)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(Self { vars, cwd, env })
    }
}

fn arm_dir(result: &RunResult, slot: &Slot) -> PathBuf {
    result.run_dir.join("arms").join(slot.label())
}

/// Runs one arm and reads its metric; its output is checked later, by [`check_outputs`]
fn run_arm(result: &RunResult, slot: &Slot) -> Result<ArmRecord> {
    let bench = &result.plan.bench;
    let label = slot.label();
    let arm_dir = arm_dir(result, slot);
    fs::create_dir_all(arm_dir.join("out"))?;
    let stdout_path = arm_dir.join("stdout.txt");
    let stderr_path = arm_dir.join("stderr.txt");

    // the first arm is the reference control, whose own out/ is its {ctl_out}
    let ctl_out = result.arms.first().map(|a| a.dir.join("out"));
    let ArmContext { vars, cwd, env } = ArmContext::new(result, slot, ctl_out.as_deref())?;
    let argv = vars.expand_all(&bench.argv)?;

    let gpu_before = gpu::snapshot()?;
    let started = Instant::now();
    // every arm is a fresh process, so no state carries over from the arm before it
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(&cwd)
        .envs(&env)
        .stdin(Stdio::null())
        .stdout(File::create(&stdout_path)?)
        .stderr(File::create(&stderr_path)?)
        .spawn()
        .wrap_err_with(|| format!("starting {:?} in {}", argv[0], cwd.display()))?;
    let sampler = BenchSampler::start(child.id());
    let status = child.wait().wrap_err_with(|| format!("waiting for {:?}", argv[0]))?;
    let wall_s = started.elapsed().as_secs_f64();
    let bench_clients = sampler.finish();
    let gpu_after = gpu::snapshot()?;
    let apple = match (&gpu_before.apple, &gpu_after.apple) {
        (Some(before), Some(after)) => {
            let pstates = result
                .environment
                .as_ref()
                .and_then(|e| e.gpus.first())
                .and_then(|g| g.pstates_mhz.as_deref());
            Some(AppleArm::between(before, after, wall_s, &bench_clients, pstates))
        }
        _ => None,
    };

    if !status.success() {
        bail!("bench exited with {status}; stderr tail:\n{}", tail(&stderr_path, 15));
    }

    let metric = read_metric(&bench.metric, &vars).wrap_err("reading the metric")?;
    let invalid_reason = other_processes(&gpu_before, "before")
        .or_else(|| other_processes(&gpu_after, "after"))
        .or_else(|| apple.as_ref().and_then(AppleArm::invalid_reason));
    Ok(ArmRecord {
        slot: slot.clone(),
        label,
        dir: arm_dir,
        metric,
        wall_s,
        fingerprint: None,
        gate_passed: None,
        valid: invalid_reason.is_none(),
        invalid_reason,
        gpu_before,
        gpu_after,
        apple,
    })
}

/// Checks every timed arm's output against the first control arm's, in arm order, and
/// returns a line for the progress log
///
/// The first failing arm stops the check with an error naming it. A changed-output run
/// compares nothing and returns `None`
fn check_outputs(result: &mut RunResult) -> Result<Option<String>> {
    if let OutputCheck::Changed { .. } = &result.plan.output {
        return Ok(None);
    }

    let Some(first) = result.arms.first() else {
        bail!("no timed arms to check");
    };
    let (ref_label, ref_out) = (first.label.clone(), first.dir.join("out"));
    let started = Instant::now();
    for i in 0..result.arms.len() {
        let slot = result.arms[i].slot.clone();
        let reference = result.reference_fingerprint.clone();
        let (fingerprint, gate_passed) = check_arm(result, &slot, &ref_out, &ref_label, reference.as_deref())
            .wrap_err_with(|| format!("arm {} ({})", slot.label(), slot.arm.short()))?;
        if i == 0 {
            result.reference_fingerprint = fingerprint.clone();
        }

        let arm = &mut result.arms[i];
        arm.fingerprint = fingerprint;
        arm.gate_passed = gate_passed;
    }

    Ok(Some(format!(
        "checked {} arms' outputs against {ref_label} in {:.1}s",
        result.arms.len(),
        started.elapsed().as_secs_f64()
    )))
}

/// Runs the hash and gate commands on one arm's output
fn check_arm(
    result: &RunResult,
    slot: &Slot,
    ref_out: &Path,
    ref_label: &str,
    reference: Option<&str>,
) -> Result<(Option<String>, Option<bool>)> {
    let fp_spec = &result.plan.bench.fingerprint;
    let arm_dir = arm_dir(result, slot);
    let out = arm_dir.join("out");
    let ArmContext { vars, cwd, mut env } = ArmContext::new(result, slot, Some(ref_out))?;
    env.retain(|k, _| !GPU_SELECTORS.contains(&k.as_str()));

    let fingerprint = match &fp_spec.hash {
        Some(cmd) => {
            let fp = hash_output(&vars.expand_all(cmd)?, &cwd, &env, &arm_dir)?;
            if let Some(want) = reference
                && want != fp
            {
                bail!(
                    "output fingerprint {} differs from the control's {} (arm {ref_label}); \
                     refusing to time a run whose output changed. Compare {} with the control arm's out/",
                    short(&fp),
                    short(want),
                    out.display(),
                );
            }

            Some(fp)
        }
        None => None,
    };

    let gate_passed = match &fp_spec.gate {
        Some(cmd) => {
            let argv = vars.expand_all(cmd)?;
            let log = arm_dir.join("gate.txt");
            let status = run_logged(&argv, &cwd, &env, &log)?;
            if !status.success() {
                bail!(
                    "gate {:?} failed with {status}; output tail:\n{}",
                    argv.join(" "),
                    tail(&log, 15)
                );
            }

            Some(true)
        }
        None => None,
    };

    Ok((fingerprint, gate_passed))
}

/// Runs the hash command and returns its trimmed stdout, refusing empty output or the
/// hash of nothing
fn hash_output(argv: &[String], cwd: &Path, env: &BTreeMap<String, String>, arm_dir: &Path) -> Result<String> {
    let log = arm_dir.join("fingerprint.txt");
    let output = Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(cwd)
        .envs(env)
        .stdin(Stdio::null())
        .output()
        .wrap_err_with(|| format!("starting hash command {:?}", argv[0]))?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    fs::write(
        &log,
        format!("{stdout}\n--- stderr\n{}", String::from_utf8_lossy(&output.stderr)),
    )?;

    if !output.status.success() {
        bail!(
            "hash command {:?} failed with {}; see {}",
            argv.join(" "),
            output.status,
            log.display()
        );
    }

    if stdout.is_empty() || stdout.starts_with(EMPTY_SHA256) {
        bail!(
            "hash command {:?} hashed no output; did its paths match anything? See {}",
            argv.join(" "),
            log.display()
        );
    }

    Ok(stdout)
}

fn run_logged(argv: &[String], cwd: &Path, env: &BTreeMap<String, String>, log: &Path) -> Result<ExitStatus> {
    let file = File::create(log)?;
    Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(cwd)
        .envs(env)
        .stdin(Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file)
        .status()
        .wrap_err_with(|| format!("starting {:?}", argv[0]))
}

/// Reads the metric named by the adapter from the arm's files
pub fn read_metric(spec: &MetricSpec, vars: &Vars) -> Result<f64> {
    let pattern = vars.expand(&spec.file)?;
    let mut matches: Vec<PathBuf> = glob::glob(&pattern)?.collect::<Result<_, _>>()?;
    let path = match matches.len() {
        1 => matches.remove(0),
        0 => bail!("metric file {pattern} matched nothing"),
        n => bail!("metric file {pattern} matched {n} files, need exactly one"),
    };
    let text = fs::read_to_string(&path).wrap_err_with(|| format!("reading {}", path.display()))?;

    let value = if let Some(re) = &spec.regex {
        let re = Regex::new(re)?;
        let caps = re
            .captures(&text)
            .ok_or_else(|| eyre!("metric regex {re} found nothing in {}", path.display()))?;
        let raw = caps
            .get(1)
            .ok_or_else(|| eyre!("metric regex {re} has no first group"))?
            .as_str();
        raw.trim()
            .parse::<f64>()
            .wrap_err_with(|| format!("metric {raw:?} from {} is not a number", path.display()))?
    } else {
        let ptr = spec.json.as_deref().unwrap_or_default();
        let json: serde_json::Value =
            serde_json::from_str(&text).wrap_err_with(|| format!("parsing {}", path.display()))?;
        json.pointer(ptr)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| eyre!("no number at JSON pointer {ptr} in {}", path.display()))?
    };

    if !(value.is_finite() && value > 0.0) {
        bail!(
            "metric {value} from {} must be a positive finite number",
            path.display()
        );
    }

    Ok(value)
}

fn other_processes(snap: &GpuSnapshot, when: &str) -> Option<String> {
    if snap.compute_apps.is_empty() {
        return None;
    }

    let procs: Vec<String> = snap
        .compute_apps
        .iter()
        .map(|a| format!("{} {}", a.pid, a.name))
        .collect();
    Some(format!("other process on the GPU {when} the arm: {}", procs.join(", ")))
}

fn tail(path: &Path, lines: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn short(s: &str) -> &str {
    &s[..s.len().min(12)]
}
