//! Homebased queue job spec for a prepared run
//!
//! gpu-ab doesn't talk to the queue. It writes a one-step spec that runs every arm back
//! to back inside a single job, and prints the submit command. When the run compares
//! outputs, the job only times the arms, and a CPU task chained after it with `--after`
//! checks them, so the GPU isn't held while hash and gate commands run

use std::path::Path;

use serde_json::{Value, json};

use crate::plan::{Mode, Plan};

/// Name of a run's queue entries, capped at the schema's 120 characters
fn name(plan: &Plan, suffix: &str) -> String {
    let mode = match plan.mode {
        Mode::AA => "A/A",
        Mode::AB => "A/B",
    };
    format!(
        "gpu-ab {} {} {} {mode}{suffix}",
        plan.adapter_name, plan.bench_name, plan.label
    )
    .chars()
    .take(120)
    .collect()
}

/// Argv of the queue job's only step: time every arm, and decide right away only when
/// there is nothing to check
pub fn run_argv(plan: &Plan, run_dir: &Path) -> Vec<String> {
    let mut argv = vec![plan.runner.path.display().to_string(), "run".to_owned()];
    if plan.output.compares() {
        argv.push("--defer-check".to_owned());
    }

    argv.push(run_dir.display().to_string());
    argv
}

pub const JOB_FILE: &str = "job.json";

/// Spec for `homebased resource job submit`, following `homebased resource schema`
pub fn spec(plan: &Plan, run_dir: &Path) -> Value {
    json!({
        "api_version": 1,
        "name": name(plan, ""),
        "cwd": run_dir,
        "priority": plan.job.priority,
        // a timing run must never be cut short and restarted
        "preempt": {"mode": "wait"},
        "resource": plan.job.resource,
        "timeout": plan.job.timeout,
        "steps": [{"type": "task", "command": run_argv(plan, run_dir)}],
    })
}

/// Shell command that submits the run's job with its saved id
pub fn submit_command(plan: &Plan, run_dir: &Path) -> String {
    format!(
        "homebased --json resource job submit --job-id {} --spec {}",
        plan.job.id,
        shell_quote(&run_dir.join(JOB_FILE).display().to_string())
    )
}

/// Shell command that queues the output check as a CPU task that starts once the job has
/// succeeded; `None` when the run compares no outputs
///
/// A failed job cancels the task, and a failed check fails the task, so either way the
/// run ends with status `failed` and no verdict
pub fn check_command(plan: &Plan, run_dir: &Path) -> Option<String> {
    if !plan.output.compares() {
        return None;
    }

    let run_dir = shell_quote(&run_dir.display().to_string());
    Some(format!(
        "homebased task run --name {} --after {} --cwd {run_dir} -- {} check {run_dir}",
        shell_quote(&name(plan, " check")),
        plan.job.id,
        shell_quote(&plan.runner.path.display().to_string()),
    ))
}

/// Quotes `word` for a POSIX shell, leaving words made only of safe characters as they are
///
/// Printed commands are meant to be pasted, so a run directory with spaces or quotes must
/// stay one argument
pub fn shell_quote(word: &str) -> String {
    let safe = |c: char| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c);
    if !word.is_empty() && word.chars().all(safe) {
        return word.to_string();
    }

    format!("'{}'", word.replace('\'', "'\\''"))
}

#[cfg(test)]
mod tests {
    use super::shell_quote;

    #[test]
    fn quoted_paths_stay_one_shell_word() {
        assert_eq!(shell_quote("/runs/exp07"), "/runs/exp07");
        assert_eq!(shell_quote("/Users/Jane Doe/runs"), "'/Users/Jane Doe/runs'");
        assert_eq!(shell_quote("it's"), r"'it'\''s'");
        assert_eq!(shell_quote(""), "''");
    }
}
