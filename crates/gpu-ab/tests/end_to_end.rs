//! Runs the CLI end to end against a fake bench script and a fake `nvidia-smi`, no GPU

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use serde_json::Value;
use tempfile::TempDir;

const FAKE_SMI: &str = r#"#!/bin/sh
case "$1" in
  --query-gpu=index,name*) echo "0, Fake GPU, 595.99.02, 32607, 3090, 575.00" ;;
  --query-gpu=*) echo "0, 2900, 13801, 55, 310.5, 97, 0x0000000000000004" ;;
  --query-compute-apps=*) [ -n "$FAKE_GPU_BUSY" ] && echo "4242, /usr/bin/other job, 1024" ;;
  *) echo "| NVIDIA-SMI 595.99.02    Driver Version: 595.99.02    CUDA Version: 13.2 |" ;;
esac
exit 0
"#;

/// A bench whose metric is `base` plus a small wobble from a shared counter, and whose
/// output file holds `text`
fn bench_script(base: &str, text: &str) -> String {
    format!(
        r#"#!/bin/sh
set -e
out=$1
n=$(cat "$COUNTER" 2>/dev/null || echo 0)
echo $((n + 1)) > "$COUNTER"
echo "{text}" > "$out/result.txt"
echo "loading model"
echo "time: {base}$((n % 3)) s"
"#
    )
}

const ADAPTER: &str = r#"
name = "fake"
repo = "REPO"

[bench.quick]
description = "fake bench"
argv = ["{bin}", "{out}"]
env = { COUNTER = "{run_dir}/counter" }
metric = { name = "wall", unit = "s", better = "lower", regex = 'time: ([0-9.]+) s' }
fingerprint = { hash = ["sh", "-c", "sha256sum {out}/result.txt | cut -c1-64"], gate = ["cmp", "{out}/result.txt", "{ctl_out}/result.txt"] }
"#;

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("fakebin")).unwrap();
        write_exec(&root.join("fakebin/nvidia-smi"), FAKE_SMI);
        write_exec(&root.join("ctl.sh"), &bench_script("10.0", "speaker A 0.00 1.50"));
        write_exec(&root.join("fast.sh"), &bench_script("9.5", "speaker A 0.00 1.50"));
        write_exec(&root.join("broken.sh"), &bench_script("9.5", "speaker B 0.00 1.50"));
        fs::write(
            root.join("adapter.toml"),
            ADAPTER.replace("REPO", root.to_str().unwrap()),
        )
        .unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn gpu_ab(&self, args: &[&str], busy: bool) -> Output {
        let path = format!("{}:{}", self.path("fakebin").display(), std::env::var("PATH").unwrap());
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gpu-ab"));
        cmd.args(args).current_dir(self.dir.path()).env("PATH", path);
        if busy {
            cmd.env("FAKE_GPU_BUSY", "1");
        }

        cmd.output().unwrap()
    }

    /// Prepares a run with the given extra args, checks the job spec, runs it, and
    /// returns the run's output and result.json
    fn prepare_and_run(&self, name: &str, extra: &[&str], busy: bool) -> (Output, Value) {
        let run_dir = self.path(name);
        let mut args = vec![
            "prepare",
            "--adapter",
            "adapter.toml",
            "--label",
            name,
            "--ctl",
            "ctl.sh",
            "--run-dir",
            run_dir.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let prep = self.gpu_ab(&args, busy);
        assert!(
            prep.status.success(),
            "prepare failed: {}",
            String::from_utf8_lossy(&prep.stderr)
        );
        assert!(String::from_utf8_lossy(&prep.stdout).contains("resource job submit --job-id"));

        let job: Value = serde_json::from_str(&fs::read_to_string(run_dir.join("job.json")).unwrap()).unwrap();
        let step = &job["steps"][0]["command"];
        assert_eq!(job["preempt"]["mode"], "wait");
        assert_eq!(job["resource"], "gpu0");
        assert_eq!(step[1], "run");
        assert_eq!(step[2], run_dir.to_str().unwrap());
        assert!(
            Path::new(step[0].as_str().unwrap()).starts_with(&run_dir),
            "job must run the frozen gpu-ab copy"
        );

        let out = self.gpu_ab(&["run", run_dir.to_str().unwrap()], busy);
        let result: Value = serde_json::from_str(&fs::read_to_string(run_dir.join("result.json")).unwrap()).unwrap();
        (out, result)
    }
}

fn write_exec(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn aa_run_measures_noise_and_does_not_accept() {
    let fx = Fixture::new();
    let (out, result) = fx.prepare_and_run("aa", &["--aa"], false);
    assert!(
        out.status.success(),
        "{}{}",
        stdout(&out),
        String::from_utf8_lossy(&out.stderr)
    );

    assert_eq!(result["status"], "complete");
    assert_eq!(result["plan"]["mode"], "A/A");
    assert_eq!(
        result["plan"]["control"]["sha256"],
        result["plan"]["experiment"]["sha256"]
    );
    assert_ne!(result["plan"]["control"]["path"], result["plan"]["experiment"]["path"]);

    // 2 warmup arms + 6 pairs, in ABBA order after the warmup
    let arms = result["arms"].as_array().unwrap();
    let order: String = arms
        .iter()
        .map(
            |a| match (a["slot"]["arm"].as_str().unwrap(), a["slot"]["pair"].is_null()) {
                ("control", true) => 'a',
                ("experiment", true) => 'b',
                ("control", false) => 'A',
                _ => 'B',
            },
        )
        .collect();
    assert_eq!(order, "abABBAABBAABBA");
    assert!(arms.iter().all(|a| a["valid"] == true && a["gate_passed"] == true));
    assert!(
        arms.iter()
            .all(|a| Path::new(a["dir"].as_str().unwrap()).join("stdout.txt").exists())
    );

    // the counter wobble gives a nonzero noise figure, taken from this run
    let sd = result["stats"]["sd"].as_f64().unwrap();
    assert!(sd > 0.0 && sd < 0.01, "sd {sd}");
    assert_eq!(result["stats"]["n"], 6);
    assert_eq!(result["noise"]["source"], "this run");
    assert_ne!(result["verdict"]["decision"], "ACCEPT");

    let log = fs::read_to_string(fx.path("aa/LOG-entry.md")).unwrap();
    assert!(
        log.starts_with("## ") && log.contains(" CT aa fake quick A/A: noise "),
        "{log}"
    );
    assert!(
        log.contains("identical on all 14 arms") && log.contains("CUDA 13.2"),
        "{log}"
    );

    // the noise feeds an A/B run, which accepts a clear 5% win
    let (out, ab) = fx.prepare_and_run(
        "ab",
        &["--exp", "fast.sh", "--noise-from", fx.path("aa").to_str().unwrap()],
        false,
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(ab["plan"]["mode"], "A/B");
    let mean = ab["stats"]["mean"].as_f64().unwrap();
    assert!((1.04..1.06).contains(&mean), "mean {mean}");
    assert_eq!(ab["verdict"]["decision"], "ACCEPT", "{}", ab["verdict"]);
    assert!(stdout(&out).contains("ACCEPT"));
    let log = fs::read_to_string(fx.path("ab/LOG-entry.md")).unwrap();
    assert!(
        log.contains("fake quick: ACCEPT, x1.05") && log.contains("Decision: <fill in>"),
        "{log}"
    );

    // a re-run of a finished directory is refused
    let again = fx.gpu_ab(&["run", fx.path("ab").to_str().unwrap()], false);
    assert!(!again.status.success());
}

#[test]
fn wrong_output_is_refused_without_a_verdict() {
    let fx = Fixture::new();
    let (out, result) = fx.prepare_and_run("broken", &["--exp", "broken.sh", "--noise", "0.2%"], false);
    assert!(!out.status.success(), "a broken experiment must fail the job");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("output fingerprint") && err.contains("01-w-exp"), "{err}");

    assert_eq!(result["status"], "failed");
    assert!(result["verdict"].is_null() && result["stats"].is_null());
    assert_eq!(
        result["arms"].as_array().unwrap().len(),
        1,
        "only the first control arm passed"
    );
    let log = fs::read_to_string(fx.path("broken/LOG-entry.md")).unwrap();
    assert!(log.contains("refused") && !log.contains("ACCEPT"), "{log}");
}

#[test]
fn failing_gate_is_refused_even_without_a_hash() {
    let fx = Fixture::new();
    let adapter = fs::read_to_string(fx.path("adapter.toml")).unwrap();
    let gate_only = adapter.replace(
        r#"hash = ["sh", "-c", "sha256sum {out}/result.txt | cut -c1-64"], "#,
        "",
    );
    assert_ne!(adapter, gate_only);
    fs::write(fx.path("adapter.toml"), gate_only).unwrap();

    let (out, result) = fx.prepare_and_run("gate", &["--exp", "broken.sh"], false);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("gate"));
    assert_eq!(result["status"], "failed");
}

#[test]
fn other_gpu_process_invalidates_arms() {
    let fx = Fixture::new();
    let (out, result) = fx.prepare_and_run("busy", &["--exp", "fast.sh", "--noise", "0.2%"], true);
    assert!(out.status.success());
    let arms = result["arms"].as_array().unwrap();
    assert!(arms.iter().all(|a| a["valid"] == false));
    assert!(
        arms[0]["invalid_reason"]
            .as_str()
            .unwrap()
            .contains("4242 /usr/bin/other job")
    );
    assert_eq!(result["verdict"]["decision"], "INCONCLUSIVE");
    assert!(
        result["verdict"]["reason"]
            .as_str()
            .unwrap()
            .contains("fewer than 2 valid pairs")
    );
}
