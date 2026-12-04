//! A program of one's own over `mag-mar`'s library, carrying a unit `mag-mar` does not, in one
//! pool with `mag-mar`'s own binary: a job whose part uses that unit waits while no member
//! carries it, is placed when the program that does joins, its part on that program's member
//! alone, and runs to its results.
//!
//! The program is the example `own_units`, whose units this binary includes; this test runs
//! without libtest's harness, so that the binary is also that program: started with
//! `MAG_MAR_TEST_OWN_UNITS` set, it is `mag_mar::program` with the example's units.

use std::process::ExitCode;

#[cfg(unix)]
#[path = "../examples/own_units.rs"]
mod own_units;

/// Set in the environment of this binary started as the program of one's own.
#[cfg(unix)]
const AS_MEMBER: &str = "MAG_MAR_TEST_OWN_UNITS";

/// The tests, by name, each run when no name given to `cargo test` leaves it out.
#[cfg(unix)]
const TESTS: [(&str, fn()); 2] = [
    (
        "a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it",
        test::a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it,
    ),
    (
        "a_coordinator_of_ones_own_runs_its_unit_on_its_own_device",
        test::a_coordinator_of_ones_own_runs_its_unit_on_its_own_device,
    ),
];

fn main() -> ExitCode {
    #[cfg(unix)]
    {
        if std::env::var_os(AS_MEMBER).is_some() {
            return mag_mar::program(own_units::units());
        }
        // Names given to `cargo test`: run only the tests they name a part of.
        let filters: Vec<String> = std::env::args()
            .skip(1)
            .filter(|a| !a.starts_with('-'))
            .collect();
        let chosen: Vec<&(&str, fn())> = TESTS
            .iter()
            .filter(|(name, _)| {
                filters.is_empty() || filters.iter().any(|f| name.contains(f.as_str()))
            })
            .collect();
        println!("\nrunning {} tests", chosen.len());
        for (name, test) in chosen {
            test();
            println!("test {name} ... ok");
        }
        println!();
    }
    ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::io::{BufRead, BufReader};
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        Backend, Description, DeviceId, Dtype, Member, Offer, Peer, Start, Tolerance, Trust,
    };
    use mag_mar::issue::Authority;

    use super::AS_MEMBER;

    /// Items, each of so many elements.
    const ELEMENTS: usize = 8;
    const ITEMS: usize = 4;

    /// The pool's files in a directory of their own.
    struct Files {
        dir: PathBuf,
        authority: Authority,
    }

    impl Files {
        fn new(test: &str) -> Files {
            let dir = std::env::temp_dir()
                .join(format!("mag-mar-own-units-{test}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Files {
                dir,
                authority: Authority::new(1).unwrap(),
            }
        }

        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_str().unwrap().into()
        }

        /// The pool: `workstation`, which coordinates, and `laptop`, one CPU device each.
        fn pool(&self) -> Description {
            let member = |name: &str| Member {
                name: name.into(),
                trust: Trust::Owner,
                give_back_seconds: 10.0,
                units: None,
            };
            let offer = |member: &str| Offer {
                device: DeviceId {
                    member: member.into(),
                    index: 0,
                },
                backend: Backend::Flex,
                memory_bytes: 1 << 30,
                tolerances: vec![Tolerance::F32],
                dtypes: vec![Dtype::F32],
                costs: vec![],
            };
            Description {
                at: 0.0,
                members: vec![member("workstation"), member("laptop")],
                offers: vec![offer("workstation"), offer("laptop")],
                jobs: vec![],
                formats: vec![],
            }
        }

        /// `member`'s start file, which dials the coordinator at `coordinator` if given, keeps
        /// blobs in a state directory of its own, and answers on loopback. Its path.
        fn start(&self, member: &str, coordinator: Option<&str>) -> PathBuf {
            let issued = self.authority.issue(member, 1).unwrap();
            let (cert, key) = (format!("{member}.pem"), format!("{member}.key"));
            std::fs::write(self.dir.join(&cert), &issued.certificate).unwrap();
            std::fs::write(self.dir.join(&key), &issued.key).unwrap();
            std::fs::set_permissions(
                self.dir.join(&key),
                std::os::unix::fs::PermissionsExt::from_mode(0o600),
            )
            .unwrap();
            let other = if member == "workstation" {
                "laptop"
            } else {
                "workstation"
            };
            let start = Start {
                member: member.into(),
                listen: Some("127.0.0.1:0".into()),
                pool: self.pool(),
                authority: self.authority.certificate().into(),
                peers: vec![Peer {
                    member: other.into(),
                    address: coordinator.map(String::from),
                }],
                coordinator: "workstation".into(),
                ledger: self.path("ledger.jsonl"),
                door: self.path("door.sock"),
                idle_seconds: 900.0,
                certificate_file: self.path(&cert),
                key_file: self.path(&key),
                state_directory: Some(self.path(&format!("state-{member}"))),
            };
            let file = self.dir.join(format!("{member}.json"));
            std::fs::write(&file, start.to_json()).unwrap();
            file
        }

        /// A safetensors file of the one `f32` tensor `name` of `values`, in the directory.
        fn f32_file(&self, file: &str, name: &str, values: &[f32]) -> PathBuf {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![values.len()],
                &bytes,
            )
            .unwrap();
            let data = safetensors::serialize([(name, view)], None).unwrap();
            let path = self.dir.join(file);
            std::fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// A member's program, running, its standard error read a line at a time. Killed if
    /// dropped still running.
    struct Program {
        child: Child,
        lines: mpsc::Receiver<String>,
        said: Vec<String>,
    }

    impl Program {
        /// `mag-mar`'s own binary, or, `own`, this binary as the program of one's own.
        fn start(start: &Path, own: bool) -> Program {
            let mut command = if own {
                let mut command = Command::new(std::env::current_exe().unwrap());
                command.env(AS_MEMBER, "1");
                command
            } else {
                Command::new(env!("CARGO_BIN_EXE_mag-mar"))
            };
            let mut child = command
                .env("MAG_START", start)
                .env("CUBECL_CUDA_TF32", "0")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let stderr = child.stderr.take().unwrap();
            let (tx, lines) = mpsc::channel();
            thread::spawn(move || {
                for line in BufReader::new(stderr).lines() {
                    let Ok(line) = line else { return };
                    if tx.send(line).is_err() {
                        return;
                    }
                }
            });
            Program {
                child,
                lines,
                said: Vec::new(),
            }
        }

        /// Waits for a line that holds `what`, and returns it.
        fn says(&mut self, what: &str) -> String {
            if let Some(line) = self.said.iter().find(|l| l.contains(what)) {
                return line.clone();
            }
            let limit = Instant::now() + Duration::from_secs(60);
            loop {
                let left = limit.saturating_duration_since(Instant::now());
                match self.lines.recv_timeout(left) {
                    Ok(line) => {
                        self.said.push(line.clone());
                        if line.contains(what) {
                            return line;
                        }
                    }
                    Err(_) => panic!("no line with `{what}`; it said {:#?}", self.said),
                }
            }
        }

        /// SIGTERM, and its exit status once it ends.
        fn terminate(&mut self) -> ExitStatus {
            // SAFETY: kill(2) on the child this test started and has not waited for.
            assert_eq!(
                unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) },
                0
            );
            let limit = Instant::now() + Duration::from_secs(60);
            loop {
                if let Some(status) = self.child.try_wait().unwrap() {
                    return status;
                }
                assert!(Instant::now() < limit, "still running: {:#?}", self.said);
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    impl Drop for Program {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// The door's command, `mag-mar door ARGS`: its exit status, what it said on standard error,
    /// and its answer, on standard output.
    fn door(start: &Path, args: &[&str]) -> (Option<i32>, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_mag-mar"))
            .arg("door")
            .args(args)
            .env("MAG_START", start)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8(out.stderr).unwrap(),
            String::from_utf8(out.stdout).unwrap(),
        )
    }

    /// Each candidate in `record` removed for a unit its member does not carry: the part, and
    /// the device's member.
    fn removals(record: &serde_json::Value, found: &mut Vec<(String, String)>) {
        match record {
            serde_json::Value::Object(map) => {
                if let Some(unit) = map.get("removed").and_then(|r| r.get("unit")) {
                    found.push((
                        unit["part"].as_str().unwrap().into(),
                        unit["device"]["member"].as_str().unwrap().into(),
                    ));
                }
                map.values().for_each(|v| removals(v, found));
            }
            serde_json::Value::Array(values) => values.iter().for_each(|v| removals(v, found)),
            _ => {}
        }
    }

    /// Item `i`'s elements, small integers, no two items alike.
    fn item(i: usize) -> Vec<i64> {
        (0..ELEMENTS)
            .map(|j| ((7 * i + 5 * j) % 11) as i64 - 5)
            .collect()
    }

    /// Item `i`'s result: `split`, `square` and `sum`, in integers, exact in f32.
    fn expected(i: usize) -> f32 {
        item(i).iter().map(|v| v * v).sum::<i64>() as f32
    }

    /// The job `squares`: `split`, `square` and `sum` over `numbers`, written as a graph file in
    /// the directory; its path.
    fn squares(files: &Files) -> PathBuf {
        let part = |name: &str, unit: &str| {
            serde_json::json!({
                "name": name,
                "unit": { "name": unit, "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": [],
                "tolerance": "f32"
            })
        };
        let edge = |from: &str, to: &str| serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": ELEMENTS * 4 });
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": "squares", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": ELEMENTS * 4, "keep": "site" }],
            "parts": [part("split", "split"), part("square", "square"), part("sum", "sum")],
            "chains": [],
            "edges": [
                edge("numbers", "split"),
                edge("split", "square"),
                edge("square", "sum"),
                { "from": "sum", "dtype": "f32", "bytes": 4 }
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let graph = files.dir.join("squares.json");
        std::fs::write(&graph, text).unwrap();
        graph
    }

    fn path(p: &Path) -> String {
        p.to_str().unwrap().to_string()
    }

    /// Submits `squares` with its items at the door of `start`: as [`door`] answers.
    fn submit(files: &Files, start: &Path) -> (Option<i32>, String, String) {
        let mut args = vec!["submit".to_string(), path(&squares(files))];
        for i in 0..ITEMS {
            let values: Vec<f32> = item(i).into_iter().map(|v| v as f32).collect();
            let file = files.f32_file(&format!("item{i}"), "item", &values);
            args.extend(["--item".into(), "numbers".into(), path(&file)]);
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        door(start, &args)
    }

    /// Waits for `squares` to be done, writes its results out at the door, and checks each
    /// against the one worked out here, bit for bit.
    fn results_are_right(files: &Files, start: &Path) {
        let results = files.dir.join("results");
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            let (code, said, _) = door(start, &["result", "squares", &path(&results)]);
            if code == Some(0) {
                break;
            }
            assert_eq!(code, Some(4), "{said}");
            assert!(Instant::now() < limit, "not done after a minute: {said}");
            thread::sleep(Duration::from_millis(50));
        }
        for i in 0..ITEMS {
            let file = std::fs::read(results.join(format!("sum-{i}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let sum = tensors.tensor("sum").unwrap();
            let got = f32::from_le_bytes(sum.data().try_into().unwrap());
            assert_eq!(got.to_bits(), expected(i).to_bits(), "item {i}: {got}");
        }
    }

    /// The ledger's entries, after its header.
    fn ledger(files: &Files) -> Vec<serde_json::Value> {
        std::fs::read_to_string(files.dir.join("ledger.jsonl"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// By the ledger: `square` ran on `member` alone, once an item, and each result was counted
    /// once.
    fn square_ran_on(files: &Files, member: &str) {
        let entries = ledger(files);
        let steps: Vec<(String, u64)> = entries
            .iter()
            .filter_map(|e| e.pointer("/change/step"))
            .filter(|s| s["part"] == "square")
            .map(|s| {
                (
                    s["member"].as_str().unwrap().into(),
                    s["item"].as_u64().unwrap(),
                )
            })
            .collect();
        let each_once: Vec<(String, u64)> =
            (0..ITEMS as u64).map(|i| (member.to_string(), i)).collect();
        assert_eq!(steps, each_once, "{entries:#?}");
        let results: Vec<u64> = entries
            .iter()
            .filter_map(|e| e.pointer("/change/result"))
            .map(|r| r["item"].as_u64().unwrap())
            .collect();
        assert_eq!(
            results,
            (0..ITEMS as u64).collect::<Vec<_>>(),
            "{entries:#?}"
        );
    }

    /// The first test: see the file's doc. The coordinator runs `mag-mar`'s own binary, so that
    /// only the program of one's own, on the laptop, carries `square`.
    pub fn a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it() {
        let files = Files::new("member");
        let start = files.start("workstation", None);
        let mut workstation = Program::start(&start, false);
        let line = workstation.says("answers at ");
        let at = line.rsplit("answers at ").next().unwrap().to_string();
        workstation.says("serves the door");

        // Submitted while only `mag-mar`'s own binary is in the pool: it waits, the place for
        // `square` on the workstation's device removed for a unit its member does not carry.
        let (code, said, answer) = submit(&files, &start);
        assert_eq!(code, Some(3), "{said}");
        assert!(said.contains("`squares` waits"), "{said}");
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        let mut removed = Vec::new();
        removals(&answer, &mut removed);
        assert!(
            removed.contains(&("square".into(), "workstation".into())),
            "{removed:?}"
        );

        // The program of one's own joins, saying it carries `square`; the job is placed and runs,
        // `square` on the laptop alone.
        let laptop_start = files.start("laptop", Some(&at));
        let mut laptop = Program::start(&laptop_start, true);
        laptop.says("joined the pool");
        results_are_right(&files, &start);
        let joined: Vec<serde_json::Value> = ledger(&files)
            .iter()
            .filter_map(|e| e.pointer("/change/join/member"))
            .filter(|m| m["name"] == "laptop")
            .cloned()
            .collect();
        assert!(!joined.is_empty());
        for member in &joined {
            let units = member["units"].as_array().unwrap();
            assert!(
                units
                    .iter()
                    .any(|u| u["name"] == "square" && u["version"] == 1),
                "{member}"
            );
        }
        square_ran_on(&files, "laptop");

        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    /// The second: the program of one's own as the coordinator, alone in the pool, runs `square`
    /// on its own device.
    pub fn a_coordinator_of_ones_own_runs_its_unit_on_its_own_device() {
        let files = Files::new("coordinator");
        let start = files.start("workstation", None);
        let mut workstation = Program::start(&start, true);
        workstation.says("serves the door");
        let (code, said, _) = submit(&files, &start);
        assert_eq!(code, Some(0), "{said}");
        results_are_right(&files, &start);
        square_ran_on(&files, "workstation");
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }
}
