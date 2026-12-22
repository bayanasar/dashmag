//! A coordinator killed while a member's parts run, and started again on its ledger at its
//! address (mag.md 8.8, rule 6; M-1's restart): the parts running are not interrupted, no result
//! is lost or counted twice, the door answers no one while it is down, and a job that was waiting
//! still waits, its time waited kept.
//!
//! A program that is started again has lost what its runners held: a member's, killed while its
//! parts run and started again within its grace, or the coordinator's own, whose part takes what
//! another member's part makes. Either way the job's runners begin again, on every member, under
//! a new arrangement number, no part moving, and the job ends, each result counted once.
//!
//! The member is this test's binary as a program of one's own, carrying `slow`, a unit whose
//! steps the test holds, so that a program is killed among them however late the test comes to
//! it, and which writes down each step it runs. The test runs without libtest's harness, so that
//! its binary is also that program (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_coordinator_killed_while_parts_run_takes_them_up_where_they_are",
                test::a_coordinator_killed_while_parts_run_takes_them_up_where_they_are,
            ),
            (
                "a_members_program_killed_while_its_parts_run_and_started_again_ends_its_job",
                test::a_members_program_killed_while_its_parts_run_and_started_again_ends_its_job,
            ),
            (
                "a_coordinator_killed_while_its_own_part_takes_from_another_member_ends_its_job",
                test::a_coordinator_killed_while_its_own_part_takes_from_another_member_ends_its_job,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::io::Write;
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{
        Files, HUNG, Program, TURNS, door, free_address, graph, patient, pool, results, step_ends,
        submit,
    };

    /// The graph of the job `job`, as [`graph`] makes it of `slow`, each of `split`, `slow` and
    /// `sum` pinned to the member `on` names for it, in that order. Written in the directory; its
    /// path.
    fn pinned(files: &Files, job: &str, on: [&str; 3]) -> std::path::PathBuf {
        let path = graph(files, job, "slow", ELEMENTS);
        let mut graph: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for (part, member) in graph["parts"].as_array_mut().unwrap().iter_mut().zip(on) {
            part["pin"] = serde_json::json!({ "member": member });
        }
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }

    /// The file each step of `slow` is written down in, a line each: its item's first element.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";

    const ELEMENTS: usize = 8;
    const ITEMS: usize = 40;

    /// The steps of `slow` a program is let end before it is killed, or its coordinator is.
    const LET: usize = 10;

    /// `slow`, version 1: `square`'s arithmetic, each step held at its end as the test says
    /// ([`TURNS`]), and written down in the file [`STEPS`] names.
    struct Slow {
        steps: std::fs::File,
    }

    impl Slow {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("slow", weights)?;
            let path = std::env::var_os(STEPS).expect("the file its steps are written in");
            let steps = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            Ok(Box::new(Slow { steps }))
        }
    }

    impl Unit for Slow {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("slow", inputs)?;
            step_ends();
            let values: Vec<f32> = x
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            writeln!(self.steps, "{}", values[0]).unwrap();
            Ok(vec![Value::Host(HostTensor {
                dtype: x.dtype,
                shape: x.shape.clone(),
                bytes: values.iter().flat_map(|v| (v * v).to_le_bytes()).collect(),
            })])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, and `slow`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("slow", 1, Slow::make);
        units
    }

    /// Item `i`: `i` and the numbers after it, so that its first element names it.
    fn items() -> Vec<Vec<f32>> {
        (0..ITEMS)
            .map(|i| (0..ELEMENTS).map(|j| (i + j) as f32).collect())
            .collect()
    }

    /// The steps `slow` has run, by their items, in the order run.
    fn steps(files: &Files) -> Vec<u64> {
        std::fs::read_to_string(files.dir.join("steps"))
            .unwrap_or_default()
            .lines()
            .map(|l| l.parse::<f32>().unwrap() as u64)
            .collect()
    }

    /// The items of `job` whose results the ledger counts, in the order counted.
    fn counted(files: &Files, job: &str) -> Vec<u64> {
        files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/change/result"))
            .filter(|r| r["job"] == job)
            .map(|r| r["item"].as_u64().unwrap())
            .collect()
    }

    /// The door's status at `start`, as JSON.
    fn status(start: &std::path::Path) -> serde_json::Value {
        let (code, said, answer) = door(start, &["status"]);
        assert_eq!(code, Some(0), "{said}");
        serde_json::from_str(&answer).unwrap()
    }

    /// The job `job` as the status holds it.
    fn held<'a>(status: &'a serde_json::Value, job: &str) -> &'a serde_json::Value {
        status
            .pointer("/status/pool/jobs")
            .and_then(|j| j.as_array())
            .unwrap_or_else(|| panic!("{status:#}"))
            .iter()
            .find(|h| h["arrangement"]["job"] == job)
            .unwrap_or_else(|| panic!("no `{job}` in {status:#}"))
    }

    pub fn a_coordinator_killed_while_parts_run_takes_them_up_where_they_are() {
        let files = Files::new("restart", "mid-run");
        // The workstation's device holds no part, so that every part runs on the laptop, whose
        // runners the kill does not touch.
        let pool = patient(pool(1 << 10));
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        files.let_end("laptop", LET);
        let mut laptop = member(&files, &laptop_start, "laptop");
        laptop.says("joined the pool");

        // A job no member can run, `cube` being no one's unit: it waits.
        let cubes = graph(&files, "cubes", "cube", ELEMENTS);
        let (code, said, _) = submit(&files, &start, &cubes, &items()[..1]);
        assert_eq!(code, Some(3), "{said}");
        // The job that runs, its parts on the laptop.
        let slows = graph(&files, "slows", "slow", ELEMENTS);
        let (code, said, _) = submit(&files, &start, &slows, &items());
        assert_eq!(code, Some(0), "{said}");

        // Killed once a few results are counted, the laptop among its steps, held there, and
        // holding every item it is to run while no one gives it any.
        counted_to(&files, "slows", LET / 2, &mut laptop);
        laptop.says_times("fetched sha256:", ITEMS);
        let before = status(&start);
        // When it began to wait, by the pool's clock.
        let since = |status: &serde_json::Value| {
            let waited = held(status, "cubes")["waited_seconds"].as_f64().unwrap();
            status.pointer("/status/pool/at").unwrap().as_f64().unwrap() - waited
        };
        let began = since(&before);
        workstation.kill();

        // While it is down the door answers no one, and the laptop's parts run on.
        let (code, said, _) = door(&start, &["status"]);
        assert_eq!(code, Some(5), "{said}");
        let (code, said, _) = submit(&files, &start, &cubes, &items()[..1]);
        assert_eq!(code, Some(5), "{said}");
        files.let_end("laptop", LET);
        let limit = Instant::now() + HUNG;
        while steps(&files).len() < 2 * LET {
            assert!(
                Instant::now() < limit,
                "the laptop's parts stopped with the coordinator: {:?}",
                steps(&files)
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Started again on its ledger, at its address: the laptop joins again, among its steps
        // still, and the job runs to its end.
        let placed = "is told what is placed on it: 1 jobs";
        let told = (laptop.all_said().iter())
            .filter(|l| l.contains(placed))
            .count();
        let mut again = Program::start(&start, false, &[]);
        again.says("serves the door");
        again.says("`laptop` joined again with 1 devices, at trust owner: 1 held already");
        laptop.says_times(placed, told + 1);
        files.let_all_end("laptop");
        let results = results(&files, &start, "slows", ITEMS);
        for (i, (got, item)) in results.iter().zip(items()).enumerate() {
            let want: f32 = item.iter().map(|v| v * v).sum();
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }

        // Each item's result counted once across both coordinators, and each item's step run
        // once: no part was started again, nor any step run twice.
        let mut counted = counted(&files, "slows");
        counted.sort_unstable();
        assert_eq!(counted, (0..ITEMS as u64).collect::<Vec<_>>());
        let mut ran = steps(&files);
        ran.sort_unstable();
        assert_eq!(ran, (0..ITEMS as u64).collect::<Vec<_>>());
        // Each step in the ledger once, those run while the coordinator was down among them. A
        // step is said on the control channel, its item's result on another: the last step can
        // reach the ledger after the job is done, so it is waited for.
        let recorded = || {
            let mut recorded: Vec<u64> = files
                .ledger()
                .iter()
                .filter_map(|e| e.pointer("/change/step"))
                .filter(|s| s["job"] == "slows" && s["part"] == "slow")
                .map(|s| s["item"].as_u64().unwrap())
                .collect();
            recorded.sort_unstable();
            recorded
        };
        let limit = Instant::now() + HUNG;
        while recorded().len() < ITEMS && Instant::now() < limit {
            thread::sleep(Duration::from_millis(10));
        }
        let recorded = recorded();
        assert_eq!(
            recorded,
            (0..ITEMS as u64).collect::<Vec<_>>(),
            "steps in the ledger"
        );
        assert!(
            !laptop
                .all_said()
                .iter()
                .any(|l| l.contains("stopped its parts")),
            "{:#?}",
            laptop.said
        );
        // The laptop joined again saying its runners, live, as the ledger places them: nothing
        // of it differs, and nothing is written for it.
        let differs: Vec<_> = files
            .ledger()
            .into_iter()
            .filter(|e| e.pointer("/change/differs").is_some())
            .collect();
        assert!(differs.is_empty(), "{differs:#?}");
        // It joined first stating the rate of the probe it timed before its join. The job's
        // items it fetched since are far short of the probe's 8 MB, so the probe's rate stands:
        // no report, and its join again, which probes no more, states it, the laptop as the pool
        // holds it, and writes no join.
        let rates: Vec<Option<f64>> = files
            .ledger()
            .iter()
            .filter_map(|e| {
                e.pointer("/change/join/member")
                    .or_else(|| e.pointer("/change/report/member"))
            })
            .filter(|m| m["name"] == "laptop")
            .map(|m| m.get("fetch_bytes_per_second").map(|r| r.as_f64().unwrap()))
            .collect();
        assert!(
            rates.first().copied().flatten().is_some_and(|r| r > 0.0),
            "{rates:?}"
        );
        assert!(rates.iter().all(|r| *r == rates[0]), "{rates:?}");

        // The job that waited waits still, since when it did: the time the coordinator was down
        // is waited too.
        let after = status(&start);
        let cubes_now = held(&after, "cubes");
        assert!(
            cubes_now["arrangement"]["places"]
                .as_array()
                .unwrap()
                .iter()
                .all(|p| p == "waiting"),
            "{cubes_now:#}"
        );
        assert!(
            (since(&after) - began).abs() < 0.001,
            "waiting since {began} before, since {} after",
            since(&after)
        );

        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(again.terminate().success(), "{:#?}", again.said);
    }

    /// The results of `job` once it is done, each item's against what `slow` and `sum` make of
    /// it, bit for bit; and each item's result counted once in the ledger.
    fn each_result_once(files: &Files, start: &std::path::Path, job: &str) {
        let results = results(files, start, job, ITEMS);
        for (i, (got, item)) in results.iter().zip(items()).enumerate() {
            let want: f32 = item.iter().map(|v| v * v).sum();
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }
        let mut counted = counted(files, job);
        counted.sort_unstable();
        assert_eq!(counted, (0..ITEMS as u64).collect::<Vec<_>>());
    }

    /// The jobs whose runners the ledger's entries of `member`'s runs against it began again.
    fn began(files: &Files, member: &str) -> Vec<String> {
        files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/record/event/differs"))
            .filter(|d| d["member"] == member)
            .flat_map(|d| d["began"].as_array().unwrap().clone())
            .map(|j| j.as_str().unwrap().to_string())
            .collect()
    }

    /// `member`'s program, this binary carrying `slow`, its steps held as the test says.
    fn member(files: &Files, start: &std::path::Path, member: &str) -> Program {
        let (steps, turns) = (files.path("steps"), files.turns(member));
        Program::start(start, true, &[(STEPS, &steps), (TURNS, &turns)])
    }

    /// Waits until the ledger counts `n` results of `job`.
    fn counted_to(files: &Files, job: &str, n: usize, who: &mut Program) {
        let limit = Instant::now() + HUNG;
        while counted(files, job).len() < n {
            assert!(Instant::now() < limit, "no results: {:#?}", who.all_said());
            thread::sleep(Duration::from_millis(10));
        }
    }

    pub fn a_members_program_killed_while_its_parts_run_and_started_again_ends_its_job() {
        let files = Files::new("restart", "member-again");
        // `split` on the workstation, which coordinates; `slow` and `sum` on the laptop, so that
        // the laptop's runner takes an edge from another member's part.
        let pool = patient(pool(1 << 30));
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        files.let_end("laptop", LET);
        let mut laptop = member(&files, &laptop_start, "laptop");
        laptop.says("joined the pool");
        let graph = pinned(&files, "member", ["workstation", "laptop", "laptop"]);
        let (code, said, _) = submit(&files, &start, &graph, &items());
        assert_eq!(code, Some(0), "{said}");

        // Killed among its steps, held there, a few results counted, and started again at once,
        // within its grace: its device is held still, and nothing of its runners is. The new
        // program states the rate of its own probe, which the pool does not hold: written as its
        // report, its device held already.
        counted_to(&files, "member", LET / 2, &mut laptop);
        laptop.kill();
        let mut again = member(&files, &laptop_start, "laptop");
        again.says("timed a probe");
        again.says("joined the pool");
        workstation.says(
            "`laptop` joined again with 1 devices, at trust owner: 1 held already, 0 joined, 0 \
             left, its report written",
        );
        workstation.says("`laptop` runs nothing of `member`");

        // The job's runners began again, on both members, and it ends.
        files.let_all_end("laptop");
        each_result_once(&files, &start, "member");
        assert_eq!(began(&files, "laptop"), ["member"]);
        again.says("runs `slow`, `sum` of the job `member`");
        assert!(again.terminate().success(), "{:#?}", again.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_coordinator_killed_while_its_own_part_takes_from_another_member_ends_its_job() {
        let files = Files::new("restart", "own-part");
        // `split` on the laptop; `slow` and `sum` on the workstation, which coordinates.
        let pool = patient(pool(1 << 30));
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        files.let_end("workstation", LET);
        let mut workstation = member(&files, &start, "workstation");
        workstation.says("serves the door");
        let mut laptop = Program::start(&laptop_start, false, &[]);
        laptop.says("joined the pool");
        let graph = pinned(&files, "own", ["laptop", "workstation", "workstation"]);
        let (code, said, _) = submit(&files, &start, &graph, &items());
        assert_eq!(code, Some(0), "{said}");

        // Killed among its own steps, held there, a few results counted, and started again on
        // its ledger at its address: its own runners are all new.
        counted_to(&files, "own", LET / 2, &mut workstation);
        workstation.kill();
        let mut again = member(&files, &start, "workstation");
        again.says("serves the door");
        again.says("`workstation` runs nothing of `own`");
        files.let_all_end("workstation");

        // The job's runners began again, the laptop's too, and it ends.
        each_result_once(&files, &start, "own");
        assert_eq!(began(&files, "workstation"), ["own"]);
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(again.terminate().success(), "{:#?}", again.said);
    }
}
