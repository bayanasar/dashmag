//! Copies of a part that share a job's items (mag.md 8.8, rule 3): each copy's runner pulls
//! batches of the items from the coordinator, sized to its own step time, so that a faster copy
//! runs more of them; at the end an idle copy takes over what a slower one holds; a copy's member
//! gone past its grace leaves its items to the others; and a coordinator killed and started again
//! makes its queue again from the items without a result, the copies finishing what they hold and
//! pulling again once they join again. Each result is right bit for bit and counted once.
//!
//! The members are this test's binary as a program of one's own, carrying `slow`, a unit whose
//! steps take as long as its member's environment says, and which writes down each step it runs.
//! The test runs without libtest's harness, so that its binary is also that program
//! (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "copies_at_different_speeds_share_the_items_each_result_counted_once",
                test::copies_at_different_speeds_share_the_items_each_result_counted_once,
            ),
            (
                "an_idle_copy_takes_over_what_a_slower_copy_holds_at_the_end",
                test::an_idle_copy_takes_over_what_a_slower_copy_holds_at_the_end,
            ),
            (
                "a_copys_member_gone_past_its_grace_leaves_its_items_to_the_others",
                test::a_copys_member_gone_past_its_grace_leaves_its_items_to_the_others,
            ),
            (
                "a_coordinator_killed_while_a_copy_runs_makes_its_queue_again",
                test::a_coordinator_killed_while_a_copy_runs_makes_its_queue_again,
            ),
            (
                "a_services_copies_share_the_items_asked_of_it_each_answered_once",
                test::a_services_copies_share_the_items_asked_of_it_each_answered_once,
            ),
            (
                "a_copy_raised_on_its_device_runs_beside_the_first_each_result_counted_once",
                test::a_copy_raised_on_its_device_runs_beside_the_first_each_result_counted_once,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{Files, Program, door, free_address, path, pool, submit};

    /// The file each step of `slow` is written down in, a line each: its item's first element,
    /// and when the step began and ended, in seconds since the epoch.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";

    /// How long each step of `slow` takes on its member, beyond its arithmetic, in milliseconds.
    const STEP_MS: &str = "MAG_MAR_TEST_STEP_MS";

    /// The seconds a batch is sized to, as `mag-mar` sizes it: one batch of a copy is the most
    /// its work is left unbalanced by at the end.
    const BATCH_SECONDS: f64 = 2.0;

    const ELEMENTS: usize = 8;

    /// `slow`, version 1: each element squared, each step taking [`STEP_MS`] longer, and written
    /// down in the file [`STEPS`] names.
    struct Slow {
        steps: std::fs::File,
        wait: Duration,
    }

    impl Slow {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("slow", weights)?;
            let path = std::env::var_os(STEPS).expect("the file its steps are written in");
            let ms: u64 = std::env::var(STEP_MS)
                .expect("how long a step takes")
                .parse()
                .unwrap();
            let steps = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            Ok(Box::new(Slow {
                steps,
                wait: Duration::from_millis(ms),
            }))
        }
    }

    fn now() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    }

    impl Unit for Slow {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("slow", inputs)?;
            let began = now();
            thread::sleep(self.wait);
            let values: Vec<f32> = x
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            // One write of the whole line: copies on one device append to the same file.
            let line = format!("{} {began} {}\n", values[0], now());
            self.steps.write_all(line.as_bytes()).unwrap();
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
    fn items(n: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| (0..ELEMENTS).map(|j| (i + j) as f32).collect())
            .collect()
    }

    /// The graph of the job `job`: the input `numbers` into `slow`, replicable, whose output is
    /// the result. Written in the directory; its path.
    fn graph(files: &Files, job: &str) -> PathBuf {
        let bytes = ELEMENTS * 4;
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": job, "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": bytes, "keep": "site" }],
            "parts": [{
                "name": "slow",
                "unit": { "name": "slow", "version": 1 },
                "mark": "replicable",
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": [],
                "tolerance": "f32"
            }],
            "chains": [],
            "edges": [
                { "from": "numbers", "to": "slow", "dtype": "f32", "bytes": bytes },
                { "from": "slow", "dtype": "f32", "bytes": bytes }
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let file = files.dir.join(format!("{job}.json"));
        std::fs::write(&file, text).unwrap();
        file
    }

    /// A step `slow` ran: its item, and when it began and ended.
    #[derive(Clone, Copy, Debug)]
    struct Step {
        item: u64,
        began: f64,
        ended: f64,
    }

    /// The steps `slow` has run on `member`, in the order run. Read while the member writes,
    /// the file may end in part of a line: only the lines whole so far are taken.
    fn steps(files: &Files, member: &str) -> Vec<Step> {
        std::fs::read_to_string(files.dir.join(format!("steps-{member}")))
            .unwrap_or_default()
            .split_inclusive('\n')
            .filter_map(|l| l.strip_suffix('\n'))
            .map(|l| {
                let mut words = l.split(' ');
                let mut next = || words.next().unwrap().parse::<f64>().unwrap();
                Step {
                    item: next() as u64,
                    began: next(),
                    ended: next(),
                }
            })
            .collect()
    }

    /// The results of `job` the ledger counts, in the order counted: each item, and the member
    /// that sent it.
    fn counted(files: &Files, job: &str) -> Vec<(u64, String)> {
        files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/change/result"))
            .filter(|r| r["job"] == job)
            .map(|r| {
                (
                    r["item"].as_u64().unwrap(),
                    r["member"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    }

    /// `member`'s program, this binary carrying `slow` at `ms` a step.
    fn member(files: &Files, start: &Path, member: &str, ms: u64) -> Program {
        let steps = files.path(&format!("steps-{member}"));
        let ms = ms.to_string();
        Program::start(start, true, &[(STEPS, &steps), (STEP_MS, &ms)])
    }

    /// Waits for `job` to be done, writes its results out at the door of `start`, and checks
    /// each item's, of `n`, bit for bit; and that the ledger counts one result for each item.
    /// The members that sent the results counted, by item.
    fn done(files: &Files, start: &Path, job: &str, n: usize) -> BTreeMap<u64, String> {
        let dir = files.dir.join(format!("results-{job}"));
        let limit = Instant::now() + Duration::from_secs(90);
        loop {
            let (code, said, _) = door(start, &["result", job, &path(&dir)]);
            if code == Some(0) {
                break;
            }
            assert!(matches!(code, Some(4) | Some(5)), "{said}");
            assert!(Instant::now() < limit, "not done in time: {said}");
            thread::sleep(Duration::from_millis(20));
        }
        for (i, item) in items(n).iter().enumerate() {
            let file = std::fs::read(dir.join(format!("slow-{i}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let got: Vec<u32> = tensors
                .tensor("slow")
                .unwrap()
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|e| u32::from_le_bytes(*e))
                .collect();
            let want: Vec<u32> = item.iter().map(|v| (v * v).to_bits()).collect();
            assert_eq!(got, want, "item {i}");
        }
        let counted = counted(files, job);
        let by_item: BTreeMap<u64, String> = counted.iter().cloned().collect();
        assert_eq!(counted.len(), n, "{counted:?}");
        assert_eq!(
            by_item.keys().copied().collect::<Vec<_>>(),
            (0..n as u64).collect::<Vec<_>>()
        );
        by_item
    }

    /// From the first step of any copy to the end of the last step whose result was counted.
    fn took(files: &Files, by_item: &BTreeMap<u64, String>) -> f64 {
        let mut first = f64::MAX;
        let mut last: f64 = 0.0;
        for member in ["workstation", "laptop"] {
            for step in steps(files, member) {
                first = first.min(step.began);
                if by_item.get(&step.item).map(String::as_str) == Some(member) {
                    last = last.max(step.ended);
                }
            }
        }
        last - first
    }

    /// The workstation coordinating and the laptop joined, their `slow` at `workstation_ms` and
    /// `laptop_ms` a step, one copy on each.
    fn two_copies(
        files: &Files,
        workstation_ms: u64,
        laptop_ms: u64,
    ) -> (Program, Program, PathBuf) {
        let pool = pool(1 << 30);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = member(files, &start, "workstation", workstation_ms);
        workstation.says("serves the door");
        let mut laptop = member(files, &laptop_start, "laptop", laptop_ms);
        laptop.says("joined the pool");
        (workstation, laptop, start)
    }

    pub fn copies_at_different_speeds_share_the_items_each_result_counted_once() {
        let files = Files::new("copies", "speeds");
        // The laptop's copy three times as fast as the workstation's.
        let (slow_ms, fast_ms, n) = (120, 40, 60);
        let (mut workstation, mut laptop, start) = two_copies(&files, slow_ms, fast_ms);
        let job = graph(&files, "squares");
        let (code, said, answer) = submit(&files, &start, &job, &items(n));
        assert_eq!(code, Some(0), "{said}");
        // One copy on each member's device.
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        let copies = answer
            .pointer("/submitted/arrangement/places/0/copies")
            .and_then(|c| c.as_array())
            .unwrap_or_else(|| panic!("{answer:#}"));
        assert_eq!(copies.len(), 2, "{answer:#}");
        let by_item = done(&files, &start, "squares", n);
        // No copy ran an item twice: an item it finished, its result on the way, is named in
        // its next pull and so not given back to it. (The end-game gives a copy only items it
        // does not hold.)
        for member in ["workstation", "laptop"] {
            let mut ran: Vec<u64> = steps(&files, member).iter().map(|s| s.item).collect();
            let all = ran.len();
            ran.sort_unstable();
            ran.dedup();
            assert_eq!(
                ran.len(),
                all,
                "{member} ran an item twice: {:?}",
                steps(&files, member)
            );
        }

        // The faster copy ran more items, near its share of the two copies' summed speed, 3 in
        // 4; and each copy ran some.
        let fast = by_item.values().filter(|m| *m == "laptop").count();
        let share = fast as f64 / n as f64;
        assert!(
            (0.6..=0.9).contains(&share),
            "{fast} of {n}: {by_item:?}\n{:#?}\n{:#?}",
            workstation.all_said().to_vec(),
            laptop.all_said()
        );
        // Within the time the summed speed takes, and one batch more.
        let rate = 1e3 / slow_ms as f64 + 1e3 / fast_ms as f64;
        let bound = n as f64 / rate + BATCH_SECONDS;
        let took = took(&files, &by_item);
        println!("the faster copy ran {fast} of {n} items; {took:.2} s, bound {bound:.2} s");
        assert!(took <= bound, "took {took} s, bound {bound} s");
        // The workstation gave each copy batches, more than one each.
        let said = workstation.all_said();
        for device in ["workstation/0", "laptop/0"] {
            let gifts = said
                .iter()
                .filter(|l| l.contains(&format!("gives `slow` of `squares` on {device}")))
                .count();
            assert!(gifts > 1, "{device}: {gifts}");
        }
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn an_idle_copy_takes_over_what_a_slower_copy_holds_at_the_end() {
        let files = Files::new("copies", "end");
        // The workstation's copy holds two items from its start, each 1.5 s of steps; the
        // laptop's runs the rest at 20 ms a step, and then those two.
        let (slow_ms, fast_ms, n) = (1500, 20, 40);
        let (mut workstation, mut laptop, start) = two_copies(&files, slow_ms, fast_ms);
        let job = graph(&files, "tail");
        let (code, said, _) = submit(&files, &start, &job, &items(n));
        assert_eq!(code, Some(0), "{said}");
        let by_item = done(&files, &start, "tail", n);
        // Within the time the summed speed takes and less than one step of the slower copy: the
        // two steps it holds are not waited for.
        let rate = 1e3 / slow_ms as f64 + 1e3 / fast_ms as f64;
        let bound = n as f64 / rate + slow_ms as f64 / 1e3;
        let took = took(&files, &by_item);
        println!("{took:.2} s, bound {bound:.2} s");
        assert!(took <= bound, "took {took} s, bound {bound} s: {by_item:?}");
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_copys_member_gone_past_its_grace_leaves_its_items_to_the_others() {
        let files = Files::new("copies", "gone");
        let mut pool = pool(1 << 30);
        // Each member's grace (`give_back_seconds`) at 1 s, so that the other copy takes over
        // soon after the kill.
        for member in &mut pool.members {
            member.give_back_seconds = 1.0;
        }
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        // The workstation alone takes longer than the grace for what is left.
        let (slow_ms, fast_ms, n) = (150, 50, 60);
        let mut workstation = member(&files, &start, "workstation", slow_ms);
        workstation.says("serves the door");
        let mut laptop = member(&files, &laptop_start, "laptop", fast_ms);
        laptop.says("joined the pool");
        let job = graph(&files, "gone");
        let (code, said, _) = submit(&files, &start, &job, &items(n));
        assert_eq!(code, Some(0), "{said}");
        // Killed mid-batch: once it has run a few steps.
        let limit = Instant::now() + Duration::from_secs(60);
        while steps(&files, "laptop").len() < 5 {
            assert!(Instant::now() < limit, "{:#?}", laptop.all_said());
            thread::sleep(Duration::from_millis(5));
        }
        laptop.kill();
        let ran = steps(&files, "laptop").len();
        workstation.says("`laptop` did not join again within its grace");
        let by_item = done(&files, &start, "gone", n);
        // The laptop's items that it ran and whose results it did not send before it was killed,
        // and those it held and did not run, the workstation ran.
        let laptops = by_item.values().filter(|m| *m == "laptop").count();
        assert!(laptops <= ran, "{laptops} counted, {ran} run");
        assert!(by_item.len() - laptops >= n - ran);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_copy_raised_on_its_device_runs_beside_the_first_each_result_counted_once() {
        let files = Files::new("copies", "raised");
        // The workstation's device holds no part: the laptop's copy runs alone on its device,
        // measured there, and is raised to two at a tick (J11).
        let pool = pool(1 << 10);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        // At 20 ms a step, alone, longer than a tick: the raise comes before the end.
        let (ms, n) = (20, 1000);
        let mut laptop = member(&files, &laptop_start, "laptop", ms);
        laptop.says("joined the pool");
        let job = graph(&files, "raised");
        let (code, said, _) = submit(&files, &start, &job, &items(n));
        assert_eq!(code, Some(0), "{said}");
        workstation.says("on its timer: a count of a running job's copies on a device raised");
        laptop.says("runs copy 1 of `slow` of the job `raised` on laptop/0");
        done(&files, &start, "raised", n);
        // The second copy's steps are written as its, and its batches given to it.
        let ledger = files.ledger();
        let copies: Vec<u64> = (ledger.iter())
            .filter_map(|e| e.pointer("/change/step"))
            .map(|s| s.get("copy").map_or(0, |c| c.as_u64().unwrap()))
            .collect();
        assert!(copies.contains(&0) && copies.contains(&1), "{copies:?}");
        assert!(
            (workstation.all_said().iter())
                .any(|l| l.contains("gives `slow` of `raised` on laptop/0 (copy 1)")),
            "{:#?}",
            workstation.said
        );
        // The two ran at once: a step began before the one before it ended.
        let mut ran = steps(&files, "laptop");
        ran.sort_by(|a, b| a.began.total_cmp(&b.began));
        assert!(
            ran.windows(2).any(|w| w[1].began < w[0].ended),
            "no two steps at once"
        );
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_coordinator_killed_while_a_copy_runs_makes_its_queue_again() {
        let files = Files::new("copies", "restart");
        // The workstation's device holds no part: the laptop's copy is the only one, and the kill
        // does not touch it.
        let pool = pool(1 << 10);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        // At 250 ms a step a batch is at most 8 items, fewer than an outbox holds (16) before its
        // runner waits: the copy runs its whole batch while the coordinator is down.
        let n = 24;
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        let mut laptop = member(&files, &laptop_start, "laptop", 250);
        laptop.says("joined the pool");
        let job = graph(&files, "again");
        let (code, said, _) = submit(&files, &start, &job, &items(n));
        assert_eq!(code, Some(0), "{said}");

        // Killed once a few results are counted.
        let limit = Instant::now() + Duration::from_secs(60);
        while counted(&files, "again").len() < 3 {
            assert!(Instant::now() < limit, "{:#?}", laptop.all_said());
            thread::sleep(Duration::from_millis(5));
        }
        workstation.kill();
        let at_kill = steps(&files, "laptop").len();
        assert!(at_kill < n, "every step ran before the kill");
        // The copy finishes the batch it holds while the coordinator is down, and then waits,
        // holding nothing: its pull for the next batch is made on no channel.
        let limit = Instant::now() + Duration::from_secs(10);
        while steps(&files, "laptop").len() <= at_kill {
            assert!(
                Instant::now() < limit,
                "the copy stopped with the coordinator"
            );
            thread::sleep(Duration::from_millis(5));
        }
        let mut ran = steps(&files, "laptop").len();
        loop {
            thread::sleep(Duration::from_millis(500));
            let now = steps(&files, "laptop").len();
            if now == ran {
                break;
            }
            ran = now;
            assert!(Instant::now() < limit, "the copy does not stop");
        }
        assert!(ran < n, "every step ran while the coordinator was down");

        // Started again on its ledger, at its address: the laptop joins again, its copy pulls
        // again, and the job runs to its end, each item's result counted once across both.
        let mut again = Program::start(&start, false, &[]);
        again.says("serves the door");
        done(&files, &start, "again", n);
        again.says("gives `slow` of `again` on laptop/0");
        // The same runner pulled again, unless the laptop heard nothing for half its grace
        // first: then it stopped its copy at its step boundary, and began it again once it
        // joined again.
        let said = laptop.all_said();
        let started = said
            .iter()
            .filter(|l| l.contains("runs copy 0 of `slow` of the job `again`"))
            .count();
        let cut = said
            .iter()
            .filter(|l| l.contains("has heard nothing from the coordinator"))
            .count();
        assert!(cut <= 1, "{said:#?}");
        assert_eq!(started, 1 + cut, "{said:#?}");
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(again.terminate().success(), "{:#?}", again.said);
    }

    /// Item `i`'s result, `slow` of it, as `door answer` writes it in `directory`, asked again
    /// while it is not in: its elements' bits.
    fn answered(start: &Path, job: &str, item: u64, directory: &Path) -> Vec<u32> {
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            let (code, said, _) =
                door(start, &["answer", job, &item.to_string(), &path(directory)]);
            if code == Some(0) {
                break;
            }
            assert!(said.contains("not answered yet"), "{said}");
            assert!(
                Instant::now() < limit,
                "item {item} not answered in time: {said}"
            );
            thread::sleep(Duration::from_millis(20));
        }
        let file = std::fs::read(directory.join(format!("slow-{item}.safetensors"))).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
        tensors
            .tensor("slow")
            .unwrap()
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|e| u32::from_le_bytes(*e))
            .collect()
    }

    pub fn a_services_copies_share_the_items_asked_of_it_each_answered_once() {
        let files = Files::new("copies", "service");
        let (mut workstation, mut laptop, start) = two_copies(&files, 40, 40);
        let job = graph(&files, "served");
        // A service, handed no items: its copies placed, pulling, given nothing yet.
        let (code, said, _) = door(&start, &["submit", &path(&job), "--service"]);
        assert_eq!(code, Some(0), "{said}");
        // Five asks of four items each, all asked before any is answered: the copies' pulls
        // held for want of items are answered as they come.
        let n = 20;
        let all = items(n);
        for (k, asked) in all.chunks(4).enumerate() {
            let key = format!("k{k}");
            let mut args = vec![
                "ask".to_string(),
                "served".into(),
                "--key".into(),
                key.clone(),
            ];
            for (j, values) in asked.iter().enumerate() {
                let file = files.f32_file(&format!("{key}-{j}"), "item", values);
                args.extend(["--item".into(), "numbers".into(), path(&file)]);
            }
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let (code, said, answer) = door(&start, &args);
            assert_eq!(code, Some(0), "{said}");
            let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
            assert_eq!(answer["asked"]["first"], 4 * k as u64, "{answer:#}");
            assert_eq!(answer["asked"]["count"], 4, "{answer:#}");
        }
        // Each item's result, bit for bit, counted once, and run once by one copy or the other.
        for (i, item) in all.iter().enumerate() {
            let dir = files.dir.join(format!("answer-{i}"));
            let got = answered(&start, "served", i as u64, &dir);
            let want: Vec<u32> = item.iter().map(|v| (v * v).to_bits()).collect();
            assert_eq!(got, want, "item {i}");
        }
        let counted = counted(&files, "served");
        let mut items_counted: Vec<u64> = counted.iter().map(|(item, _)| *item).collect();
        items_counted.sort_unstable();
        assert_eq!(
            items_counted,
            (0..n as u64).collect::<Vec<_>>(),
            "{counted:?}"
        );
        for member in ["workstation", "laptop"] {
            let mut ran: Vec<u64> = steps(&files, member).iter().map(|s| s.item).collect();
            let all = ran.len();
            ran.sort_unstable();
            ran.dedup();
            assert_eq!(ran.len(), all, "{member} ran an item twice");
        }
        // A service is not done when all it was asked is answered: it runs until it is ended.
        let status = door(&start, &["status"]);
        assert!(!status.1.contains("`served` done"), "{}", status.1);
        assert_eq!(door(&start, &["end", "served"]).0, Some(0));
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }
}
