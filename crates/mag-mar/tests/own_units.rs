//! A program of one's own over `mag-mar`'s library, carrying a unit `mag-mar` does not, in one
//! pool with `mag-mar`'s own binary: a job whose part uses that unit waits while no member
//! carries it, is placed when the program that does joins, its part on that program's member
//! alone, and runs to its results.
//!
//! The program is the example `own_units`, whose units this binary includes; this test runs
//! without libtest's harness, so that the binary is also that program (`programs::main`).

#[cfg(unix)]
#[path = "../examples/own_units.rs"]
mod own_units;
#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        own_units::units,
        &[
            (
                "a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it",
                test::a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it,
            ),
            (
                "a_coordinator_of_ones_own_runs_its_unit_on_its_own_device",
                test::a_coordinator_of_ones_own_runs_its_unit_on_its_own_device,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::path::Path;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::programs::{Files, HUNG, Program, door, graph, pool, results, submit};

    /// Items, each of so many elements.
    const ELEMENTS: usize = 8;
    const ITEMS: usize = 4;

    /// Each part in `record` removed from a candidate, or kept off a device before listing, for
    /// a unit the device's member does not carry: the part, and the device's member.
    fn removals(record: &serde_json::Value, found: &mut Vec<(String, String)>) {
        match record {
            serde_json::Value::Object(map) => {
                let removed = map.get("removed").into_iter();
                let kept_off = (map.get("kept_off").and_then(|k| k.as_object()))
                    .into_iter()
                    .flat_map(|jobs| jobs.values())
                    .filter_map(|reasons| reasons.as_array())
                    .flatten();
                for unit in removed.chain(kept_off).filter_map(|r| r.get("unit")) {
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

    /// Item `i`'s elements, small integers, no two items alike, exact in `f32`.
    fn items() -> Vec<Vec<f32>> {
        (0..ITEMS)
            .map(|i| {
                (0..ELEMENTS)
                    .map(|j| (((7 * i + 5 * j) % 11) as i64 - 5) as f32)
                    .collect()
            })
            .collect()
    }

    /// Each item's result: `split`, `square` and `sum`, in integers, exact in `f32`.
    fn expected() -> Vec<f32> {
        items()
            .iter()
            .map(|item| item.iter().map(|v| (*v as i64).pow(2)).sum::<i64>() as f32)
            .collect()
    }

    /// Submits `squares` at the door of `start`: as [`door`] answers.
    fn submit_squares(files: &Files, start: &Path) -> (Option<i32>, String, String) {
        let graph = graph(files, "squares", "square", ELEMENTS);
        submit(files, start, &graph, &items())
    }

    /// Waits for `squares` to be done and checks each result against the one worked out here,
    /// bit for bit.
    fn results_are_right(files: &Files, start: &Path) {
        let got = results(files, start, "squares", ITEMS);
        for (i, (got, want)) in got.iter().zip(expected()).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }
    }

    /// By the ledger: `square` ran on `member` alone, once an item, and each result was counted
    /// once. A step is said on the control channel, its item's result on another: the last steps
    /// can reach the ledger after the job is done, so they are waited for.
    fn square_ran_on(files: &Files, member: &str) {
        let limit = Instant::now() + HUNG;
        let (entries, steps) = loop {
            let entries = files.ledger();
            let steps: Vec<(String, u64)> = entries
                .iter()
                .filter_map(|e| e.pointer("/change/step"))
                .filter(|s| s["part"] == "square")
                .map(|s| {
                    (
                        s["device"]["member"].as_str().unwrap().into(),
                        s["item"].as_u64().unwrap(),
                    )
                })
                .collect();
            if steps.len() >= ITEMS || Instant::now() > limit {
                break (entries, steps);
            }
            thread::sleep(Duration::from_millis(20));
        };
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
        let files = Files::new("own-units", "member");
        let pool = pool(1 << 30);
        let start = files.start(&pool, "workstation", "127.0.0.1:0", None);
        let mut workstation = Program::start(&start, false, &[]);
        let line = workstation.says("answers at ");
        let at = line.rsplit("answers at ").next().unwrap().to_string();
        workstation.says("serves the door");

        // Submitted while only `mag-mar`'s own binary is in the pool: it waits, `square` kept off
        // the workstation's device for a unit its member does not carry.
        let (code, said, answer) = submit_squares(&files, &start);
        assert_eq!(code, Some(3), "{said}");
        assert!(said.contains("`squares` waits"), "{said}");
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        let mut removed = Vec::new();
        removals(&answer, &mut removed);
        assert!(
            removed.contains(&("square".into(), "workstation".into())),
            "{removed:?}"
        );
        let (_, status, _) = door(&start, &["status"]);
        assert!(status.contains("1 jobs"), "{status}");

        // The program of one's own joins, saying it carries `square`; the job is placed and runs,
        // `square` on the laptop alone.
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut laptop = Program::start(&laptop_start, true, &[]);
        laptop.says("joined the pool");
        results_are_right(&files, &start);
        let joined: Vec<serde_json::Value> = files
            .ledger()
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
        let files = Files::new("own-units", "coordinator");
        let start = files.start(&pool(1 << 30), "workstation", "127.0.0.1:0", None);
        let mut workstation = Program::start(&start, true, &[]);
        workstation.says("serves the door");
        let (code, said, _) = submit_squares(&files, &start);
        assert_eq!(code, Some(0), "{said}");
        results_are_right(&files, &start);
        square_ran_on(&files, "workstation");
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }
}
