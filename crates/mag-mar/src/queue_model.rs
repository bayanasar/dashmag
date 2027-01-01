//! Holds the queue to its Lean model (`verif/Spec/Queue.lean`), which the proofs in `verif/` are
//! about: both are given the same events, and after each the whole of their state is the same, and
//! so is what each copy is told.
//!
//! The model writes a line for each event, `event => state`. `queue_model.txt` keeps such lines,
//! which every run of the tests reads; the ignored test asks the model itself, of events drawn
//! anew.

use std::collections::BTreeSet;
use std::io::Write as _;
use std::process::{Command, Stdio};

use super::{CopyAt, DeviceId, On, Queue};

/// What the coordinator does with the queue, as `Spec.Event`.
#[derive(Clone, Debug)]
enum Event {
    Arrange {
        copies: Vec<CopyAt>,
        items: Vec<u64>,
        interactive: Vec<u64>,
        one: bool,
        each: Option<usize>,
    },
    Cap(Option<usize>),
    Pull {
        copy: CopyAt,
        on: On,
        names: Vec<u64>,
        pace: Option<u64>,
    },
    Add(Vec<u64>, bool),
    Result(u64),
    Again(u64),
    AnswerHeld(Vec<(CopyAt, u64)>),
}

fn copy(member: u64, index: u32, number: u32) -> CopyAt {
    let member = format!("m{member}");
    (DeviceId { member, index }, number)
}

/// The step time in seconds of which `pace` fit in a batch. A step of no seconds has no such
/// number: the queue takes the greatest there is.
fn step(pace: u64) -> f64 {
    let step = match pace {
        u64::MAX => 0.0,
        0 => 2.0 * super::BATCH_SECONDS,
        n => super::BATCH_SECONDS / n as f64,
    };
    // The paces drawn are powers of two, so that this is exact.
    if step > 0.0 {
        assert_eq!((super::BATCH_SECONDS / step).floor() as u64, pace);
    }
    step
}

/// What the event does to the queue, and what the copies are told.
fn run(queue: &mut Option<Queue>, event: &Event) -> Vec<(CopyAt, On, Vec<u64>)> {
    if let Event::Arrange {
        copies,
        items,
        interactive,
        one,
        each,
    } = event
    {
        // As the coordinator makes it (`Keeper::set_placed`).
        let mut now = Queue::new(copies.clone(), items.iter().copied());
        now.add(interactive.iter().copied(), true);
        if let Some(before) = queue.as_ref() {
            now = now.carrying(before);
        }
        if *one {
            now = now.one_at_a_time();
        }
        *queue = Some(now.at_most_each(*each));
        return Vec::new();
    }
    let queue = queue.as_mut().expect("arranged first");
    match event {
        Event::Arrange { .. } => unreachable!("above"),
        Event::Cap(cap) => queue.cap(*cap),
        Event::Pull {
            copy,
            on,
            names,
            pace,
        } => {
            let names: BTreeSet<u64> = names.iter().copied().collect();
            let given = queue.pull(copy, *on, &names, pace.map(step));
            return given
                .map(|items| (copy.clone(), *on, items))
                .into_iter()
                .collect();
        }
        Event::Add(items, interactive) => queue.add(items.iter().copied(), *interactive),
        Event::Result(item) => queue.result(*item),
        Event::Again(item) => queue.again(*item),
        Event::AnswerHeld(paces) => {
            return queue.answer_held(|copy| {
                let of = paces.iter().find(|(c, _)| c == copy);
                of.map(|&(_, pace)| step(pace))
            });
        }
    }
    Vec::new()
}

/// The lines' words, as `verif/Tools/Model.lean` reads and writes them.
mod words {
    use super::{CopyAt, Event, On, Queue};

    fn list<T>(items: impl IntoIterator<Item = T>, by: &str, word: impl Fn(T) -> String) -> String {
        let words: Vec<String> = items.into_iter().map(word).collect();
        match words.is_empty() {
            true => "-".into(),
            false => words.join(by),
        }
    }

    fn items<'a>(items: impl IntoIterator<Item = &'a u64>) -> String {
        list(items, ",", u64::to_string)
    }

    fn opt<T: ToString>(n: Option<T>) -> String {
        n.map_or("-".into(), |n| n.to_string())
    }

    fn copy((device, number): &CopyAt) -> String {
        format!("{}.{}.{number}", &device.member[1..], device.index)
    }

    pub(super) fn event(event: &Event) -> String {
        match event {
            Event::Arrange {
                copies,
                items: all,
                interactive,
                one,
                each,
            } => format!(
                "arrange {} {} {} {} {}",
                list(copies, ",", copy),
                items(all),
                items(interactive),
                u8::from(*one),
                opt(*each)
            ),
            Event::Cap(cap) => format!("cap {}", opt(*cap)),
            Event::Pull {
                copy: of,
                on,
                names,
                pace,
            } => format!(
                "pull {} {} {} {}",
                copy(of),
                opt(*on),
                items(names),
                opt(*pace)
            ),
            Event::Add(new, interactive) => {
                format!("add {} {}", items(new), u8::from(*interactive))
            }
            Event::Result(item) => format!("result {item}"),
            Event::Again(item) => format!("again {item}"),
            Event::AnswerHeld(paces) => format!(
                "answer {}",
                list(paces, ",", |(of, pace)| format!("{}={pace}", copy(of)))
            ),
        }
    }

    pub(super) fn state(queue: &Queue, told: &[(CopyAt, On, Vec<u64>)]) -> String {
        [
            list(told, ";", |(of, on, given)| {
                format!("{}@{}:{}", copy(of), opt(*on), items(given))
            }),
            items(&queue.free),
            items(&queue.urgent),
            list(&queue.out, ";", |(item, out)| {
                format!("{item}:{}:{}", out.first, list(&out.holders, ",", copy))
            }),
            list(&queue.held, ";", |(of, on)| {
                format!("{}@{}", copy(of), opt(*on))
            }),
            queue.gifts.to_string(),
        ]
        .join(" | ")
    }

    fn read<T: std::str::FromStr>(word: &str) -> T {
        word.parse()
            .unwrap_or_else(|_| panic!("not a number: {word}"))
    }

    fn read_opt<T: std::str::FromStr>(word: &str) -> Option<T> {
        (word != "-").then(|| read(word))
    }

    fn read_list<T>(word: &str, one: impl Fn(&str) -> T) -> Vec<T> {
        match word {
            "-" => Vec::new(),
            words => words.split(',').map(one).collect(),
        }
    }

    fn read_copy(word: &str) -> CopyAt {
        let parts: Vec<&str> = word.split('.').collect();
        super::copy(read(parts[0]), read(parts[1]), read(parts[2]))
    }

    pub(super) fn read_event(line: &str) -> Event {
        let words: Vec<&str> = line.split(' ').collect();
        match words[..] {
            ["arrange", copies, items, interactive, one, each] => Event::Arrange {
                copies: read_list(copies, read_copy),
                items: read_list(items, read),
                interactive: read_list(interactive, read),
                one: one == "1",
                each: read_opt(each),
            },
            ["cap", cap] => Event::Cap(read_opt(cap)),
            ["pull", copy, on, names, pace] => Event::Pull {
                copy: read_copy(copy),
                on: read_opt(on),
                names: read_list(names, read),
                pace: read_opt(pace),
            },
            ["add", items, interactive] => Event::Add(read_list(items, read), interactive == "1"),
            ["result", item] => Event::Result(read(item)),
            ["again", item] => Event::Again(read(item)),
            ["answer", paces] => Event::AnswerHeld(read_list(paces, |word| {
                let (copy, pace) = word.split_once('=').expect("a copy's pace");
                (read_copy(copy), read(pace))
            })),
            _ => panic!("not an event: {line}"),
        }
    }
}

/// Runs the events of the model's `lines`, each held to what the model made of it, and says how
/// many there were.
fn held_to(lines: &str) -> usize {
    let mut queue = None;
    let mut events = 0;
    let mut since = Vec::new();
    for line in lines.lines() {
        if line == "begin" {
            queue = None;
            since.clear();
            continue;
        }
        let (event, model) = line.split_once(" => ").expect("an event and its state");
        since.push(event);
        let told = run(&mut queue, &words::read_event(event));
        let rust = words::state(queue.as_ref().expect("arranged first"), &told);
        assert_eq!(
            rust, model,
            "the queue, and then the model, after {since:#?}"
        );
        events += 1;
    }
    events
}

#[test]
fn the_queue_answers_as_its_model_did() {
    let events = held_to(include_str!("queue_model.txt"));
    assert!(events > 1000, "{events} events kept");
}

/// SplitMix64.
struct Draws(u64);

impl Draws {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn some_of<T: Clone>(&mut self, all: &[T]) -> Vec<T> {
        let odds = 1 + self.below(4);
        let keep = all.iter().filter(|_| self.below(4) < odds);
        keep.cloned().collect()
    }

    fn limit(&mut self, most: u64) -> Option<usize> {
        (!self.one_in(3)).then(|| self.below(most) as usize)
    }

    fn pace(&mut self) -> u64 {
        [0, 1, 2, 4, 8, u64::MAX][self.below(6) as usize]
    }

    /// An arrangement of some of eight copies, two of a device's and two devices of a member's
    /// among them, over the items `left`.
    fn arrange(&mut self, left: &[u64]) -> Event {
        let all: Vec<CopyAt> = (0..8)
            .map(|c| copy(c / 4, (c / 2 % 2) as u32, (c % 2) as u32))
            .collect();
        let mut copies = self.some_of(&all);
        if copies.is_empty() {
            copies.push(all[self.below(8) as usize].clone());
        }
        Event::Arrange {
            copies,
            items: left.to_vec(),
            interactive: if self.one_in(2) {
                self.some_of(left)
            } else {
                Vec::new()
            },
            one: self.one_in(2),
            each: self.limit(4),
        }
    }

    /// An event the coordinator may bring to `queue`, of whose job `items` were asked so far.
    fn event(&mut self, queue: &Queue, items: &mut u64) -> Event {
        let any = |draws: &mut Draws| draws.below(*items + 2);
        match self.below(20) {
            0 => {
                let left: Vec<u64> = queue.free.iter().chain(queue.out.keys()).copied().collect();
                self.arrange(&left)
            }
            1 => Event::Cap(self.limit(6)),
            2 => {
                let first = *items;
                *items += 1 + self.below(4);
                Event::Add((first..*items).collect(), self.one_in(2))
            }
            3..=5 => Event::Result(any(self)),
            // Of an item there is: one added after it came free is out to none.
            6 if *items > 0 => Event::Again(self.below(*items)),
            7..=10 => {
                let held = queue.held.iter().map(|(copy, _)| copy.clone());
                let held: Vec<CopyAt> = held.collect();
                let paced = self.some_of(&held);
                Event::AnswerHeld(paced.into_iter().map(|c| (c, self.pace())).collect())
            }
            _ => {
                let copy = queue.copies[self.below(queue.copies.len() as u64) as usize].clone();
                let out = queue.out.iter().filter(|(_, o)| o.holders.contains(&copy));
                let mut names: Vec<u64> = out.map(|(&item, _)| item).collect();
                // Mostly what it was given; now and then less, or anything at all.
                if self.one_in(3) {
                    names = self.some_of(&names);
                }
                if self.one_in(4) {
                    names.extend((0..*items + 2).filter(|_| self.one_in(4)));
                    names.sort_unstable();
                    names.dedup();
                }
                Event::Pull {
                    copy,
                    on: (!self.one_in(4)).then(|| self.below(9)),
                    names,
                    pace: (!self.one_in(3)).then(|| self.pace()),
                }
            }
        }
    }

    /// The events of one job's queue.
    fn job(&mut self) -> Vec<Event> {
        let mut items = self.below(9);
        let mut queue = None;
        let mut events = vec![self.arrange(&(0..items).collect::<Vec<_>>())];
        run(&mut queue, &events[0]);
        for _ in 0..self.below(40) {
            let event = self.event(queue.as_ref().expect("arranged"), &mut items);
            run(&mut queue, &event);
            events.push(event);
        }
        events
    }
}

/// Asks the model itself: `MAG_QUEUE_MODEL` is the program `lake build model` makes in `verif/`,
/// `MAG_QUEUE_JOBS` how many jobs' queues to draw, and `MAG_QUEUE_SEED` what they are drawn from.
#[test]
#[ignore = "needs the Lean model's program, in MAG_QUEUE_MODEL"]
fn the_queue_answers_as_its_model_does() {
    let model = std::env::var("MAG_QUEUE_MODEL").expect("MAG_QUEUE_MODEL");
    let number = |name: &str, or: u64| std::env::var(name).map_or(or, |n| n.parse().expect(name));
    let (jobs, seed) = (number("MAG_QUEUE_JOBS", 2000), number("MAG_QUEUE_SEED", 1));
    println!("{jobs} jobs, seed {seed}");

    let mut draws = Draws(seed);
    let mut asked = String::new();
    for _ in 0..jobs {
        asked.push_str("begin\n");
        for event in draws.job() {
            asked.push_str(&words::event(&event));
            asked.push('\n');
        }
    }
    let mut child = Command::new(model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the model starts");
    let mut stdin = child.stdin.take().expect("piped");
    let events = asked.lines().filter(|line| *line != "begin").count();
    let writer = std::thread::spawn(move || stdin.write_all(asked.as_bytes()));
    let output = child.wait_with_output().expect("the model ends");
    writer.join().unwrap().expect("the model reads every event");
    assert!(
        output.status.success(),
        "the model ended: {}",
        output.status
    );
    let lines = String::from_utf8(output.stdout).expect("the model's lines");
    assert_eq!(held_to(&lines), events, "the model answered every event");
    println!("{events} events");
}
