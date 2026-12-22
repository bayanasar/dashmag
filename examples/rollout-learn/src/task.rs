//! The task: GSM8K's grade-school word problems (OpenAI, MIT), each with a number for an answer.
//! A prompt is a problem in the chat form of the model's family, asking for the reasoning and the
//! final answer in `\boxed{}`; the reward is 1 when the last boxed answer is the problem's number,
//! else 0.

use std::path::Path;

/// One problem: its question and the number its answer ends with (after `####`).
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub question: String,
    pub answer: String,
}

/// Every problem of a GSM8K split, as its `.jsonl` publishes it, in its order.
pub fn read(path: &Path) -> Result<Vec<Problem>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(n, line)| {
            let row: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", n + 1))?;
            let field = |name: &str| {
                row.get(name)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("line {}: no {name}", n + 1))
            };
            let answer = field("answer")?;
            let Some((_, number)) = answer.rsplit_once("####") else {
                return Err(format!("line {}: an answer with no ####", n + 1));
            };
            Ok(Problem {
                question: field("question")?.to_string(),
                answer: normalise(number).ok_or_else(|| format!("line {}: no number", n + 1))?,
            })
        })
        .collect()
}

/// What is asked after the question, as Qwen2.5's model card asks it for mathematics.
pub const INSTRUCTION: &str =
    "Please reason step by step, and put your final answer within \\boxed{}.";

/// The system turn transformers' chat template for Qwen2.5 puts first when none is given.
pub const SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// The prompt of a problem: the question, then [`INSTRUCTION`], as the user's turn.
pub fn prompt(question: &str) -> String {
    chatml(&format!("{question}\n{INSTRUCTION}"))
}

/// `user`'s turn in ChatML, the chat form of Qwen2.5's template, after [`SYSTEM`]'s and up to the
/// assistant's: the text transformers' `apply_chat_template` gives with `add_generation_prompt`.
pub fn chatml(user: &str) -> String {
    format!(
        "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

/// A number as written in an answer, in one form: commas and a leading `$` taken out, a trailing
/// `.` or `.0...` taken off, so that `1,000`, `$1000` and `1000.00` are one answer.
pub fn normalise(text: &str) -> Option<String> {
    let t: String = text
        .trim()
        .trim_start_matches('$')
        .chars()
        .filter(|&c| c != ',')
        .collect();
    let t = t.trim_end_matches('.');
    let t = match t.split_once('.') {
        Some((whole, frac)) if frac.chars().all(|c| c == '0') => whole.to_string(),
        _ => t.to_string(),
    };
    let numeric = !t.is_empty()
        && t.trim_start_matches('-')
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.')
        && t.trim_start_matches('-')
            .chars()
            .any(|c| c.is_ascii_digit());
    numeric.then_some(t)
}

/// The content of the last `\boxed{...}` in `text`, braces nested within it kept.
pub fn last_boxed(text: &str) -> Option<&str> {
    let start = text.rfind("\\boxed{")? + "\\boxed{".len();
    let mut depth = 1;
    for (i, c) in text[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// 1 when the completion's last boxed answer is the problem's number, else 0.
pub fn reward(completion: &str, answer: &str) -> f32 {
    let boxed = last_boxed(completion).and_then(normalise);
    f32::from(boxed.as_deref() == Some(answer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_one_form() {
        for (text, want) in [
            ("72", "72"),
            (" 1,000 ", "1000"),
            ("$18", "18"),
            ("5.00", "5"),
            ("3.5", "3.5"),
            ("-4", "-4"),
            ("7.", "7"),
        ] {
            assert_eq!(normalise(text).as_deref(), Some(want), "{text}");
        }
        for text in ["", "x", "-", "1/2", "$"] {
            assert_eq!(normalise(text), None, "{text}");
        }
    }

    #[test]
    fn the_last_boxed_answer_is_read() {
        assert_eq!(last_boxed("a \\boxed{3} then \\boxed{72}."), Some("72"));
        assert_eq!(last_boxed("\\boxed{\\frac{1}{2}}"), Some("\\frac{1}{2}"));
        assert_eq!(last_boxed("\\boxed{72"), None);
        assert_eq!(last_boxed("72"), None);
        assert_eq!(reward("so \\boxed{1,000}", "1000"), 1.0);
        assert_eq!(reward("so \\boxed{999}", "1000"), 0.0);
        assert_eq!(reward("so 1000", "1000"), 0.0);
    }

    #[test]
    fn a_published_line_reads() {
        let dir = std::env::temp_dir().join(format!("rollout-learn-task-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("train.jsonl");
        std::fs::write(
            &path,
            "{\"question\": \"Two and two?\", \"answer\": \"2+2=<<2+2=4>>4\\n#### 4\"}\n",
        )
        .unwrap();
        let problems = read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            problems,
            [Problem {
                question: "Two and two?".into(),
                answer: "4".into()
            }]
        );
    }
}
