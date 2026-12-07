//! Checks files a pool's run wrote against the JSON Schemas kept in `schemas/`, as the recipes'
//! checks do: each file by the format it names, a ledger line by line. A ledger is also read by
//! [`mag_by::Ledger::from_lines`], whole: a last line cut short is an error here, as it would be
//! in a ledger a coordinator left once it stopped.
//!
//! ```text
//! validate FILE...
//! ```
//!
//! Exits 0 when every file is valid, 1 saying each error otherwise, and 2 on a wrong use.

use std::process::ExitCode;

use serde_json::Value;

/// The kept schemas, by the format each describes.
const SCHEMAS: [(&str, &str); 4] = [
    (
        "mag-graph",
        include_str!("../schemas/mag-graph.schema.json"),
    ),
    (
        "mag-ledger",
        include_str!("../schemas/mag-ledger.schema.json"),
    ),
    ("mag-pool", include_str!("../schemas/mag-pool.schema.json")),
    (
        "mag-start",
        include_str!("../schemas/mag-start.schema.json"),
    ),
];

fn validator(format: &str) -> Option<jsonschema::Validator> {
    let (_, schema) = SCHEMAS.iter().find(|(f, _)| *f == format)?;
    let schema: Value = serde_json::from_str(schema).expect("a kept schema is JSON");
    Some(jsonschema::draft202012::new(&schema).expect("a kept schema is valid"))
}

/// The errors of the file `path`, each said with where it is.
fn errors(path: &str) -> Vec<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => return vec![format!("{path}: {e}")],
    };
    let first = text.lines().next().unwrap_or_default();
    // A ledger is a line of JSON for its header, then one for each entry; the other files are
    // one JSON value each.
    let ledger = serde_json::from_str::<Value>(first)
        .is_ok_and(|v| v["format"] == "mag-ledger" && text.trim_end().contains('\n'));
    let values: Vec<(String, Value)> = if ledger || text.trim_end() == first.trim_end() {
        let lines = text.lines().enumerate();
        let parsed: Result<Vec<_>, String> = lines
            .map(|(n, line)| {
                serde_json::from_str(line)
                    .map(|v| (format!("{path}:{}", n + 1), v))
                    .map_err(|e| format!("{path}:{}: not JSON: {e}", n + 1))
            })
            .collect();
        match parsed {
            Ok(values) => values,
            Err(e) => return vec![e],
        }
    } else {
        match serde_json::from_str(&text) {
            Ok(value) => vec![(path.to_string(), value)],
            Err(e) => return vec![format!("{path}: not JSON: {e}")],
        }
    };
    let Some(format) = values.first().and_then(|(_, v)| v["format"].as_str()) else {
        return vec![format!("{path}: names no format")];
    };
    let Some(validator) = validator(format) else {
        return vec![format!(
            "{path}: no schema is kept for the format {format:?}"
        )];
    };
    let mut errors: Vec<String> = values
        .iter()
        .flat_map(|(at, value)| {
            validator.iter_errors(value).map(move |e| {
                // What the error says, without the value it quotes whole.
                let said: String = e.to_string().chars().take(300).collect();
                format!("{at}: at `{}`: {said}", e.instance_path())
            })
        })
        .collect();
    if format == "mag-ledger" {
        match mag_by::Ledger::from_lines(&text) {
            Ok(read) if read.dropped.is_some() => {
                errors.push(format!("{path}: its last line is cut short"))
            }
            Ok(_) => {}
            Err(e) => errors.push(format!("{path}: the reader refuses it: {e}")),
        }
    }
    errors
}

fn main() -> ExitCode {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: validate FILE...");
        return ExitCode::from(2);
    }
    let mut valid = true;
    for path in &paths {
        let errors = errors(path);
        if errors.is_empty() {
            println!("{path}: valid");
        } else {
            valid = false;
            for e in errors {
                eprintln!("{e}");
            }
        }
    }
    if valid {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
