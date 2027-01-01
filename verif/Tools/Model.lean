import Spec.Queue

/-!
# The model, to be asked

Reads events, one a line, and writes each again with what the model makes of
it: `event => answers | free | urgent | out | held | gifts`. `begin` starts a
new queue. `crates/mag-mar/src/queue_model.rs` holds the Rust to these lines.
-/

open Spec

def fail (what line : String) : IO α := throw <| .userError s!"not {what}: {line}"

def nat (s : String) : IO Nat :=
  match s.toNat? with
  | some n => pure n
  | none => fail "a number" s

/-- `-` is none, or the empty list. -/
def opt (s : String) : IO (Option Nat) := if s = "-" then pure none else some <$> nat s

def parts (s : String) (by_ : String) : List String := if s = "-" then [] else s.splitOn by_

def nats (s : String) : IO (List Nat) := (parts s ",").mapM nat

def copy (s : String) : IO Copy := do
  match s.splitOn "." with
  | [m, d, n] => return { member := ← nat m, device := ← nat d, number := ← nat n }
  | _ => fail "a copy" s

def flag (s : String) : IO Bool :=
  match s with
  | "0" => pure false
  | "1" => pure true
  | _ => fail "0 or 1" s

/-- `copy=pace`, for the copies that have one. -/
def paced (s : String) : IO (Copy × Nat) := do
  match s.splitOn "=" with
  | [c, p] => return (← copy c, ← nat p)
  | _ => fail "a copy's pace" s

def event (line : String) : IO Event := do
  match line.splitOn " " with
  | ["arrange", copies, items, interactive, one, each] =>
    return .arrange
      { copies := ← (parts copies ",").mapM copy, items := ← nats items
        interactive := ← nats interactive, one := ← flag one, each := ← opt each }
  | ["cap", cap] => return .cap (← opt cap)
  | ["pull", c, on, names, pace] => return .pull (← copy c) (← opt on) (← nats names) (← opt pace)
  | ["add", items, interactive] => return .add (← nats items) (← flag interactive)
  | ["result", i] => return .result (← nat i)
  | ["again", i] => return .again (← nat i)
  | ["answer", paces] =>
    let paces ← (parts paces ",").mapM paced
    return .answerHeld fun c => (paces.find? (·.1 = c)).map (·.2)
  | _ => fail "an event" line

def list (show_ : α → String) (by_ : String) (l : List α) : String :=
  if l.isEmpty then "-" else by_.intercalate (l.map show_)

def showCopy (c : Copy) : String := s!"{c.member}.{c.device}.{c.number}"

def showOn : Option Nat → String
  | some on => toString on
  | none => "-"

def before (a b : Copy) : Bool :=
  a.member < b.member ∨ a.member = b.member ∧
    (a.device < b.device ∨ a.device = b.device ∧ a.number ≤ b.number)

def showOut (e : Nat × Out) : String :=
  s!"{e.1}:{e.2.first}:{list showCopy "," (e.2.holders.mergeSort before)}"

def state (q : Queue) (answers : List Answer) : String :=
  let items := list toString ","
  " | ".intercalate
    [ list (fun a => s!"{showCopy a.copy}@{showOn a.on}:{items a.items}") ";" answers,
      items q.free,
      items q.urgent,
      list showOut ";" (q.out.mergeSort fun a b => a.1 ≤ b.1),
      list (fun h => s!"{showCopy h.1}@{showOn h.2}") ";" q.held,
      toString q.gifts ]

partial def loop (stdin stdout : IO.FS.Stream) (q : Queue) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  if line = "begin" then
    stdout.putStrLn line
    loop stdin stdout {}
  else
    let (q, answers) := q.step (← event line)
    stdout.putStrLn s!"{line} => {state q answers}"
    loop stdin stdout q

def main : IO Unit := do
  loop (← IO.getStdin) (← IO.getStdout) {}
