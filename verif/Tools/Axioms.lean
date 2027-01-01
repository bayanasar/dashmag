import Lean

/-!
# What the proofs rest on

Fails unless

- every claim in `Spec/Statements.lean`, which is a definition there of type
  `Prop`, is proved by a theorem in `Proofs/`;
- nothing in `Spec/` or `Proofs/` rests on an axiom other than Lean's own
  three, so on none of ours, nor on `sorry`, nor on what a compiled program
  answered.
-/

open Lean

def allowed : List Name := [``propext, ``Quot.sound, ``Classical.choice]

def ours (m : Name) : Bool := m.getRoot == `Spec || m.getRoot == `Proofs

/-- Every constant that these ones rest on, themselves included. -/
partial def reach (env : Environment) (seen : NameSet) : List Name → NameSet
  | [] => seen
  | name :: rest =>
    if seen.contains name then reach env seen rest
    else
      let used := match env.find? name with
        | some info => info.getUsedConstantsAsSet.toList
        | none => []
      reach env (seen.insert name) (used ++ rest)

def axiomsOf (env : Environment) (names : List Name) : List Name :=
  (reach env {} names).toList.filter fun n => (env.find? n) matches some (.axiomInfo _)

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Proofs }] {}
  let mut claims : Array Name := #[]
  let mut proved : NameMap Name := {}
  let mut faults := 0
  let mut mine : Array Name := #[]
  for (name, info) in env.constants.map₁.toList do
    let some index := env.getModuleIdxFor? name | continue
    let home := env.header.moduleNames[index.toNat]!
    unless ours home do continue
    if home == `Spec.Statements && info.type == .sort .zero && !name.isInternal then
      if info matches .defnInfo _ then claims := claims.push name
    if home.getRoot == `Proofs then
      if let .thmInfo t := info then
        if let .const claim _ := t.type then proved := proved.insert claim name
    mine := mine.push name
  -- All at once, which is quick; one by one only to say where a fault is.
  unless (axiomsOf env mine.toList).all allowed.contains do
    for name in mine do
      for a in axiomsOf env [name] do
        unless allowed.contains a do
          IO.eprintln s!"{name} rests on {a}"
          faults := faults + 1
  for claim in claims.qsort Name.lt do
    match proved.find? claim with
    | some proof => IO.println s!"{claim}: proved by {proof}"
    | none => IO.eprintln s!"{claim}: not proved"; faults := faults + 1
  if claims.isEmpty then
    IO.eprintln "no claims found"
    return 1
  IO.println s!"{mine.size} definitions and theorems looked at, {faults} faults"
  return if faults == 0 then 0 else 1
