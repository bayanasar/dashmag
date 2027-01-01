/-!
# The queue of a part's items

What `crates/mag-mar/src/queue.rs` decides. Items are natural numbers where the
Rust has `u64`. A set is a list with each element once, and a map a list of
pairs with each key once; `free` is kept in increasing order, as items are
given in it.

The Rust works out from a copy's step time how many steps fit in its batch. The
model is given that number, here called its pace, and no time.
-/

namespace Spec

/-- A copy of the part: its member, its device there, and its number on it. -/
structure Copy where
  member : Nat
  device : Nat
  number : Nat
  deriving DecidableEq, Repr

/-- An item given out: when, as the queue counts its gifts, and to whom. -/
structure Out where
  first : Nat
  holders : List Copy
  deriving DecidableEq, Repr

structure Queue where
  copies : List Copy := []
  free : List Nat := []
  urgent : List Nat := []
  out : List (Nat × Out) := []
  /-- The pulls held, each with the channel it came on, the one held longest first. -/
  held : List (Copy × Option Nat) := []
  gifts : Nat := 0
  cap : Option Nat := none
  each : Option Nat := none
  one : Bool := false
  deriving DecidableEq, Repr

/-- `i` put in its place in a list in increasing order, once. -/
def put (i : Nat) : List Nat → List Nat
  | [] => [i]
  | j :: l => if i < j then i :: j :: l else if i = j then j :: l else j :: put i l

def putAll (items l : List Nat) : List Nat := items.foldl (fun l i => put i l) l

/-- Whether `i` is out. -/
def Queue.isOut (q : Queue) (i : Nat) : Prop := ∃ o, (i, o) ∈ q.out

/-- Whether `i` is out to the copy `c`. -/
def Queue.holds (q : Queue) (i : Nat) (c : Copy) : Prop := ∃ o, (i, o) ∈ q.out ∧ c ∈ o.holders

/-- The holders with `c` among them. -/
def Out.to (c : Copy) (o : Out) : Out :=
  if c ∈ o.holders then o else { o with holders := o.holders ++ [c] }

/-- Whether another copy of `c`'s member holds it. -/
def Out.besideOther (c : Copy) (o : Out) : Bool :=
  o.holders.any fun d => d ≠ c ∧ d.member = c.member

/-- Whether any copy of `c`'s member holds it. -/
def Out.beside (c : Copy) (o : Out) : Bool := o.holders.any fun d => d.member = c.member

/-- `batch`. -/
def batch (free copies : Nat) (pace : Option Nat) : Nat :=
  match pace with
  | none => 1
  | some steps =>
    let per := 2 * max copies 1
    max (min steps ((free + per - 1) / per)) 1

/-- As many items out as there may be. -/
def Queue.atCap (q : Queue) : Bool :=
  match q.cap with
  | some cap => cap ≤ q.out.length
  | none => false

/-- As many items out to `c` as one copy may have. -/
def Queue.atEach (q : Queue) (c : Copy) : Bool :=
  match q.each with
  | some each => each ≤ (q.out.filter fun e => c ∈ e.2.holders).length
  | none => false

/-- The items `items` out to `c` too. -/
def Queue.handOut (q : Queue) (c : Copy) (items : List Nat) : Queue :=
  let new := items.filter fun i => !q.out.any fun e => e.1 = i
  { q with
    free := q.free.filter (· ∉ items)
    out := q.out.map (fun e => if e.1 ∈ items then (e.1, e.2.to c) else e) ++
      new.map fun i => (i, { first := q.gifts, holders := [c] })
    gifts := q.gifts + 1 }

/-- The items `c` may take over, those given out first first. -/
def Queue.others (q : Queue) (c : Copy) : List Nat :=
  let others := q.out.filter fun e => c ∉ e.2.holders ∧ ¬(q.one ∧ e.2.beside c)
  let sorted := others.mergeSort fun a b =>
    a.2.first < b.2.first ∨ (a.2.first = b.2.first ∧ a.1 ≤ b.1)
  sorted.map (·.1)

/-- What `c` is given now, if anything. -/
def Queue.choose (q : Queue) (c : Copy) (pace : Option Nat) : List Nat :=
  let pace := if q.one then none else pace
  if q.atCap ∨ q.atEach c then []
  else if q.free = [] then
    if q.out.any fun e => c ∈ e.2.holders then []
    else ((q.others c).take (batch 0 q.copies.length pace)).mergeSort
  else
    (q.urgent.filter (· ∈ q.free) ++ q.free.filter (· ∉ q.urgent)).take
      (batch q.free.length q.copies.length pace)

/-- `Queue::give`. -/
def Queue.give (q : Queue) (c : Copy) (pace : Option Nat) : Queue × Option (List Nat) :=
  match q.choose c pace with
  | [] => (q, none)
  | items => (q.handOut c items, some items)

/-- What `c` was given and does not name is not out to it any more: free, if to
no other. -/
def Queue.letGo (q : Queue) (c : Copy) (names : List Nat) : Queue :=
  let lost := fun (e : Nat × Out) => c ∈ e.2.holders ∧ e.1 ∉ names
  let rest := fun (o : Out) => o.holders.filter (· ≠ c)
  let back := (q.out.filter fun e => lost e ∧ rest e.2 = []).map (·.1)
  { q with
    free := putAll back q.free
    out := q.out.filterMap fun e =>
      if lost e then
        if rest e.2 = [] then none else some (e.1, { e.2 with holders := rest e.2 })
      else some e }

/-- An item `c` names is out to it. Of a loop, not one that another copy of its
member holds. -/
def Queue.name (c : Copy) (q : Queue) (i : Nat) : Queue :=
  if i ∈ q.free then
    { q with
      free := q.free.filter (· ≠ i)
      out := q.out ++ [(i, { first := q.gifts, holders := [c] })] }
  else
    { q with
      out := q.out.map fun e =>
        if e.1 = i ∧ ¬(q.one ∧ e.2.besideOther c) then (e.1, e.2.to c) else e }

/-- The queue once it has heard what `c` holds. -/
def Queue.hear (q : Queue) (c : Copy) (names : List Nat) : Queue :=
  let q := q.letGo c names
  let heard := names.foldl (Queue.name c) q
  if names.any (· ∈ q.free) then { heard with gifts := heard.gifts + 1 } else heard

/-- `Queue::pull`. -/
def Queue.pull (q : Queue) (c : Copy) (on : Option Nat) (names : List Nat) (pace : Option Nat) :
    Queue × Option (List Nat) :=
  match (q.hear c names).give c pace with
  | (q, some items) => ({ q with held := q.held.eraseP (·.1 = c) }, some items)
  | (q, none) =>
    if q.held.any (·.1 = c) then
      -- Said again, it keeps its place.
      ({ q with held := q.held.map fun h => if h.1 = c then (c, on) else h }, none)
    else ({ q with held := q.held ++ [(c, on)] }, none)

/-- Items given to a copy, on the channel its pull came on. -/
structure Answer where
  copy : Copy
  on : Option Nat
  items : List Nat
  deriving DecidableEq, Repr

/-- The pulls `held` answered in turn, those with nothing for them held again. -/
def Queue.answerAll (pace : Copy → Option Nat) :
    List (Copy × Option Nat) → Queue → Queue × List Answer
  | [], q => (q, [])
  | (c, on) :: held, q =>
    match q.give c (pace c) with
    | (q, some items) =>
      let (q, answers) := q.answerAll pace held
      (q, { copy := c, on, items } :: answers)
    | (q, none) => { q with held := q.held ++ [(c, on)] }.answerAll pace held

/-- `Queue::answer_held`. -/
def Queue.answerHeld (q : Queue) (pace : Copy → Option Nat) : Queue × List Answer :=
  { q with held := [] }.answerAll pace q.held

/-- `Queue::add`. -/
def Queue.add (q : Queue) (items : List Nat) (interactive : Bool) : Queue :=
  { q with
    free := putAll items q.free
    urgent := if interactive then putAll items q.urgent else q.urgent }

/-- `Queue::result`. -/
def Queue.result (q : Queue) (i : Nat) : Queue :=
  { q with
    free := q.free.filter (· ≠ i)
    urgent := q.urgent.filter (· ≠ i)
    out := q.out.filter (·.1 ≠ i) }

/-- `Queue::again`. -/
def Queue.again (q : Queue) (i : Nat) : Queue :=
  { q with free := put i q.free, out := q.out.filter (·.1 ≠ i) }

/-- `Queue::carrying`: what the copies of `q` hold still of `before`. -/
def Queue.carrying (q before : Queue) : Queue :=
  let kept := before.out.filterMap fun e =>
    let holders := e.2.holders.filter (· ∈ q.copies)
    if holders ≠ [] ∧ e.1 ∈ q.free then some (e.1, { e.2 with holders }) else none
  { q with
    free := q.free.filter fun i => !kept.any fun e => e.1 = i
    out := q.out ++ kept
    gifts := before.gifts }

/-- An arrangement of the job's work, as far as the queue goes. -/
structure Arrangement where
  copies : List Copy
  /-- The items the part has no result of. -/
  items : List Nat
  /-- Those of them that were asked interactively. -/
  interactive : List Nat
  one : Bool
  each : Option Nat
  deriving DecidableEq, Repr

/-- The queue made anew for an arrangement, as the coordinator makes it. -/
def Queue.arrange (before : Queue) (a : Arrangement) : Queue :=
  let q : Queue := { copies := a.copies, free := putAll a.items [] }
  { (q.add a.interactive true).carrying before with one := a.one, each := a.each }

/-- What the coordinator does with the queue. -/
inductive Event where
  | arrange (a : Arrangement)
  | cap (cap : Option Nat)
  | pull (c : Copy) (on : Option Nat) (names : List Nat) (pace : Option Nat)
  | add (items : List Nat) (interactive : Bool)
  | result (i : Nat)
  | again (i : Nat)
  | answerHeld (pace : Copy → Option Nat)

/-- What an event leaves, and what the copies are told at it. -/
def Queue.step (q : Queue) : Event → Queue × List Answer
  | .arrange a => (q.arrange a, [])
  | .cap cap => ({ q with cap }, [])
  | .pull c on names pace =>
    match q.pull c on names pace with
    | (q, some items) => (q, [{ copy := c, on, items }])
    | (q, none) => (q, [])
  | .add items interactive => (q.add items interactive, [])
  | .result i => (q.result i, [])
  | .again i => (q.again i, [])
  | .answerHeld pace => q.answerHeld pace

end Spec
