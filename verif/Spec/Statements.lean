import Spec.Queue

/-!
# What is claimed

Each claim is a proposition here, and is proved in `Proofs/` under its own
name. `README.md` says the same in plain words.
-/

namespace Spec

/-- What the coordinator must keep to, the queue being `q`. Of a pull, only
that it is by a copy of the arrangement: what it names may be anything. -/
def Event.allowed (q : Queue) : Event → Prop
  | .arrange a => ∀ i ∈ a.interactive, i ∈ a.items
  | .pull c _ _ _ => c ∈ q.copies
  | .add items _ => ∀ i ∈ items, ¬q.isOut i
  | _ => True

/-- The items that still want a result after an event, `wants` before it. This
is said by the results alone, and by nothing the queue holds. -/
def Event.wants (wants : Nat → Prop) : Event → Nat → Prop
  | .arrange a => fun i => i ∈ a.items
  | .add items _ => fun i => wants i ∨ i ∈ items
  | .result j => fun i => wants i ∧ i ≠ j
  | .again j => fun i => wants i ∨ i = j
  | _ => wants

/-- What any events allowed, in any order, may come to: a queue, and the items
that want a result. -/
inductive Reached : Queue → (Nat → Prop) → Prop where
  | start : Reached {} fun _ => False
  | step {q wants} (e : Event) :
    Reached q wants → e.allowed q → Reached (q.step e).1 (e.wants wants)

/-- **1.** An item wants a result if and only if it is free or out, and it is
never both, nor twice in either. -/
def NothingLost : Prop :=
  ∀ q wants, Reached q wants →
    (∀ i, wants i ↔ i ∈ q.free ∨ q.isOut i) ∧
    (∀ i, ¬(i ∈ q.free ∧ q.isOut i)) ∧
    q.free.Nodup ∧ (q.out.map (·.1)).Nodup

/-- **2.** An item that is out is out to some copy, and only to copies of the
arrangement there is now. -/
def OutToACopy : Prop :=
  ∀ q wants, Reached q wants →
    ∀ e ∈ q.out, e.2.holders ≠ [] ∧ ∀ c ∈ e.2.holders, c ∈ q.copies

/-- **3.** No item is out to a copy that does not know: after an event it is
out to `c` only if it was before, or `c` is told so at that event, or `c` said
so itself. And what a copy is told is never nothing, and is out to it. -/
def OutKnowingly : Prop :=
  ∀ (q : Queue) (e : Event),
    (∀ i c, (q.step e).1.holds i c →
      q.holds i c ∨
      (∃ a ∈ (q.step e).2, a.copy = c ∧ i ∈ a.items) ∨
      ∃ on names pace, e = .pull c on names pace ∧ i ∈ names) ∧
    ∀ a ∈ (q.step e).2, a.items ≠ [] ∧ ∀ i ∈ a.items, (q.step e).1.holds i a.copy

/-- **4.** A pull is answered or held, until the next arrangement. -/
def PullsKept : Prop :=
  ∀ (q : Queue) (e : Event) (c : Copy),
    (∀ a, e ≠ .arrange a) →
    (c ∈ q.held.map (·.1) ∨ ∃ on names pace, e = .pull c on names pace) →
    c ∈ (q.step e).1.held.map (·.1) ∨ ∃ a ∈ (q.step e).2, a.copy = c

/-- Why a pull of `c` may be held: as many items are out as may be, or out to
`c` itself; or none is free, and `c` has one to run, or there is none it may
take over. -/
def Queue.reason (q : Queue) (c : Copy) : Prop :=
  q.atCap ∨ q.atEach c ∨
  (q.free = [] ∧
    ((∃ i, q.holds i c) ∨ ∀ e ∈ q.out, q.one = true ∧ e.2.beside c = true))

/-- **5.** Once the pulls held are answered, each one still held has a reason
of its own. -/
def HeldForAReason : Prop :=
  ∀ (q : Queue) (pace : Copy → Option Nat),
    ∀ h ∈ (q.answerHeld pace).1.held, (q.answerHeld pace).1.reason h.1

/-- **5, where items are free.** Then it is a limit that holds each one back:
the queue's, or its own copy's. -/
def NoneWaitsBesideFreeItems : Prop :=
  ∀ (q : Queue) (pace : Copy → Option Nat),
    (q.answerHeld pace).1.free ≠ [] →
    ∀ h ∈ (q.answerHeld pace).1.held,
      (q.answerHeld pace).1.atCap = true ∨ (q.answerHeld pace).1.atEach h.1 = true

end Spec
