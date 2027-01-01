import Spec.Statements

/-!
# What the claims speak of does come about

Small runs of events, each allowed, that come to a queue the claims say
something of: so none of them holds only for want of a case.
-/

namespace Spec.Examples

/-- Two copies, of two members. -/
def a : Copy := { member := 1, device := 0, number := 0 }
def b : Copy := { member := 2, device := 0, number := 0 }

/-- The queue after the events, the last of them last. -/
def run (events : List Event) : Queue := events.foldl (fun q e => (q.step e).1) {}

/-- Whether each event is allowed where it comes, as can be worked out. -/
def allowed (q : Queue) : Event → Bool
  | .arrange a => a.interactive.all (· ∈ a.items)
  | .pull c _ _ _ => c ∈ q.copies
  | .add items _ => items.all fun i => i ∉ q.out.map (·.1)
  | _ => true

def allAllowed : Queue → List Event → Bool
  | _, [] => true
  | q, e :: events => allowed q e && allAllowed (q.step e).1 events

theorem allowed_of_eq_true {q : Queue} {e : Event} (h : allowed q e = true) : e.allowed q := by
  cases e with
  | arrange => simpa [allowed, Event.allowed] using h
  | pull => simpa [allowed, Event.allowed] using h
  | add => simpa [allowed, Event.allowed, Queue.isOut] using h
  | _ => trivial

theorem reached_of_allAllowed {events : List Event} (h : allAllowed {} events = true) :
    ∃ wants, Reached (run events) wants := by
  have all : ∀ (events : List Event) (q : Queue) (wants : Nat → Prop), Reached q wants →
      allAllowed q events = true →
      ∃ wants, Reached (events.foldl (fun q e => (q.step e).1) q) wants := by
    intro events
    induction events with
    | nil => exact fun _ wants r _ => ⟨wants, r⟩
    | cons e events ih =>
      intro q wants r h
      simp only [allAllowed, Bool.and_eq_true] at h
      exact ih _ _ (.step e r (allowed_of_eq_true h.1)) h.2
  exact all events {} _ .start h

/-- Three items and one that is interactive, for both copies. -/
def arranged : Event :=
  .arrange { copies := [a, b], items := [3, 1, 2], interactive := [2], one := false, each := none }

/-- One item out at most: `a` is given the interactive one, and `b`'s pull is held. -/
def oneOut : List Event :=
  [arranged, .cap (some 1), .pull a (some 7) [] none, .pull b none [] none]

/-- **An item out and a pull held**, in a queue that is reached, with items free. -/
example : (∃ wants, Reached (run oneOut) wants) ∧
    (run oneOut).free = [1, 3] ∧
    (run oneOut).out = [(2, { first := 0, holders := [a] })] ∧
    (run oneOut).held = [(b, none)] :=
  ⟨reached_of_allAllowed (by decide), by decide, by decide, by decide⟩

/-- Answered with the limit as it is, `b`'s pull is held still, though items are
free: the queue's limit is its reason. -/
example : ((run oneOut).answerHeld fun _ => none).1.held = [(b, none)] ∧
    ((run oneOut).answerHeld fun _ => none).1.free ≠ [] ∧
    ((run oneOut).answerHeld fun _ => none).1.atCap = true := by decide

/-- The limit gone, it is answered, on the channel it came on. -/
example : ((run (oneOut ++ [.cap none])).answerHeld fun _ => none).2 =
    [{ copy := b, on := none, items := [1] }] := by decide

/-- One item a copy at most: `a`, which has one and pulls again, is held by its
own limit, and by no other. -/
def oneEach : List Event :=
  [.arrange { copies := [a, b], items := [1, 2], interactive := [], one := false, each := some 1 },
    .pull a none [] none, .pull a none [1] none]

example : (∃ wants, Reached (run oneEach) wants) ∧
    (run oneEach).held = [(a, none)] ∧
    ((run oneEach).answerHeld fun _ => none).1.held = [(a, none)] ∧
    ((run oneEach).answerHeld fun _ => none).1.free = [2] ∧
    ((run oneEach).answerHeld fun _ => none).1.atCap = false ∧
    ((run oneEach).answerHeld fun _ => none).1.atEach a = true :=
  ⟨reached_of_allAllowed (by decide), by decide, by decide, by decide, by decide, by decide⟩

/-- An item that a copy names and that is free is out to it, though it was
never given it: the third way of `OutKnowingly`. -/
def named : List Event := [arranged, .cap (some 1), .pull a none [3] none]

example : (∃ wants, Reached (run named) wants) ∧
    (run named).out = [(3, { first := 0, holders := [a] })] ∧
    (run named).held = [(a, none)] :=
  ⟨reached_of_allAllowed (by decide), by decide, by decide⟩

/-- An arrangement without `a` frees what only `a` held. -/
example : (∃ wants, Reached (run (oneOut ++ [.arrange
      { copies := [b], items := [1, 2, 3], interactive := [], one := false, each := none }])) wants) ∧
    (run (oneOut ++ [.arrange
      { copies := [b], items := [1, 2, 3], interactive := [], one := false, each := none }])).free =
      [1, 2, 3] :=
  ⟨reached_of_allAllowed (by decide), by decide⟩

end Spec.Examples
