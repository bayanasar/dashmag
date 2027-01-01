import Proofs.Lemmas
import Spec.Statements

/-!
# What the copies are told, and which pulls are held

All of it holds of any queue, whether events can come to it or not.
-/

namespace Spec

/-! ## The pulls held answered in turn -/

theorem answerAll_holds (pace : Copy → Option Nat) (held : List (Copy × Option Nat)) (q : Queue) :
    (∀ i c, (q.answerAll pace held).1.holds i c →
      q.holds i c ∨ ∃ a ∈ (q.answerAll pace held).2, a.copy = c ∧ i ∈ a.items) ∧
    (∀ i c, q.holds i c → (q.answerAll pace held).1.holds i c) ∧
    ∀ a ∈ (q.answerAll pace held).2,
      a.items ≠ [] ∧ ∀ i ∈ a.items, (q.answerAll pace held).1.holds i a.copy := by
  induction held generalizing q with
  | nil => exact ⟨fun _ _ => Or.inl, fun _ _ h => h, fun _ h => nomatch h⟩
  | cons x held ih =>
    obtain ⟨c, on⟩ := x
    unfold Queue.answerAll
    rcases give_eq q c (pace c) with ⟨_, e⟩ | ⟨ne, e⟩ <;> rw [e] <;> dsimp only
    · exact ih { q with held := q.held ++ [(c, on)] }
    · obtain ⟨told, kept, given⟩ := ih (q.handOut c (q.choose c (pace c)))
      refine ⟨fun i d h => ?_, fun i d h => kept i d (holds_handOut.2 (Or.inl h)), fun a ha => ?_⟩
      · rcases told i d h with h | ⟨a, ha, h⟩
        · rcases holds_handOut.1 h with h | ⟨rfl, hi⟩
          · exact Or.inl h
          · exact Or.inr ⟨_, List.mem_cons_self, rfl, hi⟩
        · exact Or.inr ⟨a, List.mem_cons_of_mem _ ha, h⟩
      · rcases List.mem_cons.1 ha with rfl | ha
        · exact ⟨ne, fun i hi => kept i c (holds_handOut.2 (Or.inr ⟨rfl, hi⟩))⟩
        · exact given a ha

theorem answerAll_keeps_pulls (pace : Copy → Option Nat) (held : List (Copy × Option Nat))
    (q : Queue) (c : Copy) (h : c ∈ q.held.map (·.1) ∨ c ∈ held.map (·.1)) :
    c ∈ (q.answerAll pace held).1.held.map (·.1) ∨
      ∃ a ∈ (q.answerAll pace held).2, a.copy = c := by
  induction held generalizing q with
  | nil => exact Or.inl (h.resolve_right fun h => nomatch h)
  | cons x held ih =>
    obtain ⟨d, on⟩ := x
    unfold Queue.answerAll
    rcases give_eq q d (pace d) with ⟨_, e⟩ | ⟨_, e⟩ <;> rw [e] <;> dsimp only
    · refine ih { q with held := q.held ++ [(d, on)] } ?_
      simp only [List.map_append, List.map_cons, List.map_nil, List.mem_append, List.mem_cons,
        List.not_mem_nil, or_false] at h ⊢
      grind
    · rcases h with h | h
      · exact (ih (q.handOut d _) (Or.inl h)).imp id fun ⟨a, ha, e⟩ =>
          ⟨a, List.mem_cons_of_mem _ ha, e⟩
      · rcases List.mem_cons.1 h with rfl | h
        · exact Or.inr ⟨_, List.mem_cons_self, rfl⟩
        · exact (ih (q.handOut d _) (Or.inr h)).imp id fun ⟨a, ha, e⟩ =>
            ⟨a, List.mem_cons_of_mem _ ha, e⟩

/-! ## What a pull comes to -/

/-- A pull is held, if nothing is chosen for it, or else answered. -/
theorem step_pull (q : Queue) (c : Copy) (on : Option Nat) (names : List Nat)
    (pace : Option Nat) :
    (q.step (.pull c on names pace) =
      ({ q.hear c names with
          held :=
            if q.held.any (·.1 = c) then q.held.map fun h => if h.1 = c then (c, on) else h
            else q.held ++ [(c, on)] }, [])) ∨
    ((q.hear c names).choose c pace ≠ [] ∧
      q.step (.pull c on names pace) =
        ({ (q.hear c names).handOut c ((q.hear c names).choose c pace) with
            held := q.held.eraseP (·.1 = c) },
          [{ copy := c, on, items := (q.hear c names).choose c pace }])) := by
  simp only [Queue.step, Queue.pull]
  rcases give_eq (q.hear c names) c pace with ⟨_, e⟩ | ⟨ne, e⟩
  · left
    simp only [e, held_hear]
    by_cases any : q.held.any (·.1 = c) = true
    · simp only [any, ite_true]
    · simp only [any]
      rfl
  · right
    refine ⟨ne, ?_⟩
    simp only [e]
    rw [← held_hear (q := q) (c := c) (names := names)]
    rfl

/-! ## What is out is known -/

/-- **3.** -/
theorem out_knowingly : OutKnowingly := by
  intro q e
  cases e with
  | arrange a =>
    refine ⟨fun i c ⟨o, ho, hc⟩ => Or.inl ?_, fun _ h => nomatch h⟩
    obtain ⟨_, _, o', ho', e⟩ := mem_out_arrange ho
    simp only at e
    rw [e] at hc
    exact ⟨o', ho', (List.mem_filter.1 hc).1⟩
  | cap cap => exact ⟨fun _ _ h => Or.inl h, fun _ h => nomatch h⟩
  | add items interactive => exact ⟨fun _ _ h => Or.inl h, fun _ h => nomatch h⟩
  | result i =>
    exact ⟨fun _ _ ⟨o, ho, hc⟩ => Or.inl ⟨o, (List.mem_filter.1 ho).1, hc⟩, fun _ h => nomatch h⟩
  | again i =>
    exact ⟨fun _ _ ⟨o, ho, hc⟩ => Or.inl ⟨o, (List.mem_filter.1 ho).1, hc⟩, fun _ h => nomatch h⟩
  | answerHeld pace =>
    obtain ⟨told, _, given⟩ := answerAll_holds pace q.held { q with held := [] }
    exact ⟨fun i c h => (told i c h).imp id Or.inl, given⟩
  | pull c on names pace =>
    have heard : ∀ i d, (q.hear c names).holds i d → q.holds i d ∨
        ∃ on' names' pace', Event.pull c on names pace = .pull d on' names' pace' ∧ i ∈ names' := by
      intro i d h
      rcases holds_of_hear h with h | ⟨rfl, hi⟩
      · exact Or.inl h
      · exact Or.inr ⟨_, _, _, rfl, hi⟩
    rcases step_pull q c on names pace with e | ⟨ne, e⟩ <;> rw [e] <;> dsimp only
    · exact ⟨fun i d h => (heard i d h).imp id Or.inr, fun _ h => nomatch h⟩
    · refine ⟨fun i d h => ?_, fun a ha => ?_⟩
      · rcases holds_handOut.1 h with h | ⟨rfl, hi⟩
        · exact (heard i d h).imp id Or.inr
        · exact Or.inr (Or.inl ⟨_, List.mem_cons_self, rfl, hi⟩)
      · cases List.mem_singleton.1 ha
        exact ⟨ne, fun i hi => holds_handOut.2 (Or.inr ⟨rfl, hi⟩)⟩

/-! ## No pull is forgotten -/

/-- **4.** -/
theorem pulls_kept : PullsKept := by
  intro q e c notArrange h
  cases e with
  | arrange a => exact absurd rfl (notArrange a)
  | cap cap => exact Or.inl (h.resolve_right fun ⟨_, _, _, e⟩ => nomatch e)
  | add items interactive => exact Or.inl (h.resolve_right fun ⟨_, _, _, e⟩ => nomatch e)
  | result i => exact Or.inl (h.resolve_right fun ⟨_, _, _, e⟩ => nomatch e)
  | again i => exact Or.inl (h.resolve_right fun ⟨_, _, _, e⟩ => nomatch e)
  | answerHeld pace =>
    exact answerAll_keeps_pulls pace q.held _ c
      (Or.inr (h.resolve_right fun ⟨_, _, _, e⟩ => nomatch e))
  | pull d on names pace =>
    have h : c ∈ q.held.map (·.1) ∨ c = d := h.imp id fun ⟨_, _, _, e⟩ => by cases e; rfl
    rcases step_pull q d on names pace with e | ⟨_, e⟩ <;> rw [e] <;> dsimp only
    · left
      by_cases any : q.held.any (·.1 = d) = true
      · rw [ite_eq_left any]
        have keep : (q.held.map fun h => if h.1 = d then (d, on) else h).map (·.1) =
            q.held.map (·.1) := by
          rw [List.map_map]
          refine List.map_congr_left fun x _ => ?_
          simp only [Function.comp]
          split
          · rename_i e; exact e.symm
          · rfl
        show c ∈ (q.held.map fun h => if h.1 = d then (d, on) else h).map (·.1)
        rw [keep]
        rcases h with h | rfl
        · exact h
        · simpa using any
      · rw [ite_eq_right any]
        simpa using h
    · by_cases same : c = d
      · exact Or.inr ⟨_, List.mem_cons_self, same.symm⟩
      · left
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 (h.resolve_right same)
        refine List.mem_map.2 ⟨x, ?_, rfl⟩
        exact (List.mem_eraseP_of_neg (by simpa using same)).2 hx

/-! ## Each pull held has a reason -/

/-- A copy for which nothing is chosen has a reason to wait. -/
theorem reason_of_choose_nil {q : Queue} {c : Copy} {pace : Option Nat}
    (h : q.choose c pace = []) : q.reason c := by
  unfold Queue.choose at h
  dsimp only at h
  split at h
  · rename_i limit
    exact limit.imp id Or.inl
  · refine Or.inr (Or.inr ?_)
    split at h
    · rename_i none
      refine ⟨none, ?_⟩
      split at h
      · rename_i has
        obtain ⟨e, he, hc⟩ := List.any_eq_true.1 has
        exact Or.inl ⟨e.1, e.2, he, by simpa using hc⟩
      · rename_i has
        right
        have h := eq_nil_of_take_eq_nil one_le_batch (eq_nil_of_mergeSort_eq_nil h)
        intro e he
        have hc : c ∉ e.2.holders := fun hc => has (List.any_eq_true.2 ⟨e, he, by simpa using hc⟩)
        refine Decidable.byContradiction fun n => ?_
        have : e.1 ∈ q.others c := by
          simp only [Queue.others, List.mem_map, List.mem_mergeSort, List.mem_filter]
          exact ⟨e, ⟨he, decide_eq_true ⟨hc, n⟩⟩, rfl⟩
        rw [h] at this
        cases this
    · rename_i some
      have h := eq_nil_of_take_eq_nil one_le_batch h
      obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ some
      have : i ∈ q.urgent.filter (· ∈ q.free) ++ q.free.filter (· ∉ q.urgent) := by
        simp only [List.mem_append, List.mem_filter, decide_eq_true_eq]
        by_cases u : i ∈ q.urgent
        · exact Or.inl ⟨u, hi⟩
        · exact Or.inr ⟨hi, u⟩
      rw [h] at this
      cases this

theorem atCap_handOut {q : Queue} {c : Copy} {items : List Nat} (h : q.atCap = true) :
    (q.handOut c items).atCap = true := by
  have cap : (q.handOut c items).cap = q.cap := rfl
  unfold Queue.atCap at h ⊢
  rw [cap]
  cases e : q.cap with
  | none => simp [e] at h
  | some cap =>
    simp only [e, decide_eq_true_eq, Queue.handOut, List.length_append, List.length_map] at h ⊢
    omega

theorem atEach_handOut {q : Queue} {c d : Copy} {items : List Nat} (h : q.atEach d = true) :
    (q.handOut c items).atEach d = true := by
  have each : (q.handOut c items).each = q.each := rfl
  unfold Queue.atEach at h ⊢
  rw [each]
  cases e : q.each with
  | none => simp [e] at h
  | some each =>
    simp only [e, decide_eq_true_eq, ← List.countP_eq_length_filter] at h ⊢
    refine Nat.le_trans h ?_
    simp only [Queue.handOut, List.countP_append, List.countP_map]
    refine Nat.le_trans (List.countP_mono_left fun e _ he => ?_) (Nat.le_add_right _ _)
    simp only [Function.comp, decide_eq_true_eq] at he ⊢
    split
    · exact mem_holders_to.2 (Or.inl he)
    · exact he

/-- A reason to wait stays one when another copy is given what is chosen for it. -/
theorem reason_handOut {q : Queue} {c d : Copy} {pace : Option Nat} (h : q.reason d) :
    (q.handOut c (q.choose c pace)).reason d := by
  rcases h with h | h | ⟨none, h⟩
  · exact Or.inl (atCap_handOut h)
  · exact Or.inr (Or.inl (atEach_handOut h))
  · refine Or.inr (Or.inr ⟨by simp [Queue.handOut, none], ?_⟩)
    rcases h with ⟨i, h⟩ | h
    · exact Or.inl ⟨i, holds_handOut.2 (Or.inl h)⟩
    · refine Or.inr fun e he => ?_
      rcases mem_out_handOut he with ⟨o, ho, ⟨_, e'⟩ | ⟨_, e'⟩⟩ | ⟨hi, new, _⟩
      · rw [e']
        exact ⟨(h _ ho).1, beside_to (h _ ho).2⟩
      · rw [e']
        exact h _ ho
      · rcases mem_choose hi with hi | ⟨_, hi⟩
        · rw [none] at hi
          cases hi
        · exact absurd hi new

theorem answerAll_reason (pace : Copy → Option Nat) (held : List (Copy × Option Nat)) (q : Queue)
    (h : ∀ h ∈ q.held, q.reason h.1) :
    ∀ h ∈ (q.answerAll pace held).1.held, (q.answerAll pace held).1.reason h.1 := by
  induction held generalizing q with
  | nil => exact h
  | cons x held ih =>
    obtain ⟨c, on⟩ := x
    unfold Queue.answerAll
    rcases give_eq q c (pace c) with ⟨nil, e⟩ | ⟨_, e⟩ <;> rw [e] <;> dsimp only
    · refine ih { q with held := q.held ++ [(c, on)] } fun x hx => ?_
      rcases List.mem_append.1 hx with hx | hx
      · exact h x hx
      · cases List.mem_singleton.1 hx
        exact reason_of_choose_nil nil
    · exact ih _ fun x hx => reason_handOut (h x hx)

/-- **5.** -/
theorem held_for_a_reason : HeldForAReason := fun q pace =>
  answerAll_reason pace q.held { q with held := [] } fun _ h => nomatch h

/-- **5, where items are free.** -/
theorem none_waits_beside_free_items : NoneWaitsBesideFreeItems := by
  intro q pace free h hh
  rcases held_for_a_reason q pace h hh with r | r | r
  · exact Or.inl r
  · exact Or.inr r
  · exact absurd r.1 free

end Spec
