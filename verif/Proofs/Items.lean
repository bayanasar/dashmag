import Proofs.Lemmas
import Spec.Statements

/-!
# Nothing is lost, and what is out is out to a copy

Both are read off what holds of every queue that is reached, `Queue.Sound`.
-/

namespace Spec

/-- What holds of a queue that events allowed may come to, `wants` being the
items that want a result. -/
structure Queue.Sound (q : Queue) (wants : Nat → Prop) : Prop where
  lost : ∀ i, wants i ↔ i ∈ q.free ∨ q.isOut i
  apart : ∀ i, i ∈ q.free → ¬q.isOut i
  free : q.free.Pairwise (· < ·)
  urgent : q.urgent.Pairwise (· < ·)
  keys : q.keys.Nodup
  out : ∀ e ∈ q.out, e.2.holders ≠ [] ∧ ∀ c ∈ e.2.holders, c ∈ q.copies
  held : ∀ h ∈ q.held, h.1 ∈ q.copies

/-- Which pulls are held says nothing of the items. -/
theorem Queue.Sound.with_held {q : Queue} {wants : Nat → Prop} (s : q.Sound wants)
    {held : List (Copy × Option Nat)} (h : ∀ h ∈ held, h.1 ∈ q.copies) :
    Queue.Sound { q with held } wants :=
  { s with held := h }

theorem Queue.Sound.handOut {q : Queue} {wants : Nat → Prop} {c : Copy} {items : List Nat}
    (s : q.Sound wants) (hc : c ∈ q.copies) (nodup : items.Nodup)
    (sub : ∀ i ∈ items, i ∈ q.free ∨ q.isOut i) : (q.handOut c items).Sound wants where
  lost i := by
    have hf : i ∈ (q.handOut c items).free ↔ i ∈ q.free ∧ i ∉ items := by simp [Queue.handOut]
    rw [s.lost, isOut_handOut, hf]
    have := sub i
    grind
  apart i hi := by
    have hf : i ∈ q.free ∧ i ∉ items := by simpa [Queue.handOut] using hi
    rw [isOut_handOut]
    exact fun h => h.elim (s.apart i hf.1) hf.2
  free := s.free.filter _
  urgent := s.urgent
  keys := by
    rw [keys_handOut]
    refine List.nodup_append.2 ⟨s.keys, nodup.sublist List.filter_sublist, ?_⟩
    intro a ha b hb e
    exact (by simpa using (List.mem_filter.1 hb).2 : b ∉ q.keys) (e ▸ ha)
  out e he := by
    show _ ∧ ∀ d ∈ _, d ∈ q.copies
    rcases mem_out_handOut he with ⟨o, ho, ⟨_, e'⟩ | ⟨_, e'⟩⟩ | ⟨_, _, e'⟩
    · rw [e']
      refine ⟨List.ne_nil_of_mem (mem_holders_to.2 (Or.inr rfl)), fun d hd => ?_⟩
      rcases mem_holders_to.1 hd with hd | rfl
      · exact (s.out _ ho).2 d hd
      · exact hc
    · rw [e']
      exact s.out _ ho
    · rw [e']
      exact ⟨List.cons_ne_nil _ _, fun d hd => List.mem_singleton.1 hd ▸ hc⟩
  held := s.held

/-- What is chosen for a copy of the arrangement may be handed to it. -/
theorem Queue.Sound.handOut_choose {q : Queue} {wants : Nat → Prop} {c : Copy} (s : q.Sound wants)
    (hc : c ∈ q.copies) (pace : Option Nat) : (q.handOut c (q.choose c pace)).Sound wants :=
  s.handOut hc (choose_nodup (nodup_of_increasing s.free) (nodup_of_increasing s.urgent) s.keys)
    fun _ hi => (mem_choose hi).imp id (·.2)

theorem Queue.Sound.letGo {q : Queue} {wants : Nat → Prop} (s : q.Sound wants) (c : Copy)
    (names : List Nat) : (q.letGo c names).Sound wants where
  lost i := by
    rw [s.lost]
    constructor
    · rintro (h | h)
      · exact Or.inl (mem_free_letGo.2 (Or.inl h))
      · exact letGo_loses_none h
    · rintro (h | h)
      · exact (mem_free_letGo.1 h).imp id fun ⟨o, ho, _⟩ => ⟨o, ho⟩
      · rw [isOut_iff_mem_keys] at h ⊢
        exact Or.inr (keys_letGo_sublist.subset h)
  apart i h := letGo_not_both s.keys (s.apart i) h
  free := putAll_increasing s.free
  urgent := s.urgent
  keys := s.keys.sublist keys_letGo_sublist
  out e he := by
    obtain ⟨o, ho, ⟨_, e'⟩ | ⟨e', ne⟩⟩ := mem_out_letGo he
    · rw [e']
      exact s.out _ ho
    · refine ⟨ne, fun d hd => ?_⟩
      rw [e'] at hd
      exact (s.out _ ho).2 d (List.mem_filter.1 hd).1
  held := s.held

theorem Queue.Sound.name {q : Queue} {wants : Nat → Prop} {c : Copy} (s : q.Sound wants)
    (hc : c ∈ q.copies) (i : Nat) : (Queue.name c q i).Sound wants := by
  have same : (Queue.name c q i).copies = q.copies ∧ (Queue.name c q i).held = q.held ∧
      (Queue.name c q i).urgent = q.urgent := by
    unfold Queue.name
    split <;> exact ⟨rfl, rfl, rfl⟩
  have isOut : ∀ j, (Queue.name c q i).isOut j ↔ q.isOut j ∨ (j = i ∧ i ∈ q.free) := by
    intro j
    rw [isOut_iff_mem_keys, isOut_iff_mem_keys, keys_name]
    split <;> simp_all
  refine ⟨fun j => ?_, fun j hj => ?_, ?_, same.2.2 ▸ s.urgent, ?_, fun e he => ?_, ?_⟩
  · rw [s.lost, isOut, mem_free_name]
    grind
  · have := s.apart j
    rw [mem_free_name] at hj
    rw [isOut]
    grind
  · unfold Queue.name
    split
    · exact s.free.filter _
    · exact s.free
  · rw [keys_name]
    split
    · rename_i h
      refine List.nodup_append.2 ⟨s.keys, by simp, ?_⟩
      intro a ha b hb e
      cases List.mem_singleton.1 hb
      exact s.apart _ h (isOut_iff_mem_keys.2 (e ▸ ha))
    · exact s.keys
  · rw [same.1]
    rcases mem_out_name he with h | ⟨_, ⟨o, ho, e'⟩ | e'⟩
    · exact s.out e h
    · rw [e']
      refine ⟨List.ne_nil_of_mem (mem_holders_to.2 (Or.inr rfl)), fun d hd => ?_⟩
      rcases mem_holders_to.1 hd with hd | rfl
      · exact (s.out _ ho).2 d hd
      · exact hc
    · rw [e']
      exact ⟨List.cons_ne_nil _ _, fun d hd => List.mem_singleton.1 hd ▸ hc⟩
  · rw [same.1, same.2.1]
    exact s.held

theorem Queue.Sound.hear {q : Queue} {wants : Nat → Prop} {c : Copy} (s : q.Sound wants)
    (hc : c ∈ q.copies) (names : List Nat) : (q.hear c names).Sound wants := by
  refine (hear_induction (P := fun q' => q'.Sound wants ∧ c ∈ q'.copies) ⟨s.letGo c names, hc⟩
    (fun q' i _ h => ⟨h.1.name h.2 i, ?_⟩) fun q' n h => ⟨{ h.1 with }, h.2⟩).1
  unfold Queue.name
  split <;> exact h.2

theorem Queue.Sound.pull {q : Queue} {wants : Nat → Prop} {c : Copy} (s : q.Sound wants)
    (hc : c ∈ q.copies) (on : Option Nat) (names : List Nat) (pace : Option Nat) :
    (q.pull c on names pace).1.Sound wants := by
  have t := s.hear hc names
  have hc' : c ∈ (q.hear c names).copies := by
    rw [copies_hear]
    exact hc
  unfold Queue.pull
  rcases give_eq (q.hear c names) c pace with ⟨_, e⟩ | ⟨_, e⟩ <;> rw [e] <;> dsimp only
  · split
    · refine t.with_held fun h hh => ?_
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hh
      split
      · exact hc'
      · exact t.held x hx
    · refine t.with_held fun h hh => ?_
      rcases List.mem_append.1 hh with hh | hh
      · exact t.held h hh
      · exact List.mem_singleton.1 hh ▸ hc'
  · exact (t.handOut_choose hc' pace).with_held fun h hh => t.held h (List.mem_of_mem_eraseP hh)

theorem Queue.Sound.answerAll {wants : Nat → Prop} (pace : Copy → Option Nat)
    (held : List (Copy × Option Nat)) {q : Queue} (s : q.Sound wants)
    (h : ∀ h ∈ held, h.1 ∈ q.copies) : (q.answerAll pace held).1.Sound wants := by
  induction held generalizing q with
  | nil => exact s
  | cons x held ih =>
    obtain ⟨c, on⟩ := x
    have hc : c ∈ q.copies := h _ List.mem_cons_self
    have h' : ∀ h ∈ held, h.1 ∈ q.copies := fun x hx => h x (List.mem_cons_of_mem _ hx)
    unfold Queue.answerAll
    rcases give_eq q c (pace c) with ⟨_, e⟩ | ⟨_, e⟩ <;> rw [e] <;> dsimp only
    · refine ih (s.with_held fun x hx => ?_) h'
      rcases List.mem_append.1 hx with hx | hx
      · exact s.held x hx
      · exact List.mem_singleton.1 hx ▸ hc
    · exact ih (s.handOut_choose hc _) h'

theorem Queue.Sound.add {q : Queue} {wants : Nat → Prop} (s : q.Sound wants) {items : List Nat}
    (new : ∀ i ∈ items, ¬q.isOut i) (interactive : Bool) :
    (q.add items interactive).Sound fun i => wants i ∨ i ∈ items where
  lost i := by
    show _ ↔ i ∈ putAll items q.free ∨ q.isOut i
    rw [mem_putAll, s.lost]
    grind
  apart i hi := (mem_putAll.1 hi).elim (new i) (s.apart i)
  free := putAll_increasing s.free
  urgent := by
    show (if interactive then putAll items q.urgent else q.urgent).Pairwise (· < ·)
    split
    · exact putAll_increasing s.urgent
    · exact s.urgent
  keys := s.keys
  out := s.out
  held := s.held

/-- Taking `i` from those out takes that item, and no other. -/
theorem isOut_without {q q' : Queue} {i j : Nat} (h : q'.out = q.out.filter (·.1 ≠ i)) :
    q'.isOut j ↔ q.isOut j ∧ j ≠ i := by
  simp [Queue.isOut, h]

theorem Queue.Sound.result {q : Queue} {wants : Nat → Prop} (s : q.Sound wants) (i : Nat) :
    (q.result i).Sound fun j => wants j ∧ j ≠ i where
  lost j := by
    have hf : j ∈ (q.result i).free ↔ j ∈ q.free ∧ j ≠ i := by simp [Queue.result]
    rw [s.lost, hf, isOut_without (q := q) (q' := q.result i) rfl]
    grind
  apart j hj h := s.apart j (List.mem_filter.1 hj).1 ((isOut_without (q := q) (q' := q.result i) rfl).1 h).1
  free := s.free.filter _
  urgent := s.urgent.filter _
  keys := s.keys.sublist (List.filter_sublist.map _)
  out e he := s.out e (List.mem_filter.1 he).1
  held := s.held

theorem Queue.Sound.again {q : Queue} {wants : Nat → Prop} (s : q.Sound wants) (i : Nat) :
    (q.again i).Sound fun j => wants j ∨ j = i where
  lost j := by
    show _ ↔ j ∈ put i q.free ∨ _
    rw [s.lost, mem_put, isOut_without (q := q) (q' := q.again i) rfl]
    grind
  apart j hj h := by
    have h := (isOut_without (q := q) (q' := q.again i) rfl).1 h
    exact (mem_put.1 hj).elim h.2 fun hj => s.apart j hj h.1
  free := put_increasing s.free
  urgent := s.urgent
  keys := s.keys.sublist (List.filter_sublist.map _)
  out e he := s.out e (List.mem_filter.1 he).1
  held := s.held

theorem Queue.Sound.arrange {q : Queue} {wants : Nat → Prop} (s : q.Sound wants) {a : Arrangement}
    (sub : ∀ i ∈ a.interactive, i ∈ a.items) : (q.arrange a).Sound fun i => i ∈ a.items where
  lost i := by
    have hi : i ∈ putAll a.interactive (putAll a.items []) ↔ i ∈ a.items := by
      have := sub i
      simp only [mem_putAll]
      grind
    have ho : (q.arrange a).isOut i → i ∈ a.items := fun ⟨_, ho⟩ => hi.1 (mem_out_arrange ho).1
    rw [mem_free_arrange, hi]
    grind
  apart i hi := (mem_free_arrange.1 hi).2
  free := (putAll_increasing (putAll_increasing List.Pairwise.nil)).filter _
  urgent := putAll_increasing List.Pairwise.nil
  keys := s.keys.sublist keys_arrange_sublist
  out e he := by
    obtain ⟨_, ne, o, _, e'⟩ := mem_out_arrange he
    refine ⟨ne, fun c hc => ?_⟩
    rw [e'] at hc
    show c ∈ a.copies
    simpa using (List.mem_filter.1 hc).2
  held := by
    intro h hh
    cases hh

theorem sound_of_reached {q : Queue} {wants : Nat → Prop} (r : Reached q wants) :
    q.Sound wants := by
  induction r with
  | start =>
    refine ⟨fun i => ?_, ?_, List.Pairwise.nil, List.Pairwise.nil, List.nodup_nil, ?_, ?_⟩ <;>
      simp [Queue.isOut]
  | @step q wants e _ ok s =>
    cases e with
    | arrange a => exact s.arrange ok
    | cap cap => exact { s with }
    | pull c on names pace =>
      have := s.pull ok on names pace
      unfold Queue.step
      dsimp only
      split <;> rename_i e <;> rw [e] at this <;> exact this
    | add items interactive => exact s.add ok interactive
    | result i => exact s.result i
    | again i => exact s.again i
    | answerHeld pace =>
      exact Queue.Sound.answerAll pace q.held (s.with_held fun _ h => nomatch h) s.held

/-- **1.** -/
theorem nothing_lost : NothingLost := fun _ _ r =>
  have s := sound_of_reached r
  ⟨s.lost, fun i h => s.apart i h.1 h.2, nodup_of_increasing s.free, s.keys⟩

/-- **2.** -/
theorem out_to_a_copy : OutToACopy := fun _ _ r => (sound_of_reached r).out

end Spec
