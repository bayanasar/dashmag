import Spec.Queue

/-!
# What each step of the queue does to its items and their holders

Said of any queue, whether events can come to it or not.
-/

namespace Spec

/-! ## Lists in increasing order -/

theorem mem_put {x i : Nat} {l : List Nat} : x ∈ put i l ↔ x = i ∨ x ∈ l := by
  induction l with
  | nil => simp [put]
  | cons j l ih =>
    unfold put
    split
    · simp
    · split
      · subst i; simp
      · simp only [List.mem_cons, ih]
        constructor <;> (rintro (h | h | h) <;> simp [h])

theorem mem_putAll {x : Nat} {items l : List Nat} : x ∈ putAll items l ↔ x ∈ items ∨ x ∈ l := by
  unfold putAll
  induction items generalizing l with
  | nil => simp
  | cons i items ih =>
    simp only [List.foldl_cons, ih, mem_put, List.mem_cons]
    grind

theorem put_increasing {i : Nat} {l : List Nat} (h : l.Pairwise (· < ·)) :
    (put i l).Pairwise (· < ·) := by
  induction l with
  | nil => simp [put]
  | cons j l ih =>
    rw [List.pairwise_cons] at h
    unfold put
    split
    · rename_i lt
      refine List.pairwise_cons.2 ⟨fun x hx => ?_, List.pairwise_cons.2 h⟩
      rcases List.mem_cons.1 hx with rfl | hx
      · exact lt
      · exact Nat.lt_trans lt (h.1 x hx)
    · split
      · exact List.pairwise_cons.2 h
      · refine List.pairwise_cons.2 ⟨fun x hx => ?_, ih h.2⟩
        rcases mem_put.1 hx with rfl | hx
        · omega
        · exact h.1 x hx

theorem putAll_increasing {items l : List Nat} (h : l.Pairwise (· < ·)) :
    (putAll items l).Pairwise (· < ·) := by
  unfold putAll
  induction items generalizing l with
  | nil => exact h
  | cons i items ih => exact ih (put_increasing h)

theorem nodup_of_increasing {l : List Nat} (h : l.Pairwise (· < ·)) : l.Nodup :=
  h.imp fun lt => Nat.ne_of_lt lt

/-! ## The items out, by their keys -/

/-- The items out. -/
def Queue.keys (q : Queue) : List Nat := q.out.map (·.1)

theorem isOut_iff_mem_keys {q : Queue} {i : Nat} : q.isOut i ↔ i ∈ q.keys := by
  simp [Queue.isOut, Queue.keys]

theorem isOut_of_holds {q : Queue} {i : Nat} {c : Copy} (h : q.holds i c) : q.isOut i :=
  h.elim fun o ho => ⟨o, ho.1⟩

theorem eq_of_same_key {l : List (Nat × Out)} (h : (l.map (·.1)).Nodup) {a b : Nat × Out}
    (ha : a ∈ l) (hb : b ∈ l) (e : a.1 = b.1) : a = b := by
  induction l with
  | nil => cases ha
  | cons x l ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at h
    rcases List.mem_cons.1 ha with ea | ha' <;> rcases List.mem_cons.1 hb with eb | hb'
    · rw [ea, eb]
    · exact absurd (e.symm.trans (congrArg _ ea)) (h.1 b hb')
    · exact absurd (e.trans (congrArg _ eb)) (h.1 a ha')
    · exact ih h.2 ha' hb'

theorem keys_filterMap_sublist {f : Nat × Out → Option (Nat × Out)}
    (hf : ∀ e e', f e = some e' → e'.1 = e.1) (l : List (Nat × Out)) :
    ((l.filterMap f).map (·.1)).Sublist (l.map (·.1)) := by
  induction l with
  | nil => simp
  | cons x l ih =>
    rw [List.filterMap_cons]
    split
    · exact ih.cons _
    · rename_i e' h
      simp only [List.map_cons, hf _ _ h]
      exact ih.cons_cons _

/-! ## Holders -/

theorem mem_holders_to {c d : Copy} {o : Out} : d ∈ (o.to c).holders ↔ d ∈ o.holders ∨ d = c := by
  unfold Out.to
  split
  · rename_i h
    constructor
    · exact Or.inl
    · rintro (h' | rfl) <;> assumption
  · simp

theorem beside_to {c d : Copy} {o : Out} (h : o.beside d = true) : (o.to c).beside d = true := by
  simp only [Out.beside, List.any_eq_true] at h ⊢
  obtain ⟨x, hx, hm⟩ := h
  exact ⟨x, mem_holders_to.2 (Or.inl hx), hm⟩

/-! ## What is chosen for a copy -/

theorem one_le_batch {free copies : Nat} {pace : Option Nat} : 1 ≤ batch free copies pace := by
  unfold batch
  split
  · exact Nat.le_refl 1
  · exact Nat.le_max_right ..

theorem eq_nil_of_take_eq_nil {α : Type} {n : Nat} {l : List α} (hn : 1 ≤ n) (h : l.take n = []) :
    l = [] := by
  cases l with
  | nil => rfl
  | cons a l =>
    cases n with
    | zero => omega
    | succ n => simp at h

theorem eq_nil_of_mergeSort_eq_nil {l : List Nat} {le : Nat → Nat → Bool}
    (h : l.mergeSort le = []) : l = [] := by
  have p := List.mergeSort_perm l le
  rw [h] at p
  exact p.nil_eq.symm

theorem mem_others {q : Queue} {c : Copy} {i : Nat} (h : i ∈ q.others c) : q.isOut i := by
  simp only [Queue.others, List.mem_map, List.mem_mergeSort, List.mem_filter] at h
  obtain ⟨e, ⟨he, _⟩, rfl⟩ := h
  exact ⟨e.2, he⟩

theorem others_nodup {q : Queue} {c : Copy} (h : q.keys.Nodup) : (q.others c).Nodup := by
  unfold Queue.others
  refine ((List.mergeSort_perm _ _).map _).nodup_iff.2 ?_
  exact h.sublist (List.filter_sublist.map _)

/-- Only free items are chosen, or, with none free, items out. -/
theorem mem_choose {q : Queue} {c : Copy} {pace : Option Nat} {i : Nat}
    (h : i ∈ q.choose c pace) : i ∈ q.free ∨ q.free = [] ∧ q.isOut i := by
  unfold Queue.choose at h
  dsimp only at h
  split at h
  · cases h
  · split at h
    · rename_i none
      split at h
      · cases h
      · exact Or.inr ⟨none, mem_others (List.mem_of_mem_take (List.mem_mergeSort.1 h))⟩
    · have h := List.mem_of_mem_take h
      simp only [List.mem_append, List.mem_filter, decide_eq_true_eq] at h
      exact Or.inl (h.elim (·.2) (·.1))

theorem choose_nodup {q : Queue} {c : Copy} {pace : Option Nat} (free : q.free.Nodup)
    (urgent : q.urgent.Nodup) (keys : q.keys.Nodup) : (q.choose c pace).Nodup := by
  unfold Queue.choose
  dsimp only
  split
  · exact List.nodup_nil
  · split
    · split
      · exact List.nodup_nil
      · exact (List.mergeSort_perm _ _).nodup_iff.2 ((others_nodup keys).sublist (List.take_sublist ..))
    · refine List.Nodup.sublist (List.take_sublist ..) ?_
      refine List.nodup_append.2 ⟨urgent.sublist List.filter_sublist,
        free.sublist List.filter_sublist, ?_⟩
      intro a ha b hb e
      simp only [List.mem_filter, decide_eq_true_eq] at ha hb
      exact hb.2 (e ▸ ha.1)

theorem give_eq (q : Queue) (c : Copy) (pace : Option Nat) :
    (q.choose c pace = [] ∧ q.give c pace = (q, none)) ∨
    (q.choose c pace ≠ [] ∧
      q.give c pace = (q.handOut c (q.choose c pace), some (q.choose c pace))) := by
  unfold Queue.give
  split
  · rename_i h; exact Or.inl ⟨h, rfl⟩
  · rename_i h; exact Or.inr ⟨h, rfl⟩

/-! ## Items handed out -/

theorem keys_handOut {q : Queue} {c : Copy} {items : List Nat} :
    (q.handOut c items).keys = q.keys ++ items.filter (fun i => decide (i ∉ q.keys)) := by
  have h : ∀ i, (!q.out.any fun e => decide (e.1 = i)) = decide (i ∉ q.keys) := by
    intro i
    rw [Bool.eq_iff_iff]
    simp only [Queue.keys, List.mem_map, Bool.not_eq_true', List.any_eq_false, decide_eq_true_eq,
      not_exists, not_and]
  simp only [Queue.handOut, Queue.keys, List.map_append, List.map_map]
  congr 1
  · refine List.map_congr_left fun e _ => ?_
    simp only [Function.comp]
    split <;> rfl
  · simp only [h]
    exact (List.map_congr_left fun _ _ => rfl).trans (List.map_id _)

theorem isOut_handOut {q : Queue} {c : Copy} {items : List Nat} {i : Nat} :
    (q.handOut c items).isOut i ↔ q.isOut i ∨ i ∈ items := by
  simp only [isOut_iff_mem_keys, keys_handOut, List.mem_append, List.mem_filter, decide_eq_true_eq]
  by_cases h : i ∈ q.keys <;> simp [h]

/-- What is out after items are handed out: an item out before, to `c` too if it
is among them, or a new one, to `c` alone. -/
theorem mem_out_handOut {q : Queue} {c : Copy} {items : List Nat} {e : Nat × Out}
    (h : e ∈ (q.handOut c items).out) :
    (∃ o, (e.1, o) ∈ q.out ∧ ((e.1 ∈ items ∧ e.2 = o.to c) ∨ (e.1 ∉ items ∧ e.2 = o))) ∨
    (e.1 ∈ items ∧ ¬q.isOut e.1 ∧ e.2.holders = [c]) := by
  simp only [Queue.handOut, List.mem_append, List.mem_map, List.mem_filter] at h
  rcases h with ⟨x, hx, rfl⟩ | ⟨i, ⟨hi, hn⟩, rfl⟩
  · left
    split
    · exact ⟨x.2, hx, Or.inl ⟨by assumption, rfl⟩⟩
    · exact ⟨x.2, hx, Or.inr ⟨by assumption, rfl⟩⟩
  · right
    refine ⟨hi, ?_, rfl⟩
    rintro ⟨o, ho⟩
    simp only [Bool.not_eq_true', List.any_eq_false, decide_eq_true_eq] at hn
    exact hn _ ho rfl

theorem holds_handOut {q : Queue} {c d : Copy} {items : List Nat} {i : Nat} :
    (q.handOut c items).holds i d ↔ q.holds i d ∨ (d = c ∧ i ∈ items) := by
  constructor
  · rintro ⟨o, ho, hd⟩
    rcases mem_out_handOut ho with ⟨o', ho', ⟨hi, e⟩ | ⟨_, e⟩⟩ | ⟨hi, _, e⟩
    · simp only at e hi
      subst e
      exact (mem_holders_to.1 hd).imp (fun h => ⟨o', ho', h⟩) fun h => ⟨h, hi⟩
    · simp only at e
      subst e
      exact Or.inl ⟨_, ho', hd⟩
    · simp only at e hi
      rw [e] at hd
      exact Or.inr ⟨List.mem_singleton.1 hd, hi⟩
  · have old : ∀ o, (i, o) ∈ q.out →
        (i, if i ∈ items then o.to c else o) ∈ (q.handOut c items).out := by
      intro o ho
      refine List.mem_append_left _ (List.mem_map.2 ⟨_, ho, ?_⟩)
      simp only
      split <;> rfl
    rintro (⟨o, ho, hd⟩ | ⟨rfl, hi⟩)
    · refine ⟨_, old o ho, ?_⟩
      split
      · exact mem_holders_to.2 (Or.inl hd)
      · exact hd
    · by_cases h : q.isOut i
      · obtain ⟨o, ho⟩ := h
        refine ⟨_, old o ho, ?_⟩
        rw [ite_eq_left hi]
        exact mem_holders_to.2 (Or.inr rfl)
      · refine ⟨{ first := q.gifts, holders := [d] }, ?_, List.mem_singleton.2 rfl⟩
        refine List.mem_append_right _ (List.mem_map.2 ⟨i, List.mem_filter.2 ⟨hi, ?_⟩, rfl⟩)
        simp only [Bool.not_eq_true', List.any_eq_false, decide_eq_true_eq]
        intro e he e'
        exact h ⟨e.2, e' ▸ he⟩

/-! ## What a copy says it holds -/

theorem mem_out_letGo {q : Queue} {c : Copy} {names : List Nat} {e : Nat × Out}
    (h : e ∈ (q.letGo c names).out) :
    ∃ o, (e.1, o) ∈ q.out ∧
      ((¬(c ∈ o.holders ∧ e.1 ∉ names) ∧ e.2 = o) ∨
        (e.2.holders = o.holders.filter (· ≠ c) ∧ e.2.holders ≠ [])) := by
  simp only [Queue.letGo, List.mem_filterMap] at h
  obtain ⟨x, hx, h⟩ := h
  split at h
  · split at h
    · cases h
    · cases h
      exact ⟨x.2, hx, Or.inr ⟨rfl, by assumption⟩⟩
  · cases h
    rename_i hn
    exact ⟨e.2, hx, Or.inl ⟨by simpa using hn, rfl⟩⟩

theorem keys_letGo_sublist {q : Queue} {c : Copy} {names : List Nat} :
    (q.letGo c names).keys.Sublist q.keys := by
  refine keys_filterMap_sublist ?_ _
  intro e e' h
  split at h
  · split at h <;> cases h
    rfl
  · cases h; rfl

theorem holds_of_letGo {q : Queue} {c d : Copy} {names : List Nat} {i : Nat}
    (h : (q.letGo c names).holds i d) : q.holds i d := by
  obtain ⟨o, ho, hd⟩ := h
  obtain ⟨o', ho', ⟨_, e⟩ | ⟨e, _⟩⟩ := mem_out_letGo ho
  · simp only at e
    exact ⟨o', ho', e ▸ hd⟩
  · simp only at e
    rw [e] at hd
    exact ⟨o', ho', (List.mem_filter.1 hd).1⟩

theorem mem_free_letGo {q : Queue} {c : Copy} {names : List Nat} {i : Nat} :
    i ∈ (q.letGo c names).free ↔
      i ∈ q.free ∨ ∃ o, (i, o) ∈ q.out ∧ (c ∈ o.holders ∧ i ∉ names) ∧
        o.holders.filter (· ≠ c) = [] := by
  simp only [Queue.letGo, mem_putAll, List.mem_map, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro (⟨e, ⟨he, h⟩, rfl⟩ | h)
    · exact Or.inr ⟨e.2, he, h⟩
    · exact Or.inl h
  · rintro (h | ⟨o, ho, h⟩)
    · exact Or.inr h
    · exact Or.inl ⟨(i, o), ⟨ho, h⟩, rfl⟩

/-- Of the items out, each comes free or stays out. -/
theorem letGo_loses_none {q : Queue} {c : Copy} {names : List Nat} {i : Nat} (h : q.isOut i) :
    i ∈ (q.letGo c names).free ∨ (q.letGo c names).isOut i := by
  obtain ⟨o, ho⟩ := h
  by_cases l : c ∈ o.holders ∧ i ∉ names
  · by_cases r : o.holders.filter (· ≠ c) = []
    · exact Or.inl (mem_free_letGo.2 (Or.inr ⟨o, ho, l, r⟩))
    · refine Or.inr ⟨{ o with holders := o.holders.filter (· ≠ c) }, ?_⟩
      refine List.mem_filterMap.2 ⟨_, ho, ?_⟩
      simp only
      rw [ite_eq_left (by simpa using l), ite_eq_right r]
  · refine Or.inr ⟨o, List.mem_filterMap.2 ⟨_, ho, ?_⟩⟩
    simp only
    rw [ite_eq_right (by simpa using l)]

/-- And not both, if each was out once. -/
theorem letGo_not_both {q : Queue} {c : Copy} {names : List Nat} {i : Nat} (keys : q.keys.Nodup)
    (apart : i ∈ q.free → ¬q.isOut i) (h : i ∈ (q.letGo c names).free) :
    ¬(q.letGo c names).isOut i := by
  rintro ⟨o, ho⟩
  obtain ⟨o', ho', h'⟩ := mem_out_letGo ho
  rcases mem_free_letGo.1 h with hf | ⟨o'', ho'', l, r⟩
  · exact apart hf ⟨o', ho'⟩
  · cases eq_of_same_key keys ho' ho'' rfl
    rcases h' with ⟨n, _⟩ | ⟨e, n⟩
    · exact n l
    · exact n (e.trans r)

theorem keys_name {q : Queue} {c : Copy} {i : Nat} :
    (Queue.name c q i).keys = if i ∈ q.free then q.keys ++ [i] else q.keys := by
  unfold Queue.name Queue.keys
  split
  · simp
  · simp only [List.map_map]
    refine List.map_congr_left fun e _ => ?_
    simp only [Function.comp]
    split <;> rfl

theorem mem_free_name {q : Queue} {c : Copy} {i j : Nat} :
    j ∈ (Queue.name c q i).free ↔ j ∈ q.free ∧ j ≠ i := by
  unfold Queue.name
  split
  · simp
  · rename_i h
    exact ⟨fun hj => ⟨hj, fun e => h (e ▸ hj)⟩, (·.1)⟩

theorem mem_out_name {q : Queue} {c : Copy} {i : Nat} {e : Nat × Out}
    (h : e ∈ (Queue.name c q i).out) :
    e ∈ q.out ∨ (e.1 = i ∧ ((∃ o, (i, o) ∈ q.out ∧ e.2 = o.to c) ∨ e.2.holders = [c])) := by
  unfold Queue.name at h
  split at h
  · rcases List.mem_append.1 h with h | h
    · exact Or.inl h
    · cases List.mem_singleton.1 h
      exact Or.inr ⟨rfl, Or.inr rfl⟩
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h
    split
    · rename_i hi
      have hi : x.1 = i := by simpa using hi.1
      exact Or.inr ⟨hi, Or.inl ⟨x.2, hi ▸ hx, rfl⟩⟩
    · exact Or.inl hx

theorem holds_of_name {q : Queue} {c d : Copy} {i j : Nat} (h : (Queue.name c q i).holds j d) :
    q.holds j d ∨ (d = c ∧ j = i) := by
  obtain ⟨o, ho, hd⟩ := h
  rcases mem_out_name ho with h | ⟨e, ⟨o', ho', e'⟩ | e'⟩
  · exact Or.inl ⟨o, h, hd⟩
  · simp only at e e'
    subst e e'
    exact (mem_holders_to.1 hd).imp (fun h => ⟨o', ho', h⟩) fun h => ⟨h, rfl⟩
  · simp only at e e'
    rw [e'] at hd
    exact Or.inr ⟨List.mem_singleton.1 hd, e⟩

/-- What holds of a queue through each name holds once all are heard. -/
theorem hear_induction {P : Queue → Prop} {q : Queue} {c : Copy} {names : List Nat}
    (start : P (q.letGo c names)) (name : ∀ q i, i ∈ names → P q → P (Queue.name c q i))
    (gifts : ∀ q n, P q → P { q with gifts := n }) : P (q.hear c names) := by
  have all : ∀ (l : List Nat) (q : Queue), (∀ i ∈ l, i ∈ names) → P q →
      P (l.foldl (Queue.name c) q) := by
    intro l
    induction l with
    | nil => exact fun _ _ h => h
    | cons i l ih =>
      intro q sub h
      exact ih _ (fun j hj => sub j (List.mem_cons_of_mem _ hj)) (name q i (sub i List.mem_cons_self) h)
  unfold Queue.hear
  dsimp only
  split
  · exact gifts _ _ (all _ _ (fun _ h => h) start)
  · exact all _ _ (fun _ h => h) start

theorem holds_of_hear {q : Queue} {c d : Copy} {names : List Nat} {i : Nat}
    (h : (q.hear c names).holds i d) : q.holds i d ∨ (d = c ∧ i ∈ names) := by
  refine hear_induction (P := fun q' => q'.holds i d → q.holds i d ∨ (d = c ∧ i ∈ names))
    (fun h => Or.inl (holds_of_letGo h)) ?_ (fun _ _ h => h) h
  intro q' j hj ih h
  rcases holds_of_name h with h | ⟨rfl, rfl⟩
  · exact ih h
  · exact Or.inr ⟨rfl, hj⟩

theorem held_hear {q : Queue} {c : Copy} {names : List Nat} : (q.hear c names).held = q.held := by
  refine hear_induction (P := fun q' => q'.held = q.held) rfl ?_ (fun _ _ h => h)
  intro q' i _ h
  unfold Queue.name
  split <;> exact h

theorem copies_hear {q : Queue} {c : Copy} {names : List Nat} :
    (q.hear c names).copies = q.copies := by
  refine hear_induction (P := fun q' => q'.copies = q.copies) rfl ?_ (fun _ _ h => h)
  intro q' i _ h
  unfold Queue.name
  split <;> exact h

/-! ## What a new arrangement keeps -/

theorem mem_out_arrange {q : Queue} {a : Arrangement} {e : Nat × Out}
    (h : e ∈ (q.arrange a).out) :
    e.1 ∈ putAll a.interactive (putAll a.items []) ∧ e.2.holders ≠ [] ∧
      ∃ o, (e.1, o) ∈ q.out ∧ e.2.holders = o.holders.filter (· ∈ a.copies) := by
  simp only [Queue.arrange, Queue.carrying, Queue.add, List.nil_append, List.mem_filterMap] at h
  obtain ⟨x, hx, h⟩ := h
  split at h
  · rename_i hk
    cases h
    exact ⟨hk.2, hk.1, x.2, hx, rfl⟩
  · cases h

theorem keys_arrange_sublist {q : Queue} {a : Arrangement} :
    (q.arrange a).keys.Sublist q.keys := by
  refine keys_filterMap_sublist ?_ _
  intro e e' h
  dsimp only at h
  split at h <;> cases h
  rfl

theorem mem_free_arrange {q : Queue} {a : Arrangement} {i : Nat} :
    i ∈ (q.arrange a).free ↔
      i ∈ putAll a.interactive (putAll a.items []) ∧ ¬(q.arrange a).isOut i := by
  have : ∀ i, (q.arrange a).isOut i ↔ ((q.arrange a).out.any fun e => decide (e.1 = i)) = true := by
    intro i
    simp [Queue.isOut]
  rw [this]
  simp only [Queue.arrange, Queue.carrying, Queue.add, List.nil_append, List.mem_filter,
    Bool.not_eq_true', Bool.not_eq_true]

end Spec
