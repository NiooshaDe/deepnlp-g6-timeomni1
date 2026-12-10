# P2-02 · Remove the numbers: hypotheses (written before any run, 7 Dec)

Transform: `timeomni_t3.shared.remove_numbers` (levels `half` / `none`). It changes **only the
values**: the length sentences (`The input length is:N`, `totally N points`, `Historical N-hour`)
stay (option A; team decision pending). Checked on all 3,160 Task 1/2/4 questions: everything
outside the series is byte-for-byte identical, `half` keeps exactly the first `n // 2` values as
written, `none` leaves no series. Baselines: `p2-01-testset-analysis.md`.

## One sentence per task

- **Task 1 (scenario):** `half` drops a little (the stated length still points to the right
  option, but half a series can show a different range and trend), and `none` stays well above
  chance, near the length-only baseline (58 % ID / 54 % OOD), because the length sentence is kept.
- **Task 2 (causality):** `half` ≈ original (the "smaller mean = cause" rule gives the same answer
  on half a series in ~97 % of questions), and `none` falls to about chance or below.
- **Task 4 (decision):** `half` drops a little (only the first 24 of 48 hours), and `none` falls to
  about the price-rule baseline (≈ 32 %), i.e. close to chance.

## Both models

- TimeOmni-1 almost never refuses at `none`: in RL (paper Eq. 9, λ = 0.1) a well-formatted
  refusal earns only the format part, 0.1, while a guess earns 0.1 + 0.9 × P(correct)
  (e.g. 0.325 at chance on Task 1). Base Qwen refuses more often. Refusals are counted separately (P2-05).
