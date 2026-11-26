# Feasibility test: map formation and ARC-AGI-3 in two 27B models

One-day sense check for a BlueDot Rapid Grant application, run on 2026-11-25 on one A100 80GB. This is not a statistical test. Brief: `CLAUDE.md`. Code: `src/`, `arc/`. Settings: `configs/`. Raw outputs: `results/`.

## Prediction (recorded before any ARC-AGI-3 game was played)

Recorded 2026-11-25T16:41:25Z. Neither 27B model had been probed and no ARC-AGI-3 game had been played by either model.

> Of Qwen/Qwen3.5-27B and Qwen/Qwen3.8-27B, the model with the higher map-formation score (ΔR²_NTP on Wing at the selected layer, computed under the honest protocol) will complete more levels, or, if levels are tied, use fewer actions per completed level, on the chosen ARC-AGI-3 game, averaged over seeds. A difference smaller than the run-to-run range across seeds counts as unresolved, not as support. If neither model passes the convergence gate, this is reported and the game is still run.

The game is chosen by a one-seed screen of Qwen3.5-27B before either model's map-formation score is known to the ARC runs. The rule above does not depend on which model scores higher.

## Summary

| | Qwen/Qwen3.5-27B | Qwen/Qwen3.8-27B |
|---|---|---|
| Convergence gate, Wing (k_eff, t ∈ [15k, 20k)) | pass (6.7) | pass (6.5) |
| Convergence gate, Arch | pass (11.4) | pass (8.3) |
| **Map-formation score: ΔR²_NTP on Wing** | **+0.132** | **+0.131** |
| ΔR²_NTP on Arch | +0.127 | +0.098 |
| ΔR²_0HMM, Wing / Arch | +0.002 / +0.062 | +0.003 / +0.032 |
| ARC-AGI-3 sb26, levels completed per seed (mean) | 1, 0, 1 (0.67 of 8) | 3, 1, 4 (2.67 of 8) |
| Actions per completed level (mean over completed levels) | 23 (range 18–28, 2 levels) | 30 (range 14–84, 8 levels) |

1. **The measure can be computed under the honest protocol.** Both models pass the convergence gate on both processes, in every sequence. All controls behave as expected: shuffled-belief R² is ≤ 0, and the NTP baseline is identical for both models because it depends only on the sequences.
2. **Does it differ between the two models?** Barely on Wing, clearly on Arch. On Wing, Qwen3.5-27B scores higher in 7 of 8 paired outer folds, by a mean of 0.001. Both models are at the ceiling: the NTP baseline is 0.864, so ΔR²_NTP cannot exceed 0.136. On Arch, Qwen3.5-27B scores higher in 8 of 8 folds, by a mean of 0.029 (fold range 0.003 to 0.042).
3. **Does its ordering match the ARC-AGI-3 ordering?** No. Qwen3.8-27B, the model with the lower map-formation score, completed more levels on average (2.67 vs 0.67 of 8; seed ranges 1–4 vs 0–1). The ranges meet at 1 level, so under the pre-set rule the difference is formally unresolved, but it points against the prediction.

## What was run

- **Models.**
  - `Qwen/Qwen3.5-27B`, revision `81a287ca484a5e71148f5beb7f367bb5286d70f9`.
  - `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
  - Pipeline check: `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
  - All three are `Qwen3_5ForConditionalGeneration` (hybrid Gated DeltaNet + attention, 3:1). Only the text decoder was used.
- **Hardware and precision.** One NVIDIA A100 80GB PCIe (vast.ai), BF16 throughout. Probing used Hugging Face transformers 5.24.1 with flash-linear-attention 0.6.0. ARC serving used vLLM 0.17.2rc1, the harness's pinned version. Both models ran on the same GPU, at the same precision, with the same software, one after the other.
- **Processes.** Wing (α = 0.98, x = 0.4) is primary and Arch (α = 0.99) is secondary, both from `cmlib/hmm.py`.
  - Sequences: 8 true-HMM sequences per process (seeds 0–7) and 8 matched 0-HMM sequences (seeds 100–107), at N = 20,000 symbols.
  - Alphabet: A = {" F", " Q", " V"} (Qwen token ids 426, 1167, 629), preceded by `<|endoftext|>` (248044).
- **Residual stream.** Row 0 is the token embeddings and row l+1 is the output of block l, captured with forward hooks.
  - Rows 0–63 match `output_hidden_states` exactly.
  - The last `output_hidden_states` entry is the output after the final norm, so the hooked row 64 is the raw residual stream instead.
  - Every 4th row (0, 4, …, 64) was cached at every position in t ∈ [15000, 20000), plus every 50th position for t < 15000.
- **Probes.**
  - Nested leave-one-sequence-out ridge, with per-feature standardisation and λ = c·n_train for c ∈ {1e-5 … 10}.
  - The layer and λ are chosen by inner leave-one-sequence-out CV on the 7 training sequences only.
  - Targets: belief, 50-step windowed symbol frequency, and shuffled belief.
  - ΔR²_NTP subtracts the same nested probe fitted from the exact next-token probabilities.
  - ΔR²_0HMM subtracts the same nested probe fitted on the 0-HMM sequences, scored against the HMM's belief function.

## Pipeline check (Qwen3.5-9B, Wing)

| quantity | Balcells et al. (2026) | this pipeline |
|---|---|---|
| converged restricted KL, nats | about 0.009–0.018 | 0.0164 (t ∈ [15k, 20k)) |
| peak probe R², OLS, random split within each sequence | 0.83–0.99 | 0.951 |

Both numbers reproduce, so the 27B runs went ahead. Under the same Balcells protocol, Arch on the 9B gives a peak OLS R² of only 0.117. Min-norm OLS is unstable when the training rows (4,000) are fewer than the dimensions (4,096), as the 1B stress test found. On the 27B models (5,120 dimensions) the same protocol gives 0.904 and 0.843 on Arch.

### Convergence gate (restricted KL in nats, mean over 8 sequences)

| model | process | [100,1k) | [1k,5k) | [5k,10k) | [10k,15k) | [15k,20k) | off-alphabet mass, [15k,20k) | k_eff, [15k,20k) | gate (k_eff ≥ 2) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (pipeline check) | Wing | 0.0291 | 0.0158 | 0.0148 | 0.0150 | 0.0164 | 0.0009 | 4.5 | pass |
| Qwen3.5-9B (pipeline check) | Arch | 0.0419 | 0.0285 | 0.0237 | 0.0209 | 0.0207 | 0.0019 | 7.8 | pass |
| Qwen3.5-27B | Wing | 0.0108 | 0.0065 | 0.0060 | 0.0055 | 0.0056 | 0.0004 | 6.7 | pass |
| Qwen3.5-27B | Arch | 0.0259 | 0.0167 | 0.0144 | 0.0129 | 0.0122 | 0.0009 | 11.4 | pass |
| Qwen3.8-27B | Wing | 0.0273 | 0.0122 | 0.0076 | 0.0066 | 0.0062 | 0.0006 | 6.5 | pass |
| Qwen3.8-27B | Arch | 0.0727 | 0.0458 | 0.0262 | 0.0210 | 0.0190 | 0.0018 | 8.3 | pass |

k-HMM baselines on the same sequences, [15k,20k): Wing: k=0 0.1110, k=1 0.0787, k=2 0.0527, k=4 0.0207, k=8 0.0031, k=16 0.0002; Arch: k=0 0.1042, k=1 0.0801, k=2 0.0626, k=4 0.0404, k=8 0.0198, k=16 0.0067

### Probes (t ∈ [15000, 20000), nested leave-one-sequence-out ridge; mean over 8 outer folds)

| model | process | selected row (of n_blocks) | belief R² (range over folds) | NTP → belief R² | ΔR²_NTP | 0-HMM belief R² | ΔR²_0HMM | 50-step window frequency R² | shuffled-belief R² | Balcells protocol peak OLS R² |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B (pipeline check) | Wing | 8 / 32 | 0.997 (0.996–0.997) | 0.864 | **+0.133** | 0.994 | +0.002 | 0.984 | -0.016 | 0.951 |
| Qwen3.5-9B (pipeline check) | Arch | 8 / 32 | 0.856 (0.837–0.878) | 0.756 | **+0.100** | 0.824 | +0.032 | 0.963 | -0.030 | 0.117 |
| Qwen3.5-27B | Wing | 16 / 64 | 0.996 (0.995–0.996) | 0.864 | **+0.132** | 0.993 | +0.002 | 0.977 | -0.022 | 0.992 |
| Qwen3.5-27B | Arch | 60 / 64 | 0.883 (0.869–0.901) | 0.756 | **+0.127** | 0.821 | +0.062 | 0.969 | -0.031 | 0.904 |
| Qwen3.8-27B | Wing | 16 / 64 | 0.995 (0.994–0.996) | 0.864 | **+0.131** | 0.992 | +0.003 | 0.986 | -0.020 | 0.989 |
| Qwen3.8-27B | Arch | 16 / 64 | 0.854 (0.836–0.878) | 0.756 | **+0.098** | 0.822 | +0.032 | 0.970 | -0.029 | 0.843 |

### Map-formation score (ΔR²_NTP on Wing; Arch alongside)

| model | Wing gate | Wing score | Arch gate | Arch ΔR²_NTP |
|---|---|---|---|---|
| Qwen3.5-9B (pipeline check) | pass | +0.133 | pass | +0.100 |
| Qwen3.5-27B | pass | +0.132 | pass | +0.127 |
| Qwen3.8-27B | pass | +0.131 | pass | +0.098 |


Probe R² over earlier context windows, at each model's modally selected row (sparse sample, every 50th position):

| model | process | [100,1k) | [1k,5k) | [5k,10k) | [10k,15k) |
|---|---|---|---|---|---|
| Qwen3.5-27B | Wing | 0.899 | 0.973 | 0.978 | 0.979 |
| Qwen3.5-27B | Arch | 0.376 | 0.775 | 0.819 | 0.831 |
| Qwen3.8-27B | Wing | 0.878 | 0.970 | 0.973 | 0.978 |
| Qwen3.8-27B | Arch | 0.071 | 0.663 | 0.704 | 0.711 |

![Wing belief simplex](results/figures/wing_simplex.png)
![R² and ΔR²_NTP by layer](results/figures/r2_by_layer.png)

### Reading the map-formation results

- **Wing is saturated.** Both 27B models and the 9B decode the Wing belief at R² ≥ 0.995, against an NTP ceiling of 0.864. ΔR²_NTP therefore sits at 0.131–0.133 for every model tested, with a maximum possible value of 0.136.
- **Wing does not separate history from structure.** ΔR²_0HMM on Wing is about 0.002 for every model: the Wing belief function is decoded just as well from i.i.d. sequences. On Wing, decodability reflects how well the model encodes recent symbol history, which i.i.d. sequences exercise just as much, rather than anything specific to the hidden structure. The pre-specified score does not separate these two models on Wing.
- **Arch separates the models, and in the same direction on every measure.** Qwen3.5-27B has higher belief R² (0.883 vs 0.854), higher ΔR²_NTP (+0.127 vs +0.098), higher ΔR²_0HMM (+0.062 vs +0.032) and better behavioural convergence (KL 0.012 vs 0.019; k_eff 11.4 vs 8.3). Its advantage is in late layers: it selects row 60 of 64, while Qwen3.8-27B selects row 16, and Qwen3.8-27B's belief R² declines with depth.
- **Frequency control.** The 50-step windowed frequency is decoded at R² 0.97–0.99 by every model, so the residual stream also carries recent symbol counts. This does not explain the belief result, because the NTP and 0-HMM controls are the stricter ones.

## ARC-AGI-3

- **Harness.** This is a frozen candidate: the M2 F1x stack, rebuilt locally. It consists of:
  - dfranzen's Duck-harness fork at the pinned submodule commit `10882e33`;
  - the F1x notebook's B1 overlay, whose hash checks pass;
  - the F1 sandbox stdlib preload, whose hash check also passes;
  - the F1x notebook's environment configuration, including a 132K context (116K input + 16K output), thinking on, temperature 0.7, top-p 0.95, top-k 20, and tool timeout 60 s.

  Only the served model changes between runs (see `arc/build_harness.py`, `arc/run_arc.sh` and `configs/arc.yaml`).
- **Input and budget.** Text only (ASCII board). Each game is capped at 150 actions and 300,000 generated tokens, identical for both models. Every Qwen3.5-27B run used all 150 actions without reaching the token cap; every Qwen3.8-27B run reached the token cap before 150 actions.
- **Games.** Public environment files were downloaded once with the API key. All play was offline, with no credentials in the solver or server processes.
- **Game choice.**
  - A one-pass screen of Qwen3.5-27B on sb26, ft09 and r11l was stopped after about 80 minutes for throughput reasons (see deviations).
  - By then sb26 had 1 of 8 levels cleared by step 117, ft09 had 0 of 6 by step 104, and r11l had 0 of 6 by step 73.
  - The pre-set rule ("≥ 1 level but not all") selected **sb26-7fbdac44**. On the same game, the Flash-Next incumbent (F1x screen-2) cleared 8 of 8 levels in 143 actions.

| model | seed (finish order) | levels completed (of 8) | actions | generated tokens | actions on completed levels (human baseline) | RHAE score |
|---|---|---|---|---|---|---|
| Qwen3.5-27B | 0 | 1 | 150 | 54730 | 28/18 | 1.15 |
| Qwen3.5-27B | 1 | 0 | 150 | 56602 | none | 0.00 |
| Qwen3.5-27B | 2 | 1 | 150 | 34319 | 18/18 | 2.78 |
| Qwen3.8-27B | 0 | 3 | 128 | 298569 | 14/18, 84/28, 15/18 | 13.40 |
| Qwen3.8-27B | 1 | 1 | 67 | 281911 | 20/18 | 2.25 |
| Qwen3.8-27B | 2 | 4 | 127 | 293187 | 46/18, 33/28, 15/18, 16/19 | 26.79 |

Wall-clock for 3 seeds (2 concurrent streams): Qwen3.5-27B 4,238 s; Qwen3.8-27B 24,047 s.

## Did the prediction hold?

**No.** The map-formation score favours Qwen3.5-27B: by +0.001 on Wing (7 of 8 folds; at the ceiling) and by +0.029 on Arch (8 of 8 folds). On sb26: Qwen3.8-27B, the model with the lower map-formation score, completed more levels on average (2.67 vs 0.67 of 8; seed ranges 1–4 vs 0–1). The ranges meet at 1 level, so under the pre-set rule the difference is formally unresolved, but it points against the prediction.

The budget differed in what bound it. Qwen3.5-27B used all 150 actions in every seed, with 34–57K generated tokens. Qwen3.8-27B generated about 8 times more tokens per action (2713 vs 324) and stopped at the 300K generated-token cap in every seed, after 128, 67, 127 actions. It completed more levels despite using fewer actions, so the token cap, not the action cap, limited it. Both caps were fixed before any run and are identical for both models. A run under an action-only budget was not done.

With two models, three seeds and one game, this outcome shows that the pipeline runs end to end. It is not evidence for or against the hypothesis.

## Deviations from the design in `CLAUDE.md`

1. **Hardware.** The brief assumed the Emory node (A100s for probing, H100s for vLLM). This study ran everything on one A100 80GB, one model at a time. Both models used the same GPU type, precision and software in each part, so the same-hardware requirement holds.
2. **ARC serving.** vLLM at BF16 on an A100, not FP8 on an H100. Identical for both models.
3. **Harness.** The brief names "the solver candidate Pranav used for his 22 admissible runs"; this could not be identified in the repository. The user chose to freeze the M2 F1x incumbent instead and swap only the model. Three things were not carried over:
   - REAP448 pruning, the MTP drafter and SGLang serving, which are all specific to Qwen3.8-Flash-Next;
   - priority scheduling, which is meaningless for a single game;
   - images: input is text only, as the brief requires, whereas F1x used images.

   `ARC3_WARMUP_ACTION_GAMES` was set to 0; it is a Kaggle keep-alive setting.
4. **Game screen.**
   - The screen used three concurrent streams. Their roughly 100K-token contexts overflowed the KV cache, the prefix-cache hit rate fell to 31%, and prefill dominated, so the screen was stopped at about 80 minutes rather than run to 150 actions.
   - The game was chosen on the partial screen. Of the screened games, sb26 was the only one that met the rule at that point.
   - All seed runs then used at most 2 concurrent streams (cache hit rate 93–96%), identically for both models.
   - The truncated screen pass is not counted as a seed.
5. **0-HMM control.** 8 sequences per process instead of the brief's minimum of 3, so the 0-HMM probe uses the same nested protocol and fold count as the true sequences.
6. **Start token.** Qwen defines no BOS token, so `<|endoftext|>` (248044) was used, as in the OLMo stress test.
7. **Seeds.** The ARC "seeds" are independent passes with stochastic sampling (temperature 0.7) and the vLLM server seed fixed at 0. They are not separately seeded RNG streams.
8. **Kernels.** `causal-conv1d` was not installed, so transformers used its reference PyTorch causal convolution, which is numerically equivalent. The 9B smoke test confirmed that log-probs match full HF logits to 1.4e-6.

## Limits

This is two models and one game. Three seeds per model gives a range, not a test. A difference between models smaller than the run-to-run range is unresolved. The map-formation score on Wing is at its ceiling for both models, so its ordering rests on a 0.001 difference. The Arch ordering is consistent across folds, but Arch is the secondary process. The two models also reason very differently: Qwen3.8-27B spent about 8 times more generated tokens per action, so on ARC the comparison mixes in reasoning length, which the map-formation measure does not capture.
