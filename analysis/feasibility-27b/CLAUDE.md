# Feasibility test: map formation and ARC-AGI-3 in two 27B models

Put this file at `analysis/feasibility-27b/CLAUDE.md` in a clone of Pranav Agrawal's repository, https://github.com/pranavagrawaI/ARC-AGI-3. Reuse the library and protocol from `analysis/cognitive-map-derisk/`; do not reimplement them.

## What this is

A one-day sense check for a BlueDot Rapid Grant application. It is **not** a statistical test. The aim is to show three things in two models of the same size:

1. The map-formation measure can be computed under an honest protocol.
2. It differs between the two models.
3. Its ordering matches their ordering on one ARC-AGI-3 game.

The results will fill placeholders in the application: model names, process, map-formation scores, and the ARC-AGI-3 result. Report what comes out, including results against the prediction and results where the measure fails its controls.

## Project context (short)

The project asks whether two neurocognitive correlates of human fluid intelligence have counterparts in language models that predict, and causally support, generalisation on ARC (Tenderra & Theves, 2025, 2026).

- **Map formation:** how well a model builds a representation of relational structure from piecemeal observation. In models, we decode the exact Bayesian belief state of a hidden Markov process from the residual stream after in-context predictions converge (Balcells et al., 2026; Shai et al., 2024).
- **Structure mapping:** out of scope for this test. See "Implications already known" below.

## Read first

1. `analysis/cognitive-map-derisk/summary.md` and `README.md`. This is Pranav's stress test of these measures on `allenai/OLMo-2-0425-1B`. Its protocol lessons apply here; its model-specific findings do not (see below).
2. `AGENTS.md` at the repository root, especially the section "Linear probing on synthetic sequences".
3. Balcells et al. (2026), arXiv:2609.17376, Appendix D.1, for the processes. `cmlib/hmm.py` already implements them.

## Lessons from the 1B stress test

The stress test used one 1B model with a 4,096-token context. Balcells et al. (2026) tested six models of 2B to 9B parameters (Qwen3.5-9B and 4B, Llama-3.1-8B, Llama-3.2-3B, Gemma-4-E4B and E2B) on 20,000-token sequences, and analysed positions from 15,000 onwards. Convergence took 5,000 to 10,000 tokens. The 1B model's failure to converge, and the failure of cross-alphabet transfer, may therefore reflect its size and short context. Retest both here; do not assume them. The lessons below are properties of the method, not of the model, and apply regardless.

- **Do not use Mess3 as the primary process.** Its emission matrix is invertible, so next-token probabilities determine the belief exactly (R² = 1.000). It cannot separate "belief" from "next-token prediction". Use **Wing** (3 states, 2 symbols) as primary and **Arch** (4 states, 3 symbols) as secondary. Run Mess3 only as a sanity check, if at all.
- **Never use random within-sequence splits.** They leak through temporal autocorrelation: a near-constant target reached R² 0.997. Use **cross-sequence splits** (leave-one-sequence-out).
- **Never use min-norm OLS.** Use ridge with **scale-normalised** nested cross-validation over λ. Standardise activations per layer, or scale the λ grid by layer, because the absolute grid drifted with depth.
- **Report surplus decodability, not raw R².** For every model, layer, and process, report:
  - ΔR²_NTP: activation probe minus a probe from the **exact next-token probabilities** to belief;
  - ΔR²_0HMM: belief R² on true sequences minus the same probe on matched **i.i.d. (0-HMM) control sequences**, scored against the same belief function.
- **Gate on behavioural convergence.** Compute restricted KL, renormalised over the alphabet tokens, against the optimal predictor and against the analytic k-HMM baselines. Report k_eff. Treat map formation as interpretable only where k_eff ≥ 2. A model that does not converge gets "no converged map" as its result, not a number.
- **Track off-alphabet probability mass.** At 1B it rose to 75–99% late in context. Report it per window.
- **Frequency control.** Use the 50-step **windowed** symbol frequency, not cumulative frequency.
- **Timing.** Exclude t < 100; the initial transient from π is shared across sequences. Keep the BOS token, since dropping it made KL worse.

## Design

### Pipeline check (do first)

Run `Qwen3.5-9B`, the main model in Balcells et al. (2026), on Wing at their main parametrisation (alpha = 0.98, x = 0.4). They report near-optimal converged KL (about 0.009 to 0.018 nats) and peak probe R² of 0.83 to 0.99 across processes and models, using OLS and a random split within each sequence. Reproduce their protocol once to confirm the pipeline matches theirs, then run the honest protocol below on the same activations. If their numbers cannot be reproduced, stop and report before the 27B runs.

### Models

Same size, different generation:

- Model A: `Qwen3.5-27B`
- Model B: `Qwen3.8-27B` (ARC-AGI-1 87.5%, ARC-AGI-2 42.4% on the ARC Prize leaderboard)
- Alternative to B: `Qwen3.6-27B`, the base model of the Tufa Labs "Duck" harness.

Verify the Hugging Face IDs and download sizes first. These models use a hybrid architecture (Gated DeltaNet plus attention). `cmlib/lm.py` is written for OLMo, so generalise its `load` and `run` to take a model ID. Read the residual stream with `output_hidden_states=True` in a recent `transformers`. Confirm the hidden-state indexing convention for these models (embeddings, then one entry after each block) and record it.

If the 27B models cannot run in time, fall back to `Qwen3.5-9B` against `Gemma-4-12B`. Note the size mismatch in the results.

### Hardware: the Emory node

The node has 4 × A100 and 3 × H100. Earlier work hit problems running across the two GPU types, so:

- **Never shard one model across GPU types.** Pin every job with `CUDA_VISIBLE_DEVICES` to GPUs of one type. Check the indices and memory first with `nvidia-smi --query-gpu=index,name,memory.total --format=csv`.
- All GPUs have 80 GB. A 27B model in BF16 needs about 54 GB of weights, so each model fits on a single GPU. Run each model's probing job on one A100.
- **The two models must run on the same GPU type and at the same precision** for each part of the test, so that hardware cannot explain a difference between them.
- **Probing:** BF16 with Hugging Face transformers, one model per GPU. The two models can run in parallel on two GPUs of the same type.
- **ARC-AGI-3:** serve each model with vLLM on its own **H100**. The A100 has no native FP8, so FP8 serving there would not match FP8 on an H100. Use the same precision for both models. If the harness needs more than one GPU per model, use same-type GPUs only.
- Limit CPU threads per job (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`). Pranav's first parallel launch thrashed the CPU, and those runs had to be discarded.

### Map-formation measure

1. **Sequences.** Generate Wing and Arch sequences with `cmlib` (`gen_seqs`) at N = 20,000 symbols, following Balcells et al.: at least 8 sequences per process for the true HMM, plus 3 matched 0-HMM control sequences. Use fixed seeds and log them.
2. **Tokenisation.** Use single space-prefixed letters, A = {F, Q, V}, as in the stress test. The token IDs in `cmlib/hmm.py` (`ALPHABETS`, `BOS_ID`, `SEP_ID`) are OLMo-specific: re-derive them from the Qwen tokeniser. Then run the tokenisation tests in `tests/test_core.py` and confirm the 1:1 symbol-to-token mapping.
3. **Forward passes.** Cache residual-stream activations in float16 under a git-ignored `cache/`. At 20,000 tokens and 27B scale, caching every layer at every position is too large (about 13 GB per sequence). Cache all positions from 15,000 onwards and every fourth layer, plus a sparse sample of earlier positions for the convergence trajectory.
4. **Convergence (gate).** For each process, report restricted KL, off-alphabet mass, and k_eff over the windows [100,1000), [1000,5000), [5000,10000), [10000,15000), and [15000,20000).
5. **Probes.** Run cross-sequence nested-CV ridge from activations to belief, one layer at a time, over t ≥ 15,000, following Balcells et al., or the converged window if that differs. Choose the best layer by inner validation, not on the test fold. Report:
   - belief R² at the selected layer, and the curve across layers;
   - ΔR²_NTP and ΔR²_0HMM;
   - the windowed-frequency control R² and a shuffled-target control R².
6. **Score.** The map-formation score for each model is **ΔR²_NTP on Wing at the selected layer**, reported only if the convergence gate passes. Report Arch alongside it.
7. **Figure.** Probe predictions against true beliefs for each model (Wing is 3 states, so a 2-simplex), plus R² and ΔR² by layer.

### ARC-AGI-3 game

- **Harness.** Use the solver candidate Pranav used for his 22 admissible runs on the 25 public games. Confirm with him which one it was, and its frozen configuration. The repository separates `arc-host/` (the environment side) from `solvers/`. Freeze one solver candidate and change only the model.
- **Input.** Text only (ASCII), with identical settings for both models.
- **Budget.** Fix the budget in actions, or in generated tokens, per game, not in wall-clock time. Use the same budget for both models. Record wall-clock time anyway.
- **Choice of game.** Pick one public game on which about 27B models complete some levels but not all. Pranav's run logs under `runs/` and `analysis/` should show which.
- **Runs.** Three seeds per model if time allows. The repository's "behavioural resolution band" concept applies: differences within run-to-run noise are unresolved, not wins.
- **Metrics.** Levels completed, and actions per completed level (RHAE if reported). Give the mean and range across seeds.
- `ARC_API_KEY` is needed. Ask Cole. Never pass it to the solver process.

### Prediction (record before running ARC)

Before running the ARC games, write the prediction in `results.md`, with a timestamp: the model with the higher map-formation score will complete more levels, or use fewer actions per level, on the chosen game. If neither model passes the convergence gate, say so and still run the game.

## Outputs

```
analysis/feasibility-27b/
  CLAUDE.md
  src/            # thin wrappers around ../cognitive-map-derisk/cmlib, generalised model loading
  configs/        # model IDs, GPU assignment, seeds, λ grid, ARC budget, solver candidate
  results/
    convergence.json
    probes.json
    arc.csv
    figures/
  results.md      # one-page summary
```

`results.md` should give:

- the exact model IDs, GPU types, and precision;
- the processes;
- the convergence gate result per model;
- the map-formation score with ΔR²_NTP, ΔR²_0HMM, and controls;
- the ARC result per model;
- whether the prediction held;
- every deviation from this design.

Keep it plain and factual. The numbers go into a grant application.

## Implications already known (for context, not to act on today)

On the 1B model, at a 4,096-token context and before convergence, the literal structure-mapping measure failed. This has not been tested at scale. A probe fixed in alphabet A did not transfer to alphabet B. Yet the belief geometry in B was as good as in A (linear CKA ≈ 0.94–0.99), sitting in a near-orthogonal subspace. Fine-tuning on A made transfer worse. Any later structure-mapping test should therefore use alignment-invariant geometry (CKA or Procrustes) and behavioural convergence speed-up, not a fixed probe. Do not run structure mapping in this test.

## Conventions

- Python 3.11 or later, with pinned dependencies. Set every random seed and log it.
- Run `pytest -q analysis/cognitive-map-derisk/tests/test_core.py` before any GPU work.
- Keep the two models' pipelines identical. Any difference between them must be a parameter in `configs/`.
- Write documentation in British English.
- Do not interpret the results beyond what two models and one game can support.

## References

Balcells, D., Lee, A. J., Rastogi, C., Riechers, P. M., Shai, A., & Poncini, X. (2026). *Large language models develop belief state geometry in-context* (arXiv:2609.17376). arXiv.

Shai, A., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). *Transformers represent belief state geometry in their residual stream* (arXiv:2405.15943). arXiv.

Tenderra, R., & Theves, S. (2025, 2026). [Full references in the project bibliography.]
