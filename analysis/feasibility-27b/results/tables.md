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
