# Italian Language Purity, Glitch & Hallucination Benchmark (Debian 2× P4000)

- **Date:** 2026-12-09
- **Tool:** `tools/italian_bench.py` (16 Italian prompts: 8 tech/agent prose + 4 grounded QA + 4 unanswerable abstention traps)
- **Settings:** Production sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.06`, `repetition_penalty=1.0`, `ban_cjk=true`, `enable_thinking=false`).

## Side-by-Side Comparison (Debian)

| Model | Quant | Decode | Non-Latin (CJK) | Hybrid Glitches | EN Code-Switch / 1k words | Real Typos / Foreign Slips Observed | Max 4-gram Rep | Grounded QA | Abstention (No Hallucination) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`Qwen3.8-Flash-Next-Gyro-L`** | 3.25 bpw (TQP6/7) | 17.7 tok/s | **0** | **0** | **26.4** *(best)* | **None** (idiomatic IT: *smanettare, rompersi, debuggare*) | **0.0086** | **4/4** | **4/4** |
| **`Qwen4-35B-A3B-UD-Q8_K_XL`** | 8 bpw (Q8_0) | 35.8 tok/s | **0** | **0** | 33.8 | `dettti` (typo), `piùdenso` (fused), `déploiement` (French slip) | 0.0189 | **4/4** | **4/4** |
| **`Qwen4-35B-A3B-Gyro-M`** | 2.25 bpw (TQ2_T) | **37.7 tok/s** | **0** | **0** | 48.8 | `disysadmin` (fused), heavier EN tech phrases (*blast radius, privilege escalation*) | 0.0250 | **4/4** | **4/4** |

*(Ubuntu models `Qwen3.8-Flash-Next-Gyro-M` and `Qwen4-35B-A3B-UD-IQ4_XS` deferred because Ubuntu was actively serving a 137K-token live session.)*

## Takeaways
1. **`ban_cjk: true` + `min_p: 0.06` eliminated 100% of CJK leaks and camelCase hybrid glitches** across every model (0/16 prompts).
2. **All three models scored 4/4 grounded extraction and 4/4 abstention** (zero fabricated facts when information was missing from the Italian passage).
3. **Best natural Italian prose:** **`Qwen3.8-Flash-Next-Gyro-L`** (125B MoE) had the lowest English code-switching (`26.4 / 1k`), lowest repetition (`0.0086`), and zero typos or foreign slips.
4. **Best speed/RAM + solid Italian:** **`Qwen4-35B-A3B-Gyro-M`** (`37.7 tok/s`, `12.16 GiB` RSS @ 128K) matched 8-bit `UD-Q8_K_XL` on factual accuracy (`4/4` + `4/4`) and beat it on speed, with slightly more English IT anglicisms (`48.8` vs `33.8 / 1k`) and one fused-space typo (`disysadmin`). Even 8-bit `UD-Q8_K_XL` still slipped once into French (`déploiement`) at `temperature=1.0`, confirming those rare Romance-language slips are a base-model/temperature trait rather than purely 2bpw quantization noise.
