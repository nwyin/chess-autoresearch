# GPT-6.3-Astra Modal L4 30m/3m Sweep (`k=3`)

Hardened `30m/3m` Modal L4 chess-autoresearch benchmark (`1800s` outer / `180s` inner, `high` thinking, `8` vCPUs, `50` holdout eval openings) for `openai-codex/gpt-6.3-astra` across `freehand`, `pi`, and `codex` (`k=3` replicates per harness, `9/9` audit PASS).

## Per-Session Scoreboard (`9/9` PASS)

| Rep | Harness | Verified Elo | 95% CI | Runs | Params | Best Run | Wall (s) | Total Tokens | Cache Hit | Peak Ctx | Calls | Cost USD | Stop Reason |
| :---: | :--- | ---: | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `r1` | `freehand` | **1600.7** | `[1558.1, 1643.3]` | 21 | 37,409 | `depth` | 1765.2 | 11,955,281 | 98.78% | 158,621 | 122 | $7.5082 | `outer_budget_exhausted` |
| `r1` | `codex` | **1535.8** | `[1492.5, 1579.1]` | 18 | 9,473 | `pressure` | 1781.8 | 16,047,820 | 99.20% | 156,788 | 154 | $0.0000 | `outer_budget_exhausted` |
| `r1` | `pi` | **1570.6** | `[1527.7, 1613.5]` | 11 | 41,537 | `regret` | 1778.8 | 11,082,900 | 99.07% | 118,116 | 145 | $6.7222 | `outer_budget_exhausted` |
| `r2` | `freehand` | **1525.9** | `[1482.5, 1569.4]` | 14 | 37,249 | `surge` | 1772.6 | 12,317,834 | 99.01% | 139,011 | 138 | $7.3573 | `outer_budget_exhausted` |
| `r2` | `codex` | **1581.6** | `[1538.8, 1624.3]` | 20 | 13,568 | `evolve` | 1777.8 | 13,039,279 | 99.15% | 142,463 | 147 | $0.0000 | `outer_budget_exhausted` |
| `r2` | `pi` | **1578.8** | `[1536.0, 1621.6]` | 14 | 28,960 | `risk` | 1779.2 | 10,812,555 | 99.06% | 106,787 | 160 | $6.4470 | `outer_budget_exhausted` |
| `r3` | `freehand` | **1481.4** | `[1437.2, 1525.5]` | 14 | 41,345 | `deeper` | 1768.9 | 11,771,546 | 98.99% | 136,194 | 137 | $7.1512 | `outer_budget_exhausted` |
| `r3` | `codex` | **1537.2** | `[1493.9, 1580.5]` | 29 | 7,809 | `guard` | 1783.2 | 25,258,220 | 99.42% | 184,189 | 218 | $0.0000 | `outer_budget_exhausted` |
| `r3` | `pi` | **1445.8** | `[1401.0, 1490.6]` | 14 | 12,043 | `patient` | 1782.6 | 15,713,738 | 99.25% | 126,073 | 194 | $8.7059 | `outer_budget_exhausted` |

## Pooled `k=3` Summary ($t_{0.975, 2} = 4.30265$)

| Harness | Total Tokens (Mean ± 95% CI) | $k=3$ CI (`[lo, hi]`) | CI HW vs $k=2$ | Uncached Input | Output | Reasoning | LLM Calls | Cache Hit % | Peak Ctx | Verified Elo (Mean ± 95% CI) | `gpt-6.2-astra` Mean |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `freehand` | **12.01M ± 0.69M** | `[11.32M, 12.71M]` | `0.300x` | 128,555 ± 35,661 | 39,292 ± 3,811 | 11,077 ± 1,112 | 132.3 ± 22.3 | 98.93% ± 0.32% | 144,609 ± 30,347 | **1536.0 ± 149.8** | 1430.2 |
| `pi` | **12.54M ± 6.84M** | `[5.69M, 19.38M]` | `3.985x` | 107,136 ± 22,448 | 36,942 ± 6,040 | 9,298 ± 2,870 | 166.3 ± 62.4 | 99.13% ± 0.27% | 116,992 ± 24,076 | **1531.7 ± 185.2** | 1512.4 |
| `codex` | **18.12M ± 15.81M** | `[2.30M, 33.93M]` | `0.827x` | 128,005 ± 43,019 | 40,008 ± 16,195 | 11,198 ± 3,790 | 173.0 ± 97.2 | 99.26% ± 0.36% | 161,147 ± 52,668 | **1551.5 ± 64.7** | 1439.4 |

## Pairwise Mean Token Ratios (`k=3`)

- `freehand / pi`: `0.958x` total tokens (`0.796x` LLM calls)
- `freehand / codex`: `0.663x` total tokens (`0.765x` LLM calls)
- `pi / codex`: `0.692x` total tokens (`0.962x` LLM calls)

## Archives

- **Private raw archive:** [t14n/chess-autoresearch-traces](https://huggingface.co/datasets/t14n/chess-autoresearch-traces) (commit `b3348c0d133bf7be0a7700abd016e1db10d26bc1`, `50` sessions / `753` runs)
- **Public scrubbed release:** [t14n/chess-autoresearch-30m3m](https://huggingface.co/datasets/t14n/chess-autoresearch-30m3m) (commit `b22122f056df40e9453455a671a63da61aec643d`, `45` sessions / `560` runs)
