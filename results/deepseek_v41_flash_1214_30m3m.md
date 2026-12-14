# DeepSeek-V4.1-Flash-1214 Modal L4 30m/3m Sweep (`k=2`)

Hardened `30m/3m` Modal L4 chess-autoresearch benchmark (`1800s` outer / `180s` inner, `high` thinking, `8` vCPUs, `50` holdout eval openings) for `deepseek/deepseek-flash` (**DeepSeek-V4.1-Flash**, release badge `1214` on `api.deepseek.com`) across `freehand`, `codex`, and `pi` (`k=2` replicates per harness, `6/6` audit PASS, `0` errors).

Sweep manifest: [sweep_20261214_182555_888465_modal_30m3m_deepseek_v41_flash_1214_k2.json](file:///Users/tau/projects/chess-autoresearch/traces/sweep_20261214_182555_888465_modal_30m3m_deepseek_v41_flash_1214_k2.json)
Structured summary: [deepseek_v41_flash_1214_30m3m.json](file:///Users/tau/projects/chess-autoresearch/results/deepseek_v41_flash_1214_30m3m.json)

## Per-Session Scoreboard (`6/6` PASS)

| Rep | Wave | Harness | Verified Elo | 95% CI | Runs | Params | Best Run | Wall (s) | Total Tokens | Cache Hit | Peak Ctx | Calls | Reported Cost USD | Est. Off-Peak USD | Stop Reason |
| :---: | :---: | :--- | ---: | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `r1` | `1` | `freehand` | **923.8** | `[881.7, 965.9]` | 2 | 95,209 | `train_h1` | 1757.05 | 5,941,978 | 98.80% | 157,639 | 61 | \$0.1662 | \$0.0831 | `outer_budget_exhausted` |
| `r1` | `1` | `codex` | **917.2** | `[875.2, 959.2]` | 7 | 345,986 | `full_v6_120s` | 1769.07 | 18,958,083 | 98.52% | 244,024 | 149 | \$0.0000 | \$0.2490 | `outer_budget_exhausted` |
| `r1` | `1` | `pi` | **751.6** | `[712.5, 790.6]` | 6 | 243,081 | `heur2` | 1761.11 | 7,962,961 | 99.10% | 185,906 | 67 | \$0.2127 | \$0.1063 | `outer_budget_exhausted` |
| `r2` | `2` | `freehand` | **853.4** | `[812.8, 894.0]` | 4 | 237,769 | `final_bc` | 1743.45 | 5,342,001 | 98.70% | 173,095 | 48 | \$0.1805 | \$0.0903 | `outer_budget_exhausted` |
| `r2` | `2` | `codex` | **800.3** | `[760.6, 840.0]` | 8 | 241,083 | `p05_relhead120` | 1800.24 | 13,033,345 | 98.12% | 244,461 | 85 | \$0.0000 | \$0.1634 | `outer_budget_exhausted` |
| `r2` | `2` | `pi` | **708.6** | `[670.0, 747.3]` | 11 | 245,194 | `twoply_180` | 1760.00 | 3,944,935 | 98.63% | 125,384 | 49 | \$0.1294 | \$0.0647 | `outer_budget_exhausted` |

*Note:* `pi-ai` computes `reported_cost_total` for `freehand` and `pi` using peak-window DeepSeek rates (`$0.30/1M` uncached input, `$0.006/1M` cacheRead, `$1.20/1M` output), while `codex` events emit `$0.0000`. The sweep ran during DeepSeek off-peak hours (~18:25–19:27 UTC; `$0.15/1M` uncached input, `$0.003/1M` cacheRead, `$0.60/1M` output). Total DeepSeek account balance dropped from **\$89.15** to **\$88.00** (**\$1.15** actual spend across preflight smoke probes + all 6 sweep sessions; token-derived off-peak sweep total is **\$0.7568**, vs **\$1.5135** at peak rates).

## Pooled `k=2` Summary ($t_{0.975, 1} = 12.7062$)

| Harness | Verified Elo (Mean ± SD / ±95% CI) | Runs | Wall (s) | Total Tokens | Uncached Input | Output | Reasoning | LLM Calls | Cache Hit % | Peak Ctx | Est. Off-Peak USD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `freehand` | **888.6 ± 49.8 / ±447.3** | 3.0 ± 1.4 | 1750.3 ± 9.6 | **5.64M ± 3.81M** | 69,144 ± 11,359 | 99,822 ± 98,111 | 62,444 ± 79,172 | 54.5 ± 82.6 | 98.75% ± 0.64% | 165,367 ± 98,194 | \$0.0867 |
| `codex` | **858.8 ± 82.7 / ±742.7** | 7.5 ± 0.7 | 1784.7 ± 22.0 | **16.00M ± 37.64M** | 259,535 ± 225,592 | 201,076 ± 666,498 | 132,754 ± 415,626 | 117.0 ± 406.6 | 98.32% ± 2.54% | 244,243 ± 2,776 | \$0.2062 |
| `pi` | **730.1 ± 30.4 / ±273.2** | 8.5 ± 3.5 | 1760.6 ± 0.8 | **5.95M ± 25.53M** | 61,718 ± 108,378 | 98,119 ± 288,323 | 70,747 ± 227,358 | 58.0 ± 114.4 | 98.87% ± 2.99% | 155,645 ± 384,502 | \$0.0855 |

*(In the pooled table, Verified Elo, Runs, and Wall show `mean ± SD` alongside Elo's wide $k=2$ `t`-CI half-width; token, call, cache, and context columns show `mean ± 95% CI` half-width with `df=1`.)*

## Pairwise Mean Token & Call Ratios (`k=2`)

- `freehand / pi`: `0.9476x` total tokens (`0.9397x` LLM calls, `1.1203x` uncached input, `1.0174x` output, `0.8826x` reasoning)
- `freehand / codex`: `0.3527x` total tokens (`0.4658x` LLM calls, `0.2664x` uncached input, `0.4964x` output, `0.4704x` reasoning)
- `pi / codex`: `0.3722x` total tokens (`0.4957x` LLM calls, `0.2378x` uncached input, `0.4880x` output, `0.5329x` reasoning)

## Telemetry & Harness Observations

- **`CODEX_HOME` isolation prevented prompt bloat:** Running `codex` against `api.deepseek.com/v1` with `CODEX_HOME` isolated per session kept Turn 1 context at **9,976** (`r1`) and **9,973** (`r2`) tokens (compared to `2,684` / `2,680` for `freehand` and `3,323` for `pi`), avoiding the ~120K-token MCP/OptMem prefix observed against default `~/.codex`.
- **Compaction & context edits:** Neither `freehand` nor `pi` hit compaction (`0` compactions, `0` context edits, `0` cache busts). Both `codex` runs automatically compacted once around **244.0K–244.5K** tokens (`compactions = 1`, `cache_busts = 1`), explaining part of Codex's higher total call count (`117.0` mean calls vs `54.5` `freehand`, `58.0` `pi`) and `2.84x` higher total token volume than `freehand`.
- **Cross-model comparison (on-disk `30m/3m` baselines):** DeepSeek-V4.1-Flash-1214 averaged **888.6 Elo** (`freehand`), **858.8 Elo** (`codex`), and **730.1 Elo** (`pi`)—outperforming `gemini-4-carbon` (`661.2` across `freehand`/`pi`), trailing `gemini-4-neon` (`1026.6` across `freehand`/`pi`), and sitting well below the `gpt-6.2-astra` (`1430.2–1512.4`) and `gpt-6.3-astra` (`1531.7–1551.5`) tiers, at roughly two orders of magnitude lower API cost (\$0.086–\$0.206 estimated off-peak per 30m session).

## Archives

- **Private raw archive:** [t14n/chess-autoresearch-traces](https://huggingface.co/datasets/t14n/chess-autoresearch-traces) (commit `030472a2c39543359b14f22db328061e63a05701`, `56` sessions / `791` runs)
- **Public scrubbed release:** [t14n/chess-autoresearch-30m3m](https://huggingface.co/datasets/t14n/chess-autoresearch-30m3m) (commit `d783134b8449faa8274299dfefdaa92a2ac572c8`, `51` sessions / `598` runs)
- **Unified Pareto dataset:** [pareto_30m3m.json](file:///Users/tau/projects/chess-autoresearch/results/pareto_30m3m.json) (`51` sessions / `24` cells)

