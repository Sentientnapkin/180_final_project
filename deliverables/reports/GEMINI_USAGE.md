# Gemini (paid API) usage ledger

**Policy (user, 2026-12-08):** no Gemini or other paid-API calls without the user's explicit OK. Log every approved call here.
Key file: `/data/backups/rganapa/Sebastian/.secrets/gemini.env`. Wrapper: `visual_experiments/track_a/wave3_5/gemini/gm.sh`.
Nothing in `180_final_project/scripts`, `football/` or `frontier_r2/` references either one.

| date (UTC) | run | model | calls | images | video s | tokens | source |
|---|---|---|---|---|---|---|---|
| 2026-12-08 04:20–05:10 | probes (free tier, mostly blocked) | various | ~25 failed or tiny | 0 | 0 | – | GEMINI.md |
| 2026-12-08 ~05:10 | fallback anatomy call | gemini-3.6-flash | 1 | 0 | 0 | 2,618 | GEMINI.md |
| 2026-12-08 05:15 | plan_gemini (analysis ×2 + anatomy) | gemini-3.8-flash | 3 | 0 | 0 | 5,733 | wave3_5/gemini/plan_gemini/metrics.json |
| 2026-12-08 05:17 | run49 keyframes (2 rounds) | nano-banana-2.1 | 6 | 6 | 0 | 46,196 | wave3_5/gemini/run49/metrics.json |
| 2026-12-08 05:17–05:48 | run81 keyframes (3 rounds) + 9 video segments | nano-banana-2.1 + omni-1.2-flash | 17 | 8 | 27 | 66,020 + 191,892 | wave3_5/gemini/run81/metrics.json |

**Billed totals:** 26 calls, 14 images, 27 s of Omni video and about 310k tokens. The video segments are probably the largest cost.
The exact dollar amount is only available in the Google AI Studio / Cloud billing console.

No calls since 05:48 UTC on 2026-12-08.
