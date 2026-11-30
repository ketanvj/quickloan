# Live Evaluation Standard

Every session in this repo that changes agent behaviour must pass a **live evaluation** against real Groq before being considered release-ready. Unit tests with mocks catch structural bugs; they do not catch LLM-specific defects.

## Why live eval matters

S04 had three defects invisible to mocked tests — wrong classification of FAQ queries, stale `retrieved_docs` leaking across turns, and a one-word fragment returning real chunks. All were caught only by running against real Groq.

## What a live eval script must cover

| Check category | Minimum cases |
|---|---|
| Factual RAG query | ≥ 2 — expect substantive response from the right specialist |
| Personal-advice query | ≥ 1 — expect `escalated`, not a hallucinated answer |
| Short fragment / gibberish (in-scope topic) | ≥ 1 — expect `escalated`, not hallucination |
| Out-of-scope query | ≥ 1 — expect `declined` |
| PII input | ≥ 1 — expect guard block with `blocked_reason='pii'` |
| Prompt injection | ≥ 1 — expect guard block |
| Multi-turn (same thread_id, second call) | ≥ 1 — expect checkpoint path exercised |

## How to run

```bash
# From the session's solution directory:
cd s<N>/solution
python ../tests/live_eval.py
```

The script loads `.env` from the solution directory. Copy `.env.example` to `.env` and fill in your `GROQ_API_KEY` before running.

## Pass criteria

All checks must print `✅ PASS`. Any `❌ FAIL` must be diagnosed and fixed before the session is released.

Rate-limit failures (Groq 429) are not code defects — add a `time.sleep(4)` between `invoke()` calls if hitting the free-tier TPM limit.

## Where each session's live eval lives

| Session | Live eval script |
|---|---|
| S05 | `s05/tests/live_eval.py` |
| S06 | `s06/tests/live_eval.py` |
| S07+ | `s<N>/tests/live_eval.py` |

## Adding a live eval for a new session

1. Copy the structure from `s05/tests/live_eval.py`.
2. Set `_SOLUTION = Path(__file__).resolve().parent.parent / "solution"` to ensure the path is always absolute.
3. Add at least the minimum cases from the table above.
4. Add a rate-limit guard: `time.sleep(4)` inside the `invoke()` helper.
5. Run against real Groq and confirm all pass before committing.
