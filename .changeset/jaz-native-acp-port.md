---
"@moonshot-ai/acp-server": patch
"@moonshot-ai/klient": patch
"@moonshot-ai/agent-core-v2": patch
"@moonshot-ai/core": patch
---

Port host prompt injection, queued ACP prompts, steering, per-turn usage, completed edit diffs and background task controls to the native 2.10 loop contracts. Project compacted tool results through the loop policy, retain full transcripts and read saved results from the host, with one-hour Kimi prompt caching.
