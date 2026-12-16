---
"@moonshot-ai/acp-server": patch
"@moonshot-ai/klient": patch
"@moonshot-ai/agent-core-v2": patch
"@moonshot-ai/core": patch
---

Track queued ACP prompts and steering through native 2.10.1 turn events. Preserve ordered usage during deferred launches, cancel standalone steering turns and keep shared turns running when only a steering request is aborted. Share tool result storage between truncation and micro-compaction.
