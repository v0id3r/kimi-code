# Jaz fork

This fork is upstream [kimi-code](https://github.com/MoonshotAI/kimi-code) 2.10.0 plus the patches
below. Each patch is either meant to go upstream or held as a temporary contract until the
upstream ACP surface covers it.

| Patch           | Where                                                              | What it changes                                                                                                                                       |
| --------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| ACP turn wiring | `packages/acp-server`, `packages/klient`                           | Steer waiters and queued prompt chaining settle through the `continuation` field on `turn.ended` (`'turn'` waits, anything else finishes the turn); per-turn usage slices, edit diffs in completed tool calls, detached background tasks with stop, and the work-state `stateUpdate` in `session_info_update` `_meta.jaz`. The klient contract exposes `task.started`/`task.terminated` and `stopReason` on `turn.ended`, which the core already emits. |
| Host prompt append | `packages/acp-server`, `packages/klient`, `packages/agent-core-v2` | Explicit session metadata appends host instructions to the main agent's model-facing prompt; native prompt snapshots and persisted profiles remain unchanged. |
| Micro-compaction | `packages/agent-core-v2`, `packages/core`                         | Old tool results become compact placeholders in the request projection while the transcript keeps the full text; one-hour prompt cache TTL in the Kimi provider protocol. |
| Read host fix   | `packages/agent-core-v2/src/agent/tools/os/read/readTool.ts`       | A Read of a saved tool-result path resolves on the agent's host.                                                                                      |
| Jaz releases    | `.github/workflows/jaz-release.yml`                                | Release assets (native bundles) upload per platform for a dispatched version; bundles are built by the manual native bundle workflow.                  |

## Upstream tests

The acp-server suite carries the fork's cases (e2e turn lifecycle, steering, background tasks,
usage slices); agent-core-v2 carries the micro-compaction suites. Everything else runs as
upstream.

## 2.10.0 notes

The base is the stable release `1597e9c3553f7e1cebbf534717275237f39da741`.
Upstream now streams agent-initiated turns, retry progress and command output, attaches early
terminals, and orders tool announcements before approvals. The fork uses core loop delta events
and the native `cancel({promptId})`, removing its separate cancellation facade.
Micro-compaction joins the native loop policy; the former request-builder and asynchronous
wire-reading patches are no longer needed. Upstream's synchronous restore-chain test already
covers cache invalidation after appends, replacing the fork's obsolete read-stream race test.

Fork ACP tests use the shared HTTP fake-model testkit. The upstream background-notification test
expects an overlapping editor prompt to be rejected; the fork queues it and verifies its answer
after the background report. Error reporting and early-event filtering remain upstream behavior.
Kimi still speaks ACP v1, so `_meta.jaz` work-state reporting remains necessary.
