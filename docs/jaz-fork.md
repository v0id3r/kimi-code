# Jaz fork

`2.10.2-jaz.1` tracks [Kimi Code 2.10.2](https://github.com/MoonshotAI/kimi-code/commit/817e5b32b).
The release includes #6234 for ordering agent turns behind a pending editor launch.
Drop the [#6039 backport](https://github.com/MoonshotAI/kimi-code/commit/08da9956c)
when the base tracks all pending agent turns. Keep the regression test for ordered
responses and usage while the editor launch is delayed.

## Remaining ACP extensions

- Upstream ACP v1 requests `rejectIfBusy`. This adapter serializes editor prompts and
  uses the native prompt queue for work arriving during an agent turn. It waits for
  `turn.ended.continuation` to finish across follow-up turns.
- `_session/steering` registers a client prompt ID before native admission. Aborting
  an admitted steering RPC stops waiting for that request. Cancelling its prompt
  in the engine could interrupt a shared turn. Use `session/cancel` to stop the
  session's foreground work, including a standalone steer.
- Each `llm.ended` contributes to one turn's `usage_update` through `_meta.usage`
  and `_meta.usageId`. As upstream, reporting requires the model context window
  and current context usage. Work state travels in `session_info_update._meta.jaz`.
- Completed edits include diffs. Detached tasks report lifecycle updates and
  support `_session/async_task/stop`.
- The `jaz.dev/systemPromptAppend` capability enables `_meta.systemPrompt` on
  session creation and restore. Host instructions apply to the main agent's
  model request without changing native prompt snapshots or saved profiles.

## Remaining context patches

Upstream #6228 and #6310 bound context during full compaction. The optional
`KIMI_AUTO_COMPACT_TOKEN_LIMIT` overrides the trigger. Micro-compaction operates
earlier, replacing old tool output in the model request while retaining full
transcripts. It shares the native tool-result store with truncation. Read resolves
those files on the agent host. Disable it with `enabled = false` under
`[micro_compaction]`. Kimi provider requests use a one-hour prompt cache TTL.

## Release

Dispatch Manual Native Bundle, then Jaz Release at the same commit with the
bundle run ID. One job verifies the run, derives the version from the CLI
manifest at that commit, checks the six platform archives and publishes them
together as an unsigned release.
