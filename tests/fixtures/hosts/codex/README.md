# Codex host fixtures

Real recordings of Codex 0.167 (step 0 spike), plus the rollout of the same
session trimmed down for the tests:

  * `startup_tools_mcp.jsonl` and `resume_autocompact.jsonl` — what the
    recording hook received, one line per hook call,
    `{"event": <HookEventName>, "payload": {...}, "hook_output": ...}`. Played
    in this order they are one thread: `codex exec` (turn 1, two shell calls
    and one weftctx MCP call), `SessionEnd`, then `codex exec resume` (turn 2,
    a `cat` and an auto compaction). `hook_output` is the answer the hook
    printed then and is not an input to anything.
  * `rollout_spike.jsonl` — the same session's rollout file (`transcript_path`),
    trimmed to the lines a host module reads: `task_started`, `task_complete`,
    `item_completed` and the assistant `response_item` messages.
  * `mcp_requests.json` — the MCP requests the weftctx server received during
    the spike (the `_meta` Codex sends along with a tool call).

The tests replace every payload's `transcript_path` with the path of
`rollout_spike.jsonl`; the `hook_output` fields are ignored.

Removed from the rollout: `session_meta` (account and user ids, base
instructions), `turn_context` (sandbox and developer instructions),
`world_state`, `token_usage_record`, `compacted`, reasoning items' content and
every developer/user message text (a user message keeps its id and a
`<prompt omitted>` placeholder), MCP arguments and results, and all shell
output past its first 300 characters. Paths are rewritten
(`/private/tmp/.../spike` → `/tmp/weftctx-spike`, the home folder →
`/Users/user`, the user name → `user`).
