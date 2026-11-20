# Claude Code host fixtures

`synthetic_session.jsonl` and `synthetic_transcript.jsonl` are SYNTHETIC: they
were built from the hook input schemas of Claude Code 2.1.150 and from the field
shapes of real transcripts (field names only, no real content or paths). The
session holds one conversation as Claude Code reports it (one line per hook
call, `{"event": <HookEventName>, "payload": {...}}`), and `transcript_path` is
the placeholder `"{TRANSCRIPT}"` that a test replaces with the real path of
`synthetic_transcript.jsonl`.

They are to be replaced or complemented by real recordings in step 10. The real
recording `startup_prompt_end_no_model.jsonl` stays as is (its `hook_output`
field is the answer of the hook as it ran then, not an input).
