# `synaptext mcp`: the bench as an MCP server

`synaptext mcp` serves some commands of the `synaptext` CLI, listed below, as [Model Context Protocol](https://modelcontextprotocol.io) tools over stdio, for agents that do not use a shell.

Every tool call runs the same `synaptext` binary as a child process, `synaptext --repo <checkout> <subcommand> <args>`, and returns what the command printed and how it ended. There is no second implementation of any command: an agent gets exactly what a shell user gets.

## Start it

```bash
synaptext mcp --repo /path/to/Synaptext
```

| flag | meaning |
|---|---|
| `--repo <checkout>` | The checkout to serve (default: the nearest parent directory with `pipeline/experiments.toml`). Fixed for the life of the server. |
| `--allow-launch` | Also offer the tools that start, stop or download something. Off by default. |
| `--timeout-s <n>` | Time limit for a tool that runs in the foreground (default 300). A command that exceeds it is killed and the call returns an error. Background tasks have no limit. |

The workspace (`SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS`; `~/.synaptext` when `SYNAPTEXT_ROOT` is unset) comes from the environment the server is started with, as for any `synaptext` command. The server writes nothing to stdout but protocol messages; it logs one line to stderr when it starts. It exits 0 when stdin is closed, and non-zero when it cannot start (no checkout, invalid `pipeline/`).

Client configuration, for example:

```bash
claude mcp add synaptext -- synaptext mcp --repo /path/to/Synaptext
```

```json
{"mcpServers": {"synaptext": {"command": "synaptext", "args": ["mcp", "--repo", "/path/to/Synaptext"]}}}
```

Add `"--allow-launch"` to the arguments to let the agent run experiments and download data.

## Tools

Every tool name starts with `synaptext_`. Names from before the rename are not accepted.

Read-only, always offered:

| tool | arguments | runs |
|---|---|---|
| `synaptext_list` | | `synaptext --json list` |
| `synaptext_check` | `strict?` | `synaptext --json check [--strict]` (error when it finds errors) |
| `synaptext_report` | | `synaptext --json report` (published vs measured, computed from the records now) |
| `synaptext_status` | `all?` | `synaptext --json status [--all]` |
| `synaptext_doctor` | | `synaptext --json doctor` (what this machine has, and for every experiment its `readiness`, `ready`, `needs_setup` or `blocked`, and whether `synaptext measure` supports it) |
| `synaptext_results_index` | `experiment?`, `target_id?` | reads `results/index.json` as committed (written by `synaptext dashboard`), rows filtered when asked; runs nothing |
| `synaptext_dashboard_check` | | `synaptext dashboard --check` (error when results/README.md is stale) |
| `synaptext_run_dry_run` | `experiment`, `gpus?`, `procs?` | `synaptext run <experiment> --dry-run [--gpu N]... [--procs N]` (error when a gate fails) |
| `synaptext_audit_check` | `spec` | `synaptext audit <spec> --dry-run --json`: checks an audit spec and its input files; runs nothing |

With `--allow-launch`:

| tool | arguments | runs |
|---|---|---|
| `synaptext_run` | `experiment`, `gpus?`, `procs?` | `synaptext run <experiment> [--gpu N]... [--procs N]`: returns when the supervisor has started the job; follow it with `synaptext_status` |
| `synaptext_stop` | `job`, `grace_s?` | `synaptext stop <job> --grace <grace_s>` (default 30) |
| `synaptext_fetch` | `dataset`, `verify_only?`, `dry_run?`, `rehash?`, `include?` | `synaptext fetch <dataset> ...` as a background task |
| `synaptext_audit` | `spec`, `n_perm?`, `seed?`, `alpha?`, `n_refit?` | `synaptext audit <spec> --json [--n-perm N] [--seed S] [--alpha A] [--n-refit R]` as a background task; writes an audit record in the workspace and, in model mode, runs the spec's Python `fit_predict` |
| `synaptext_task_status` | `task_id` | state of a background task |
| `synaptext_task_list` | | background tasks, newest first |
| `synaptext_task_cancel` | `task_id`, `grace_s?` | SIGTERM to the task's process group, SIGKILL after `grace_s` (default 30) |

Tool annotations say which tools are read-only, which are destructive (`synaptext_stop`, `synaptext_task_cancel`) and which reach hosts outside the machine (`synaptext_fetch`), so a client can ask its user before a call.

## Results

A call returns the command's stdout as the first text block, the end of its stderr (when there is any) as a second, and, when it failed, a last block saying how (`exited with code N`, `was killed by signal N`, `did not finish within N s`). `isError` is true when the command did not exit 0, unless it printed a JSON document with `"ok": true` (`synaptext audit` exits 5 or 6 for a `flagged` or `incomplete` outcome: that is a result, not an error). When stdout is one JSON object (the `--json` documents of `list`, `check`, `report`, `status`, `doctor` and `audit`), it is also returned as `structuredContent` (protocol 2025-06-18 and later). `synaptext_results_index` returns `results/index.json` the same way, with a `filter` member that says which rows were kept out of how many.

Errors come in two layers:

- **The request is refused** (JSON-RPC error, nothing runs): not JSON (-32700), not a JSON-RPC request (-32600), an unknown method (-32601), an unknown tool, a launch tool on a server started without `--allow-launch`, or arguments that fail the tool's schema (-32602; the message starts with `invalid arguments for <tool>:`).
- **The command ran and failed** (a result with `isError: true`): the content holds its stdout, the end of its stderr and how it ended.

## Background tasks

`synaptext_fetch` and `synaptext_audit` can take long, so they return at once with a `task_id`:

```json
{"task_id": "20261210T001500Z-fetch-ds003626", "state": "starting", "argv": ["fetch", "ds003626"], ...}
```

The task is `<SYNAPTEXT_RUNS>/_mcp/<task_id>/`: `task.json` (the argv), `stdout`, `stderr.log`, the pids, and `exit.json` when it ended. It runs under a small wrapper (`synaptext _mcp_task`, internal) in its own session, so it keeps running and its exit is recorded when the MCP server or its client is restarted. `synaptext_task_status` gives:

| state | meaning |
|---|---|
| `starting` | the wrapper has not started the command yet |
| `running` | the command runs |
| `finished` | it exited 0, or printed a JSON document with `"ok": true` (an audit verdict) |
| `failed` | it exited non-zero without such a document, or was killed (`exit_code`, `signal`, `error`) |
| `lost` | the wrapper is gone and recorded no end (for example the machine restarted); `wrapper_log` says what it printed |

plus `result` (the command's JSON document, when stdout holds one), `stdout_tail` (otherwise) and `stderr_tail`. A cancelled or interrupted download resumes when it is started again.

## Safety

- The only program the server starts is its own executable, with an argv built from typed, checked fields; never a shell.
- Every input schema is closed (`additionalProperties: false`) and the server checks again: ids are plain names (`^[A-Za-z0-9][A-Za-z0-9._-]*$`; experiment and dataset ids at most 64 characters; no `/`, no leading `-` or `.`), GPU indices are integers from 0 to 255, counts and grace periods are bounded, `include` is at most 512 characters without control characters and is passed as one `--include=<regex>` token.
- No tool takes a path or free arguments (`--repo`, `--out`, `--dest`, `--python` and `synaptext run -- <extra args>` are not exposed), with one exception: the audit tools take `spec`, which must be an existing `.toml` file whose real path (symlinks resolved) is inside the checkout or the workspace (`$SYNAPTEXT_ROOT`, else `~/.synaptext`); a relative `spec` is relative to the checkout. The input files a spec names are read by `synaptext audit` as it does from a shell.
- `synaptext_audit` in model mode runs the Python `fit_predict` the spec names: that is code chosen by whoever wrote the spec. This is why it is a launch tool, offered only with `--allow-launch`.
- Without `--allow-launch` nothing can be started, stopped or downloaded. With it, the commands write what they write from a shell, through the same gates (CPU share, GPUs, disk floor, data), plus the task directories under `<SYNAPTEXT_RUNS>/_mcp/`.
- Commands get no stdin, so they never prompt.

## Protocol

JSON-RPC 2.0 over stdio, one message per line. Methods: `initialize`, `ping`, `tools/list`, `tools/call`; other methods get -32601. Notifications need no reply. `notifications/cancelled` for a running call kills its command (with its process group) and the call gets no reply; a background task is not affected (cancel it with `synaptext_task_cancel`). Protocol versions: 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05 (the server answers with the client's version when it is one of these, else the newest). Requests are handled one at a time; messages that arrive during a call wait their turn. The server is written on `serde_json` alone, without an MCP SDK or an async runtime.

## Tests

`src/mcp/tests.rs` (protocol, tool table, argument checks, results, background tasks, with a stand-in command) and `tests/mcp_stdio.rs` (the built binary as a server over pipes, compared with the commands run directly). They run with `cargo test` on a site (`scripts/azure/pytest.sh`), not on a laptop.
