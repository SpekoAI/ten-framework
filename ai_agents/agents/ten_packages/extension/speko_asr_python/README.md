# Speko Router ASR extension

Streams TEN PCM audio to the Speko Router and emits the standard TEN
`asr_result`, `asr_finalize_end`, `metrics`, `error`, and connection-status
messages.

## Configuration

Set `SPEKO_API_KEY`, then use the extension defaults or override `params` in
your graph.

| Property | Default | Description |
| --- | --- | --- |
| `params.base_url` | `https://router.speko.dev` | Speko Router origin |
| `params.sample_rate` | `16000` | PCM input sample rate |
| `params.channels` | `1` | PCM input channel count |
| `params.language` | `en-US` | Language tag for routing/transcription |
| `params.routing` | auto, balanced | Speko routing selection |
| `params.options` | `{}` | Diarization, keywords, noise reduction, or namespaced provider options |
| `params.buffer_duration_ms` | `5000` | Audio retained while disconnected, `0`–`30000`; `0` discards |
| `params.max_reconnect_attempts` | `0` | Reconnect attempts before a fatal `retry_exhausted`; `0` retries until stop |
| `params.continuation` | `true` | Continue a dropped stream in a new Router session instead of starting over (see [Stream continuation](#stream-continuation)) |

The disconnected buffer is held in memory and is also capped at 10 MiB, which
binds before 30 seconds at high sample rates or channel counts. When a frame
would overflow it, the oldest buffered frames are dropped (a frame larger than
the whole buffer is dropped itself). Dropped frames are never sent; they are
recorded as dropped audio in the TEN audio timeline, so later transcript
timestamps still line up with the caller's audio.

The buffer holds one session at a time. A frame whose metadata `session_id`
differs from the held frames' drops them, and a finalize while disconnected
drops the finished turn's held frames, both recorded as dropped audio. Frames
still queued when the session becomes ready follow the same rule: the replay
after reconnecting never merges one session's speech into another's.

The transport is raw signed 16-bit little-endian PCM. A TEN `asr_finalize`
message sends Speko `input.commit` when any audio was sent since the last
commit. Each finalize is serialized and acknowledged with its own `finalize_id`
and metadata, including disconnected and timeout paths. Each commit carries a
fresh `commit_id`. When `session.ready` has `"commit_ids": true`, the Router
answers each commit with exactly one `transcript.final` stamped with that
`commit_id` (empty when the provider had nothing left to finalize). Only that
final completes the finalize; a final without a `commit_id` is the provider's
own endpoint and is emitted as a normal result. If no answer arrives within
`finalize_timeout_sec`, the extension logs a warning, keeps the session, and
still completes the finalize. A late answer is reported as the timed-out turn's final, with that turn's
metadata, result id and audio timestamps. It never completes another finalize
or takes its TTLW. At most three timed-out commits wait for a late answer: a
timeout beyond that means the Router has stopped answering, so the session is
reset with one non-fatal error, and answers to those commits are never
reported.
Without that flag the Router answers commits in order: finals are paired first
in, first out, and a commit timeout resets the session so later answers cannot
be paired one behind.
Empty vendor transcripts are not emitted as user turns. TTLW comes from the
first non-empty final after `asr_finalize`; when the commit is acknowledged
without one (already-finalized input or an empty final), TTLW is the latency to
that acknowledgement. A commit timeout or disconnect reports no TTLW.
Every finalize ends its turn. When no non-empty final ended it (a timeout, an
empty answer, a disconnect or an error), the next turn's results still take a
new result id, so they never share one with the abandoned turn's interims.
Each `session.ready` logs the Router `request_id` and the route, including its
`attempt_id`, for support reports.

```json
{
  "type": "extension",
  "name": "asr",
  "addon": "speko_asr_python",
  "extension_group": "asr",
  "property": {
    "params": {
      "api_key": "${env:SPEKO_API_KEY}",
      "routing": {"mode": "auto", "objective": "latency"},
      "language": "en-US"
    }
  }
}
```

For an explicit route, set `routing` to
`{"mode":"explicit","provider":"deepgram","model":"nova-3"}`.

## Stream continuation

With `params.continuation` on (the default), the first `session.configure`
carries an empty `continuation` object. When the Router confirms it in
`session.ready` (`"continuation": true` together with `"commit_ids": true`,
since a replayed commit without an id could answer a later finalize), a
dropped socket no longer loses the
audio sent during the outage. The extension keeps the last 15 seconds of
audio and its commits in memory, opens a new session with
`continuation: {of: <previous request_id>, audio_offset_ms: <replay point>}`,
and replays the log from the replay point at no more than twice realtime. The
Router puts the new session's timestamps on the same timeline, so results keep
their places in TEN's audio timeline across the seam.

The replay point and the seam follow the Speko gateway's Python client, whose
continuation logic is vendored unchanged in `continuation.py`:
`transcript.final.covered_ms` sets the replay point when the Router sends it.
Without it, the replay starts where the last delivered timed final ended.
Words the new session repeats are dropped by their times. A segment that
crosses the edge of already delivered audio loses only words that exactly
repeat the old ones. Finals without times are matched by text. Only finals
that were actually emitted move the replay point.

TEN sees no disconnect during a continuation: input keeps going to the replay
log, the connection stays `connected`, and the drop, the new session and how
much was replayed are logged. A drop that is not a completed close handshake
(an abnormal close, a socket error, or a retryable Router error) still sends
one non-fatal `error` with the cause as `vendor_info.code`, even when the
stream recovers. A clean close sends none. Where the seam cannot be proved, the extension
sends one non-fatal `error` with `vendor_info.code` `session_gap`. That
happens when audio fell out of the log, when the overlap could not be matched,
or when `covered_ms` lay behind delivered finals. The message gives the span
of user audio whose words may be missing or repeated, and the stream goes on.
An `error` is the only TEN ASR message that reaches the graph without
changing the transcript or the connection state. A log line alone would hide
a transcript that may be wrong.

A commit whose own audio fell out of the log is answered with an empty final,
which completes its finalize and is logged. Every redial of a continuation
uses the reconnect policy below: the same attempt count, the same backoff and
the same `max_reconnect_attempts` ceiling, which ends in one fatal
`retry_exhausted`. A successful continuation resets the count. Each
continuation also stops after three attempts or 30 seconds without a session.
It then reports a non-fatal error and falls back to the reconnect loop, which
starts a fresh session. A refused continuation is never fatal by itself, even
for a route error: the fresh session's handshake decides. Account refusals
(`authentication_failed`, `insufficient_credit`) stay fatal. A stop during
recovery opens no new socket. A continued session that stops echoing commit
ids ends the continuation with a non-fatal error and a fresh session. Router-supplied
codes and ids are logged only when they look like identifiers. Route values
(provider, model, region, attempt id) are logged and reported only in the
shape of names like `deepgram` or `nova-3`; anything else, such as a
token- or key-shaped string (`sk_...`, `ghp_...`, `eyJ...`), becomes `redacted`.
A continuation never crosses a TEN `session_id` change. When the frames'
`session_id` changes, the current stream is finished normally: its last
results, including any still waiting to be reported, are reported under the
session they belong to, and its replay log goes with it. The new session
starts a fresh stream with its own result ids and its own
`max_reconnect_attempts`, and its connection is reported under it. A finalize
for a session that has ended commits nothing on the next session's stream. A
continuing stream that closes without the Router's `session.closed` (one still
recovering from a drop, whose socket just closed, or whose continuation was
refused) reports one non-fatal `session_gap`, under the session it carried,
for the audio no final's `covered_ms` reached. Audio a final covered is never
reported as a gap or replayed, even when the final arrived before its write
returned. No gap follows a fatal error. An untimed final with `covered_ms`,
including the late answer to a timed-out commit (an empty one too), ends where
that audio ends, and the next final starts there. A late answer that follows a
final the provider sent on its own takes the id of the interims after that
final. A commit's answer leaves the rest of the
audio to the next final, even an empty answer with `covered_ms` 0. A commit
the stream ended without answering is not an acknowledgement and reports no
TTLW. On a continuing stream, audio
counts as sent (`actual_send`) once a socket's write of it has completed, or
once a final's `covered_ms` acknowledged it even if the write then failed:
never while it waits in the replay log or is in flight, so the count never
goes back, and a replay's re-sends count once. A final that arrives before its
write returns is still mapped with that audio. A frame delivered while the
extension stops counts in the final metrics. A refused frame, and audio a
stream accepted but never delivered by the time it closed, are recorded as
dropped. When the Router refuses a continuation, or continues without echoing
commit ids, the fresh session that follows gets its own
`max_reconnect_attempts`.
Audio of a send that fails or is refused counts as dropped, not as sent. An account refusal mid-stream is
fatal even when audio frames meet the closing session first, and a stop
prevents any further redial before it waits for in-flight sends.
The clock-restart check below applies to plain sessions only, since a
continuing session keeps one timeline across commits and replays. The log is bounded by time, and input that runs more than 45
seconds ahead of delivery ends the session the same way. Routers that do not
confirm continuation, and `params.continuation: false`, keep the plain
reconnect behaviour.


## Testing

From the extension directory, with TEN runtime/base packages installed and
available on `PYTHONPATH`, run the client, extension lifecycle, and package
contract regressions:

```bash
./tests/bin/start
```

From `ai_agents/`, set `SPEKO_API_KEY` and run the live guarder:

```bash
task asr-guarder-test EXTENSION=speko_asr_python
```

Run ASR and TTS guarders sequentially. The guarder uses `tests/configs` and
contacts the hosted Router; it requires a funded key and an available route.
For reproducible provider checks, copy the configs to a temporary directory,
set `params.routing` to an explicit supported provider/model, then invoke the
installed guarder’s `tests/bin/start` with `--extension_name speko_asr_python`
and `--config_dir /absolute/path/to/configs`. Keep invalid-key configs invalid.
Client/lifecycle unit tests use mocked transport and do not require credentials.

Transient disconnects have one background recovery loop with delays of 0.5, 1,
2, and then 4 seconds per attempt, retrying until stop unless
`max_reconnect_attempts` sets a ceiling. A successful handshake resets the
attempt count. A normal close (WebSocket 1000/1001 or `session.closed`) reports
`disconnected` and recovers without an `error`; an abnormal close or a Router
error reports one. An exhausted ceiling, invalid configuration,
authentication/credit failures, unavailable explicit routes, and any handshake
rejection the Router marks non-retryable (for example HTTP 400 on upgrade, or
an `error` event before `session.ready` with `retryable: false`) report one
fatal error and stop further attempts until the cause is corrected and the
extension is restarted. Failed sends are not replayed; disconnected input uses the bounded
buffer. Stop cancels pending recovery and finalization.

Finalization waits for an in-progress handshake and previously accepted audio
to drain through the base consumer before committing. Later ingress waits until
that finalize completes, preserving audio order and the request's metadata.

Segment and word timestamps are mapped onto TEN's user-audio timeline, retaining
position across connection replacement and excluding protocol silence. A
provider clock that restarts at a commit is detected from the first segment
after it: a segment that would fall before the commit's position in the audio
is mapped from that position, whether or not earlier finals had segments. The
raw input dump records each ingress frame once, including buffered input.

Run standalone tests before guarders using the same image as CI:

```bash
task test-extension EXTENSION=agents/ten_packages/extension/speko_asr_python
task check
task lint
```

The standalone suite inspects emitted TEN JSON for results, finalize context,
metrics, status transitions, and redaction. Endpoint logs omit URL userinfo,
query parameters, and fragments. The single `key` vendor metadata field is
masked by TEN's reporting layer.
