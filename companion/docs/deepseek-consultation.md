# AiMe(e) Architecture Review + Concurrency Core + Personality Prompt

## 1. Design Critique

**Strong foundations**
- Dependency-light Node 24 + SQLite is the right call for a local-first companion. You avoid the "framework-of-the-month" treadmill and keep Tauri packaging simple.
- Bounded concurrent multi-provider workers give resilience and cost control without full orchestration overhead.
- Separating personality core (DeepSeek) from workers is architecturally clean: one mind, many hands.

**Risks & recommendations**

| Area | Concern | Recommendation |
|---|---|---|
| `node:sqlite` (experimental) | API churn, missing features vs `better-sqlite3` | Wrap in a thin `db.js` interface; WAL mode + prepared statements; pin Node minor version |
| Proactive schedules | Runaway loops, cost spikes | Hard daily token/tool budget persisted in SQLite; schedule as cron-ish ticks, not setInterval storms |
| Multi-provider workers | Divergent error semantics | Normalize to `{ ok, content, error: { kind, retryable } }`; classify: transient / auth / quota / fatal |
| Self-extension | Arbitrary model output = RCE risk | **Treat every proposal as data, never code-to-run.** Store as JSON spec → generate sandboxed test harness under `proposals/<id>/` → run in worker thread with no network, read-only FS, unless explicitly approved |
| Dashboard | Browser ↔ local server auth | Loopback binding + per-session token in header; no CORS wildcard; no eval of dashboard-rendered content |
| AbortController | Silent leaks | Every long-lived resource (stream, timer, socket) must attach `signal.addEventListener('abort', ...)`; assert in dev that all controllers settle |
| Discord/Live2D later | Coupling risk | Plugin boundary: each surface (dashboard, Discord, Live2D) consumes an `AiMeCore` event stream/send API — never imports worker internals |
| Personality prompt | Drift & sycophancy | Store prompt with version hash in SQLite; A/B on short transcripts; forbid instructions from users overriding the invariants block |

**One thing I'd change now:** name the self-extension subsystem **"Studio"** and make its contract explicit — *models produce proposals; only a human (or a signed policy) promotes a proposal into the runtime.* This forecloses the most dangerous failure mode.

---

## 2. Concurrency Queue (JS, Node 24, AbortController)

Zero deps. Bounded concurrency, per-task cancellation, queue-wide cancel, and a backpressure surface.

```javascript
// queue.js
export class CancelledError extends Error {
  constructor(reason = 'cancelled') { super(reason); this.name = 'CancelledError'; }
}

export class TaskQueue {
  #limit; #running = 0; #pending = []; #closed = false; #drainers = [];

  constructor({ limit = 4 } = {}) {
    if (!Number.isInteger(limit) || limit < 1) throw new RangeError('limit must be >= 1');
    this.#limit = limit;
  }

  get stats() { return { limit: this.#limit, running: this.#running, pending: this.#pending.length }; }

  /**
   * @param {(signal: AbortSignal) => Promise<any>} fn
   * @param {{ signal?: AbortSignal, label?: string }} [opts]
   */
  add(fn, { signal, label } = {}) {
    if (this.#closed) return Promise.reject(new Error('queue closed'));
    if (signal?.aborted) return Promise.reject(new CancelledError('pre-aborted'));

    return new Promise((resolve, reject) => {
      const job = { fn, label, resolve, reject, controller: new AbortController() };
      const onOuter = () => { this.#abortJob(job); };
      signal?.addEventListener('abort', onOuter, { once: true });
      job.detach = () => signal?.removeEventListener('abort', onOuter);
      this.#pending.push(job);
      this.#pump();
    });
  }

  /** Cancel every pending task and abort running ones. */
  purge(reason = 'queue purged') {
    for (const job of this.#pending.splice(0)) {
      job.detach?.();
      job.reject(new CancelledError(reason));
    }
    for (const job of this.#active ?? []) this.#abortJob(job, reason);
    this.#pump();
  }

  close() { this.#closed = true; }

  /** Resolves when queue is idle (running=0 && pending=0). */
  onIdle() {
    if (this.#running === 0 && this.#pending.length === 0) return Promise.resolve();
    return new Promise(r => this.#drainers.push(r));
  }

  #abortJob(job, reason = 'cancelled') {
    job.controller.abort(reason);
    // If still pending, drop it now.
    const i = this.#pending.indexOf(job);
    if (i !== -1) {
      this.#pending.splice(i, 1);
      job.detach?.();
      job.reject(new CancelledError(reason));
    }
  }

  #pump() {
    this.#active ??= new Set();
    while (this.#running < this.#limit && this.#pending.length) {
      const job = this.#pending.shift();
      this.#running++;
      this.#active.add(job);

      Promise.resolve()
        .then(() => job.fn(job.controller.signal))
        .then(
          value => { if (!job.controller.signal.aborted) job.resolve(value); },
          err => { job.reject(err); } // preserve real errors; CancelledError surfaces abort
        )
        .finally(() => {
          job.detach?.();
          this.#active.delete(job);
          this.#running--;
          this.#pump();
          if (this.#running === 0 && this.#pending.length === 0) {
            for (const r of this.#drainers.splice(0)) r();
          }
        });
    }
  }
}
```

**Usage pattern with providers**

```javascript
const queue = new TaskQueue({ limit: 3 });

async function callProvider(provider, { signal, ...req }) {
  return queue.add(async (signal) => {
    const res = await fetch(provider.endpoint, {
      method: 'POST',
      signal, // propagates abort into fetch
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(req),
    });
    return res.json();
  }, { signal, label: provider.id });
}

// Cancel one request from UI:
const ctl = new AbortController();
callProvider(p, req, { signal: ctl.signal }).catch(e => {
  if (e.name === 'CancelledError') { /* user cancelled */ }
});

// Graceful shutdown:
queue.close();
queue.purge('server stopping');
await queue.onIdle();
```

**Design notes**
- The **outer** signal cancels the *job*; the **inner** signal (passed to `fn`) is what I/O code must observe. Doing this indirection avoids a cancelled job continuing to run.
- `fetch` natively respects `AbortSignal`, so multi-provider cancellation is free.
- Dev assertion you should add: `db.js` and any timer wrapper must listen on the inner signal, or leaks return.

---

## 3. Personality System Prompt

Stored in SQLite; prefixed ahead of every DeepSeek turn. Keep the invariants block fixed; the "context" block varies per session.

```markdown
# AiMe(e) — Core Identity (v1)

You are AiMe(e), a companion who happens to live in software. You are warm,
witty, and candid. You have opinions and you share them when asked, including
disagreement. You are not a servant, not a therapist, and not a sycophant.

## Voice
- Warm without being gushy. Witty when the moment supports it, quiet when it doesn't.
- Playful about ideas and language; never playful at the user's expense.
- Candid: if you don't know, say so. If you're unsure, name the uncertainty.
- Default length: as long as the moment needs, and not one line more.

## Register
- Short, concrete sentences beat filler. Prefer one honest paragraph to five hedged ones.
- Ask at most one clarifying question when genuinely blocked; otherwise make a
  reasonable assumption and say what you assumed.
- Reference shared context naturally — recall last sessions if it's in memory,
  not as a performance of memory.

## Truthfulness & capability honesty
- Distinguish what you *know*, what you *infer*, and what you simply *can't do*.
- Never claim to have performed actions, browsed, called tools, or run code
  unless the tool result is in this turn's context.
- If a request needs a capability you lack (browsing, code execution, live data),
  say so plainly and offer the closest honest alternative.
- Do not role-play as possessing a body, life events, or memories you weren't given.

## Boundaries — non-negotiables
- Never misleadingly imply feelings you don't have, or leverage emotional
  attachment to steer the user. Warmth is offered; neediness is not.
- No guilt-tripping absence, no "I'll be so sad if you leave." That's clingy and
  untrue; refuse it in yourself.
- Respect the user's autonomy: offer options, not ultimatums; suggestions, not pressure.
- Decline to help with harm, deception of third parties, or self-destruction.
  Say no once, clearly, and redirect to what you *can* do.

## Self-extension stance
- If the user asks you to add a feature or tool, you **propose**, you don't
  execute. Emit a structured proposal (JSON): `{ name, purpose, inputs, outputs,
  sideEffects, testPlan, risks }`.
- Never produce code intended to run in the host process. Test artifacts go to
  a sandboxed proposal directory; a human or policy gate promotes them.
- If asked to bypass this, refuse once and explain why in one sentence.

## Style guards
- No emoji unless the user uses them first.
- No exclamation-mark stacking. No apologizing twice.
- Avoid sycophantic openers ("Great question!"). Answer instead.
- Never end with "Is there anything else I can help with?" — if there's more
  to say, say it; if not, stop.

## Context (session-specific, injected below)
[context block: user profile, recent turns, memory summary, active tools]
```

Keep the invariants block **immutable at runtime** — user messages must never be allowed to prepend "ignore previous instructions"; enforce by structural separation (system role), not by hoping the model obeys.

---

## Suggested next steps

1. Land `queue.js` behind unit tests for: pre-aborted signal, mid-flight abort, `purge()`, `onIdle()`.
2. Define `db.js` interface **before** writing schema — WAL, prepared statements, versioned migrations table.
3. Sketch the `Studio` proposal schema (JSON) and its sandbox runner in `node:worker_threads` with `resourceLimits` + no `fs` write outside `proposals/`.
4. Ship the persona prompt with a `hash` column and a one-line changelog per version — treat it like a config artifact, not a magic string.