"""Optional, deterministic solver progress. A reporter never changes trial selection."""

import os
from collections import Counter


class Progress:
    def __init__(self, every=None, stream=None, *, echo=False):
        self.every = int(os.getenv("WITS_MOVE_EVERY", "10")) if every is None else every
        if self.every < 1:
            raise ValueError("Move interval must be positive")
        self.stream = stream
        self.echo = echo

    def line(self, text):
        print(text, file=self.stream, flush=True)
        if self.echo and self.stream is not None:
            print(text, flush=True)

    def section(self, title):
        self.line("\n" + "=" * 86 + "\n" + title + "\n" + "=" * 86)

    def start(self, model, half, center):
        self.step = -1
        self.counts = Counter()
        self.previous = self.initial = None
        self.limit = half
        name = "central site" if center else "jump at zero"
        self.section(
            f"1D SEARCH   k={model.k:g}   sigma={model.sigma:g}   {name}   budget={half:,} nonnegative sites"
        )
        self.line(
            "Counts include reflected sites. Merge indices and split batches refer to the stored half."
        )
        self.line(
            "J = movement + estimation per coordinate. A positive gain means a lower cost."
        )

    def state(self, state, e, action, details):
        self.step += 1
        self.counts[action] += 1
        if self.initial is None:
            self.initial = e.cost
        gain = self.previous - e.cost if self.previous is not None else 0.0
        self.previous = e.cost
        if action == "move" and self.counts[action] % self.every:
            return
        detail = ""
        if action == "merge":
            detail = f"pool {details['left']} + {details['right']} sites at index {details['start']} into one"
        elif action == "tail":
            detail = f"new outer site={state.s[-1]:.6g}   gap={details['gap']:g}   cut={state.cuts[-1]:.6g}"
        elif action == "split":
            detail = f"add {details['added']:,} sites by local subdivision"
        elif action == "rebalance":
            detail = "redistribute the fixed budget across separated groups"
        elif action == "move":
            detail = f"joint site and cut update {self.counts[action]}"
        if action != "move":
            self.line("-" * 86)
        self.line(f"Step {self.step:04d}   {action.upper():10} {detail}".rstrip())
        self.metrics(state, e, gain)

    def metrics(self, state, e, gain):
        estimation = float(2 * (e.mass @ e.risk))
        gaps = int((state.s[1:] - state.s[:-1] > 1).sum())
        groups = 1 + 2 * gaps + int(2 * state.s[0] > 1)
        self.line(
            f"  Sites {state.count:,}   stored {len(state.s):,}/{self.limit:,}   groups {groups}   outer |S| {state.s[-1]:.5f}"
        )
        self.line(
            f"  J={e.cost:.15f}   gain={gain:+.3e}   movement={e.cost - estimation:.10f}   estimation={estimation:.10f}"
        )

    def stop_moves(self, start, state, e, steps, reason, halvings):
        self.line(
            f"  MOVE phase ended at step {self.step:04d}   accepted={steps}   step halvings={halvings}   {reason}"
        )
        self.line(
            f"  Phase gain={start - e.cost:+.3e}   J={e.cost:.15f}   sites={state.count:,}"
        )

    def finish(self, state, e):
        self.line("-" * 86)
        self.line(
            "END SEARCH   "
            + "   ".join(
                f"{name}={self.counts[name]}"
                for name in ("merge", "move", "tail", "split", "rebalance")
            )
        )
        reason = (
            "budget reached"
            if len(state.s) == self.limit
            else "no further accepted growth"
        )
        self.line(
            f"  {reason}   {state.count:,} sites   J={self.initial:.12f} -> {e.cost:.15f}   total gain={self.initial - e.cost:+.6e}"
        )
