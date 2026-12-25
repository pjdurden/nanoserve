"""Scheduler: static then continuous batching. Weeks 7-9.

Week 7 batched a fixed set of sequences and Day 29 measured what that cost. The
numbers are the reason this module exists. Seven rows of 4 tokens batched behind
one row of 32: the decode issued 248 tokens and collected 52, so 79% of the
forward computed tokens for rows that were already done, and a short row's answer
was handed back at 6.6x its own latency because a static batch returns every row
when its slowest row finishes. Both bills come from the same structural fact, that
the batch is a rectangle chosen once, and a row is an index into it.

Week 8 replaced the index with an object. A `Request` has a *state*, so it leaves
the batch the moment it finishes and a waiting request takes the slot it gave up.

  waiting  --admit-->  running  --stop/length-->  finished
     ^  \\                 |                          ^
     |   \\--------------- | ---- abort --------------/
     \\------ preempt -----/

Two resources gate admission, and keeping them separate is most of the design:

  1. **A slot.** The batched cache is built with `batch_size` rows, so at most
     that many requests can be in one forward. A slot is a row index, handed out
     at admission and returned at finish. Lowest free slot wins, so slots are
     recycled rather than left as holes and the tests can name them.
  2. **KV blocks.** A request needs somewhere to put its K/V before it can run a
     single step, and this is the resource that actually runs out.

Day 33 changes how the second one is bought, which is the whole of Week 9. Week 8
admitted by reserving `worst_case_tokens`, the prompt plus every token the request
was still allowed to emit, and that made a running request unkillable: it already
owned every block it could ever need, so no forward could fail. It also meant a
request that stopped at token 3 of a possible 200 held ~99% of its reservation for
nothing, which is concurrency the pool could have sold to somebody else.

Now the rule is one line and it holds for every request in every state:

    a request must hold `blocks_for_length(num_tokens)` blocks before it forwards

Admission buys that many, and the top of every iteration tops each running request
up by the (at most one) block its next token needs. Nothing is held for a maybe,
so `reservation_waste` is 0.0 by construction and what is left is
`fragmentation_waste`, the unfilled tail of each sequence's last block, which is
bounded by `block_size - 1` tokens per sequence and is the standard paging bound.

The price is the failure the worst case ruled out. Growth can find the pool dry,
so the RUNNING -> WAITING edge Day 30 deliberately left out of the transition table
now exists: **preemption by recompute**. A victim's blocks go back to the pool, its
slot goes back to the free list, its *tokens are kept*, and it returns to the head
of the waiting queue to be prefilled again later over prompt-plus-generated. The
K/V is thrown away and bought a second time; the text is not. vLLM's other option
is swapping those blocks out to host memory and back, which pays PCIe instead of
FLOPs and needs a second pool to swap into; recompute is the simpler policy and
the one that fits a single-GPU engine, so it is the one here.

Two rules keep that safe:

  * **Victims are the youngest running request.** Seniority, not size. The oldest
    request can therefore never be preempted, so it always reaches its own last
    token, so it always frees its blocks: somebody finishing is what makes the
    pool drain, and it is the only reason this loop cannot livelock. Preempting
    the largest or the most expensive would utilise the pool slightly better and
    would let two requests take turns evicting each other forever.
  * **A request too large for an empty pool is refused at the door.** That check
    was about a blocked FIFO head on Day 30; it is now also what makes
    self-preemption terminate, since a request that has evicted everyone else
    holds the whole pool and must be able to fit in it.

Admission is FIFO and does not skip over a blocked head. If the request at the
front cannot fit, scheduling stops there for this iteration even when something
smaller behind it would fit. Skipping ahead raises utilisation and starves large
requests indefinitely, which trades a visible queue for an invisible one, and a
serving stack that never runs the big prompt is worse than one that makes small
prompts wait a step.

There is no forward pass in this file, on purpose. Everything here is bookkeeping
over integers and object states, which is the part that is subtly wrong when it is
wrong, so it is tested without a model the same way the Day-14 allocator and the
Day-29 timing core were. Day 31 wires it to a model; `Engine` supplies the
`on_release` hook that empties a cache row when its slot comes back.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from .cache import BlockAllocator, KVCacheExhausted
from .compact import RowCompactor, RowMove
from .latency import RequestTimeline
from .sampling import SamplingParams


class RequestState(Enum):
    """Where a request is in its life. The whole state space, and it is small.

    WAITING:  accepted by the engine, owns no slot and no blocks, costs nothing
              but a queue entry. A preempted request is back here, holding tokens
              whose K/V no longer exists.
    RUNNING:  holds a slot and the blocks its current tokens need, is in every
              forward until it finishes or is preempted.
    FINISHED: terminal. Its resources are released at the next scheduling step and
              its tokens are handed back to the caller.

    RUNNING -> WAITING is Day 33's edge, and it is the only one that destroys work
    rather than recording it: the request keeps its tokens and loses their K/V.
    """

    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


class IllegalTransition(RuntimeError):
    """A request was asked to do something its current state does not allow.

    Loud on purpose. Every one of these is a scheduler bug with a quiet failure
    mode: appending a token to a finished request silently corrupts its output,
    and re-admitting a finished one double-allocates blocks that were already
    freed. A raise costs one crashed test, the alternative costs a pool.
    """


# The state machine as data. Every edge the engine is allowed to take, and nothing
# else: no self-loops (a no-op transition is a caller bug, not a nothing) and no
# resurrection from FINISHED. RUNNING -> WAITING opened on Day 33, when preemption
# gave it a meaning and a recompute path to make it safe.
_LEGAL_TRANSITIONS: dict[RequestState, frozenset[RequestState]] = {
    RequestState.WAITING: frozenset({RequestState.RUNNING, RequestState.FINISHED}),
    RequestState.RUNNING: frozenset({RequestState.WAITING, RequestState.FINISHED}),
    RequestState.FINISHED: frozenset(),
}


@dataclass
class Request:
    """One generation request, and everything the scheduler knows about it.

    request_id:       caller's handle, unique within a scheduler.
    prompt_token_ids: the prompt, already tokenized. Non-empty: there has to be a
                      token to attend to.
    max_new_tokens:   the generation budget. It is also the admission quantity,
                      since the reservation is sized by what the request *could*
                      still emit rather than what it will.
    eos_token_id:     stop token, or None to always run the full budget.
    sampling:         Day 40's `SamplingParams`: what this request asked the
                      sampler for. Defaults to greedy, which is what every
                      request in Weeks 7-10 was, so nothing above this line
                      changes. It is pure data (three numbers and an optional
                      seed) and holds no `torch.Generator`, which is what keeps
                      this module free of tensors and of RNG state: the
                      generators live in the engine's `BatchedSampler`.

    Mutable, unlike the frozen `PaddedBatch` of Day 27, and for the opposite
    reason. A padded batch describes one forward pass and the next step builds a
    new one; a request outlives every batch it appears in, and its whole job is to
    accumulate state across them.
    """

    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int = 16
    eos_token_id: int | None = None
    sampling: SamplingParams = field(default_factory=SamplingParams)
    state: RequestState = RequestState.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    # Assigned at admission, returned at finish or at preemption. `slot` is the row
    # this request occupies in the batched cache; `block_ids` is what it holds of
    # the pool, which grows a block at a time rather than being reserved up front.
    slot: int | None = None
    block_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    # Set by the scheduler when the request is queued. Seniority: it decides who is
    # admitted first and, inverted, who is preempted first.
    arrival: int | None = None
    num_preemptions: int = 0
    # Day 43. `arrival` is an ordinal and answers "who is older"; this answers "how
    # long has this taken, and which part of the engine took it". It is stamped by
    # the transitions below rather than by the scheduler, because every moment
    # worth timing is already an edge of the state machine, and a stamp that lives
    # anywhere else is a stamp somebody can forget to take on a new code path.
    timeline: RequestTimeline = field(default_factory=RequestTimeline)

    def __post_init__(self) -> None:
        if not self.prompt_token_ids:
            raise ValueError(f"request {self.request_id!r} has an empty prompt")
        if self.max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be at least 1, got {self.max_new_tokens} for "
                f"request {self.request_id!r}"
            )

    # --- length ---------------------------------------------------------------

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        """Tokens this request currently occupies in the cache."""
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def worst_case_tokens(self) -> int:
        """The longest this request can ever get: prompt plus its whole budget.

        Week 8 reserved this much at admission. Day 33 does not, and the number
        survives for one job: the door check in `Scheduler.add_request`, which
        refuses a request that could outgrow an empty pool. That check is what
        makes preemption terminate, since a request that has evicted every other
        one is alone with the whole pool and has to fit in it.
        """
        return self.num_prompt_tokens + self.max_new_tokens

    @property
    def token_ids(self) -> list[int]:
        """Prompt and generation as one sequence, which is what the caller wanted."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        return self.state is RequestState.FINISHED

    # --- transitions ----------------------------------------------------------

    def transition_to(self, state: RequestState) -> None:
        """Move to `state`, or raise if that edge does not exist.

        Day 43 hangs the clock off this method. Three of the five parts of TTFT are
        the durations of the three states, so the edges are exactly the moments
        worth stamping, and stamping them here means a future scheduling policy
        cannot introduce a path that quietly stops being measured. The stamp is
        taken *before* the assignment, so `self.state` is still the state being
        left and the timeline can tell an admission from a resumption.
        """
        if state not in _LEGAL_TRANSITIONS[self.state]:
            raise IllegalTransition(
                f"request {self.request_id!r} cannot go {self.state.value} -> "
                f"{state.value}"
            )
        if state is RequestState.RUNNING:
            self.timeline.on_admitted()
        elif state is RequestState.WAITING:
            self.timeline.on_preempted()
        else:
            self.timeline.on_finished()
        self.state = state

    def finish(self, reason: str) -> None:
        """Mark this request done. Its resources come back at the next schedule.

        The release is deferred rather than immediate because a request usually
        finishes in the middle of the engine's step, right after sampling, while
        its row is still being read. The scheduler reaps at a point where nothing
        is mid-forward, which keeps "when are these blocks safe to hand to someone
        else?" a question with one answer.
        """
        self.transition_to(RequestState.FINISHED)
        self.finish_reason = reason

    def preempt(self) -> None:
        """Go back to the queue and lose the K/V, but not the text. Day 33.

        The recompute policy in one method. `output_token_ids` is untouched, so the
        request resumes as a longer version of itself: its next prefill runs over
        `token_ids` (prompt plus what it has already emitted) and samples the token
        that would have come next anyway. Nothing about the answer changes, which
        is the only property that makes a memory policy allowed to exist.

        The blocks and the slot are not touched here either. They belong to the
        scheduler, which frees them around this call, for the same reason `finish`
        does not free them: one component talks to the allocator.
        """
        self.transition_to(RequestState.WAITING)
        self.num_preemptions += 1

    def append_token(self, token_id: int) -> None:
        """Record one sampled token and apply the two stopping rules.

        Stop first, then length: a request that emits EOS as its final budgeted
        token stopped, it did not run out of room. The EOS token itself is kept in
        the output because it was really sampled and the cache really holds it;
        whether to show it is the detokenizer's decision, not the scheduler's.
        """
        if self.state is not RequestState.RUNNING:
            raise IllegalTransition(
                f"cannot append to request {self.request_id!r}: it is "
                f"{self.state.value}, not running"
            )
        self.output_token_ids.append(token_id)
        if self.num_output_tokens == 1:
            # The one part of the timeline that is not a state change: the caller's
            # wait ends at this token, not at the end of the forward that produced
            # it and not at the reap. Stamped before the stopping rules below, so a
            # one-token request has a first-token moment that precedes its finish
            # rather than coinciding with a `finish` that has already happened.
            self.timeline.on_first_token()
        if self.eos_token_id is not None and token_id == self.eos_token_id:
            self.finish("stop")
        elif self.num_output_tokens >= self.max_new_tokens:
            self.finish("length")


@dataclass(frozen=True)
class SchedulerOutput:
    """What one iteration decided: who runs, who just joined, who just left.

    scheduled: every request in this iteration's forward, in slot order.
    admitted:  the subset that joined this iteration. They hold their tokens and
               no K/V, so they need a prefill; everything else needs one decode
               step. Day 31 uses this split, and a later day makes it the
               prefill/decode scheduling decision rather than a consequence.
    finished:  requests whose resources were released at the start of this
               iteration. This is how the engine learns an answer is ready, and it
               is where the Day-29 head-of-line delay goes to die: a row leaves at
               its own last token instead of at the batch's.
    preempted: requests pushed back to the queue this iteration to free blocks for
               an older one. Reported rather than kept quiet because it is the one
               event that costs the caller latency for somebody else's benefit,
               and because a rising count is the signal that the pool is too small
               for the offered load.
    moved:     rows this iteration rearranged to keep the running set a prefix of
               the table. Day 58, and empty on a scheduler built without
               `compact_rows`. Reported for the same reason `preempted` is: it is
               work the caller did not ask for, done on somebody else's behalf, and
               the only place a trace could otherwise notice a request's slot id
               changing under it.

    Frozen, like `PaddedBatch`: a decision about one iteration. The next iteration
    is a new one.
    """

    scheduled: tuple[Request, ...] = ()
    admitted: tuple[Request, ...] = ()
    finished: tuple[Request, ...] = ()
    preempted: tuple[Request, ...] = ()
    moved: tuple[RowMove, ...] = ()
    num_waiting: int = 0

    @property
    def batch_size(self) -> int:
        """Rows in this iteration's forward. Varies step to step, which is the point."""
        return len(self.scheduled)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled

    @property
    def prefill(self) -> tuple[Request, ...]:
        """Rows whose whole prompt has to be run: the newly admitted ones."""
        return self.admitted

    @property
    def decode(self) -> tuple[Request, ...]:
        """Rows that only need their next token."""
        new = {id(r) for r in self.admitted}
        return tuple(r for r in self.scheduled if id(r) not in new)


class Scheduler:
    """Two queues over a block pool: what runs next, and what it costs.

    allocator:      the Day-14 `BlockAllocator`. The scheduler never touches K/V
                    tensors, only the block ids that stand for them.
    max_batch_size: how many requests may be in one forward, i.e. how many slots
                    exist. The cache is built with this many rows.
    watermark:      the share of the pool admission refuses to spend, truncated to
                    whole blocks. See `watermark_blocks`.
    watermark_blocks: the same reserve named in blocks, overriding the share. The
                    unit a sweep needs, since `int(share * num_blocks)` is 0 for
                    any pool under a hundred blocks.
    lookahead:      tokens of block headroom every request must hold beyond the
                    ones it has already been given. Zero since Day 33 and the right
                    answer for an engine that appends a token before it forwards
                    it. Day 48's deferred output processing breaks that assumption:
                    a token still on the device is already in the cache row and not
                    yet in `num_tokens`, so a request's length lags its row's by up
                    to the deferral window, and the rule below would top it up to
                    blocks it has already outgrown. See `blocks_needed_for`.
    on_release:     called with a slot index whenever that slot goes back to the
                    free list, whether the request finished or was preempted. The
                    scheduler owns slot lifetime and has no tensors; the engine
                    passes its cache-row reset here so the row is emptied while
                    the scheduler still knows whose it was and before anybody else
                    can be handed it.
    compact_rows:   Day 58's persistent batch. Keep the running requests in rows
                    `(0, 1, ... n-1)` by moving a survivor down into the hole a
                    completion left, instead of leaving it where it was. Off by
                    default, because every day from 31 to 57 ran without it and is
                    correct; on, it is what makes a captured decode replayable on
                    every step rather than on the quarter of them where the rows
                    happened to line up. The tensor half goes through
                    `compactor.on_move`, which the engine installs next to
                    `on_release`. See `nanoserve.compact`.

    The engine's loop is three lines and this object is the first of them:

        out = scheduler.schedule()      # reap, grow, preempt, admit
        logits = model(out.scheduled)   # one forward over a batch that changed
        for r, t in zip(...): r.append_token(t)

    Everything the class does happens in `schedule`, and it happens in one order:
    release, then grow, then admit. Release first because a slot freed this
    iteration must be fillable in this iteration, which is the bug Week 8 exists to
    avoid. Grow before admit because a running request's next token has already
    been sampled and has nowhere to go, while a waiting request has waited before
    and can wait again: admitting into the block an older row needs turns admission
    itself into a preemption.
    """

    def __init__(
        self,
        allocator: BlockAllocator,
        max_batch_size: int = 8,
        watermark: float = 0.01,
        watermark_blocks: int | None = None,
        lookahead: int = 0,
        on_release: Callable[[int], None] | None = None,
        compact_rows: bool = False,
    ):
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be at least 1, got {max_batch_size}")
        if not 0.0 <= watermark < 1.0:
            raise ValueError(f"watermark must be in [0, 1), got {watermark}")
        if lookahead < 0:
            raise ValueError(f"lookahead is a number of tokens, got {lookahead}")
        self.allocator = allocator
        self.max_batch_size = max_batch_size
        self.lookahead = lookahead
        self.on_release = on_release
        # Blocks admission leaves on the table. A newcomer that takes the pool's
        # last block is a preemption waiting to happen: it is the youngest, so it is
        # the first victim, and the engine pays a prefill and a recompute to have
        # changed nothing. A small brake here converts that thrash into a wait.
        # Growth ignores it: it is an admission policy, not a reserve, and a
        # running row must never be starved by an accounting rule. vLLM keeps the
        # same 1% default for the same reason.
        #
        # Day 36 measured it and corrected the timing in that story. The eviction
        # does not land a step after the admission; the newcomer is admitted with a
        # block that still has room, spends that tail one token per iteration, and
        # runs the pool dry when it reaches the boundary. On a pool of 8 blocks of 4
        # with 6-token prompts, every victim was evicted exactly 3 iterations after
        # admission holding 3 generated tokens. So the thrash window is a block wide,
        # which is why `batchbench.WatermarkPoint` counts it that way.
        #
        # Day 36 also measured what the default actually is, which is nothing:
        # `int(0.01 * num_blocks)` is 0 for every pool smaller than a hundred
        # blocks, i.e. for every pool this repo has ever run. So the reserve can
        # also be named in blocks, which is the unit it is spent in and the only
        # unit a sweep can state exactly. The share is kept as the default because
        # a real deployment sizes its pool in thousands of blocks, where a
        # percentage is the portable way to say "a little".
        if watermark_blocks is None:
            watermark_blocks = int(watermark * allocator.num_blocks)
        elif not 0 <= watermark_blocks < allocator.num_blocks:
            raise ValueError(
                f"watermark_blocks must be in [0, {allocator.num_blocks}), got "
                f"{watermark_blocks}: a reserve that swallows the pool admits nothing"
            )
        self.watermark_blocks = watermark_blocks
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        # Free slots as a heap so the lowest index is always reused. Any order is
        # correct; a deterministic one makes a scheduling trace readable and lets
        # the tests assert that a finished row's slot is the one refilled.
        self._free_slots: list[int] = list(range(max_batch_size))
        heapq.heapify(self._free_slots)
        # Day 58. The persistent batch, or a switched-off object standing where one
        # would be. Always constructed, "on" or not, the same way `Engine` always
        # holds a `CapturedDecode`: `schedule` below reads the same three lines
        # whether anybody is compacting or not, and the counters exist to be read
        # either way. `on_move` is installed by the engine, next to `on_release`.
        self.compactor = RowCompactor(mode="on" if compact_rows else "off")
        self._by_id: dict[str, Request] = {}
        self._arrivals = 0
        # What preemption has cost, in the two currencies it is paid in.
        self.num_preemptions = 0
        self.preempted_tokens = 0

    # --- queue state ----------------------------------------------------------

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    def has_unfinished(self) -> bool:
        """Whether the engine has any reason to run another iteration."""
        return bool(self.waiting or self.running)

    @property
    def free_slots(self) -> tuple[int, ...]:
        """Cache rows nobody is occupying, lowest first. Day 35's auditor reads this.

        Sorted rather than in heap order, because the caller wants the set and the
        heap's internal array order is an implementation detail.
        """
        return tuple(sorted(self._free_slots))

    @property
    def known_ids(self) -> frozenset[str]:
        """Ids this scheduler will answer to: everything queued and not yet reaped."""
        return frozenset(self._by_id)

    @property
    def admissible_blocks(self) -> int:
        """The largest request admission takes without waiving the watermark. Day 36.

        `num_blocks - watermark_blocks`, and the reason it has a name is that a
        request needing more than this is the one `_admit` has to make an exception
        for. See the waiver there: the number is a threshold, not a capacity.
        """
        return self.allocator.num_blocks - self.watermark_blocks

    # --- admission ------------------------------------------------------------

    def add_request(self, request: Request) -> None:
        """Accept a request onto the waiting queue. It reserves nothing yet.

        The pool-capacity check is here rather than in `schedule` because a
        request too large for an empty pool is not "waiting", it is stuck: FIFO
        admission would never get past it and every request behind it would starve
        forever. Rejecting at the door turns a hang into an error the caller can
        act on.
        """
        if request.state is not RequestState.WAITING:
            raise ValueError(
                f"only a waiting request can be queued; {request.request_id!r} is "
                f"{request.state.value}"
            )
        if request.request_id in self._by_id:
            raise ValueError(f"request id {request.request_id!r} is already known")
        # The headroom counts at the door too. A request that fits an empty pool
        # exactly does not fit it with a deferral window's worth of overshoot on
        # top, and the door is the only place that can say so before the engine
        # spins on it forever.
        largest = request.worst_case_tokens + self.lookahead
        need = self.allocator.blocks_for_length(largest)
        if need > self.allocator.num_blocks:
            raise KVCacheExhausted(
                f"request {request.request_id!r} needs {need} blocks for "
                f"{largest} tokens; the whole pool is "
                f"{self.allocator.num_blocks}"
            )
        request.arrival = self._arrivals
        self._arrivals += 1
        # The clock starts on the queue here, and the gap back to the request's own
        # creation is the inbox: time the caller spent waiting for this loop to look
        # at its arrival, which is real latency and belongs to no forward pass.
        request.timeline.on_queued()
        self._by_id[request.request_id] = request
        self.waiting.append(request)

    def abort(self, request_id: str) -> None:
        """Finish a request early, wherever it is. Its resources come back next step."""
        request = self._by_id.get(request_id)
        if request is None:
            raise KeyError(f"unknown request {request_id!r}")
        if not request.is_finished:
            request.finish("abort")

    # --- one iteration --------------------------------------------------------

    def blocks_needed_for(self, request: Request) -> int:
        """Blocks this request must be given before it may forward again.

        The one allocation rule in the file, and it does not care what state the
        request is in or how it got there. A request needs somewhere to put the K/V
        of every token it holds, so it needs `blocks_for_length(num_tokens)` blocks,
        and it needs however many of those it does not already have. For a fresh
        request that is its whole prompt; for a running one it is 0 on most steps
        and 1 on the step that crosses a block boundary; for a preempted one coming
        back it is prompt plus everything it generated before it lost its blocks.

        Never more than 1 for a running request, because a running request adds
        exactly one token per iteration. That bound is why the growth loop can
        preempt one victim at a time and know it is making progress.

        `lookahead` is Day 48's amendment and it is zero everywhere else. Under
        deferred output processing the sampled token stays on the device for up to
        a window of steps, so it is written into the cache row before it is ever
        appended to the request: `num_tokens` is then behind the row it is meant to
        size, and topping up to it leaves the row one token short of a block it is
        about to cross. Nothing raises when that happens. `BlockTable.append`
        reaches the allocator itself, the pool is booked twice for one sequence,
        and the release frees only the blocks the request knows about. Buying the
        headroom here keeps every block in this engine bought in one place.
        """
        target = request.num_tokens + self.lookahead
        return self.allocator.blocks_for_length(target) - len(request.block_ids)

    def will_preempt(self) -> bool:
        """Whether the next `schedule` has to evict somebody. Changes nothing.

        The same sum `_grow_running` spends one request at a time: what the running
        rows still need, against what is free once the finished ones are reaped. A
        deferring engine asks first, because an evicted request's text has to be
        complete before its K/V goes away. See `Engine.step`.
        """
        need = sum(self.blocks_needed_for(r) for r in self.running if not r.is_finished)
        reaped = sum(len(r.block_ids) for r in self.running if r.is_finished)
        return need > self.allocator.num_free + reaped

    def schedule(self) -> SchedulerOutput:
        """Reap, grow (preempting if the pool is dry), compact, admit, hand back."""
        finished = self._release_finished()
        preempted = self._grow_running()
        moved = self._compact()
        admitted = self._admit()
        self.running.sort(key=lambda r: r.slot)
        return SchedulerOutput(
            scheduled=tuple(self.running),
            admitted=tuple(admitted),
            finished=tuple(finished),
            preempted=tuple(preempted),
            moved=moved,
            num_waiting=self.num_waiting,
        )

    def _compact(self) -> tuple[RowMove, ...]:
        """Slide the running rows down onto `(0, 1, ... n-1)`. Day 58.

        **Where this sits is the whole safety argument.** After the growth rather
        than after the reap, because a preemption releases a row halfway through
        `_grow_running` and those holes need sweeping too. Before admission, because
        a newcomer put into a hole would still leave the survivor above it out of
        place: both orders end in a prefix, and only this one avoids paying a move
        for a row that has just arrived. And inside `schedule` at all, because the
        row `on_move` copies is storage a captured graph reads on every replay, so
        the only moment it may be written is one where no step is in flight.

        The two halves are ordered the way `_release_resources` orders its two: the
        physical move first, through the callback, while the free list still says the
        destination belongs to nobody; then the request's slot id, which is the only
        thing anywhere that still points at the old row.
        """
        moves = self.compactor.compact([r.slot for r in self.running])
        if not moves:
            return ()
        where = {move.src: move.dst for move in moves}
        for request in self.running:
            if request.slot in where:
                request.slot = where[request.slot]
        # Rebuilt rather than patched: after a compaction the free rows are exactly
        # the ones past the running count, and deriving that is shorter than tracking
        # which of the old holes were filled by which stray.
        self._free_slots = list(range(len(self.running), self.max_batch_size))
        heapq.heapify(self._free_slots)
        return moves

    def _release_finished(self) -> list[Request]:
        """Take back the slots and blocks of everything that finished.

        Both queues, because a request can be aborted before it ever ran. A
        waiting request owns nothing, so dropping it from the queue is the whole
        release; a running one gives back its blocks and its slot.
        """
        finished: list[Request] = []

        still_waiting = deque(r for r in self.waiting if not r.is_finished)
        if len(still_waiting) != len(self.waiting):
            finished.extend(r for r in self.waiting if r.is_finished)
            self.waiting = still_waiting

        still_running: list[Request] = []
        for request in self.running:
            if not request.is_finished:
                still_running.append(request)
                continue
            self._release_resources(request)
            finished.append(request)
        self.running = still_running

        for request in finished:
            self._by_id.pop(request.request_id, None)
        return finished

    def _release_resources(self, request: Request) -> None:
        """Give a running request's blocks and slot back. Finish and preempt share it.

        Blocks first, then the slot, and the slot through `on_release` so the cache
        row is emptied before the free list can hand that index to anybody else. The
        two failure modes on either side of this call are both silent: a block
        returned twice corrupts the pool, and a row handed on dirty makes its next
        tenant attend over a stranger's K/V.
        """
        self.allocator.free_all(request.block_ids)
        request.block_ids = []
        slot, request.slot = request.slot, None
        if slot is not None:
            if self.on_release is not None:
                self.on_release(slot)
            heapq.heappush(self._free_slots, slot)

    def _grow_running(self) -> list[Request]:
        """Top every running request up to the blocks its next token needs.

        Oldest first, and the victim is always the youngest still to be considered,
        so the request being grown is never younger than the one paying for it. The
        loop is short because `blocks_needed_for` is at most 1 here: a request adds
        one token per iteration, so at worst it wants one more block, and freeing
        one victim releases at least one block. Progress is therefore guaranteed on
        every pass.

        The last case is the one that looks strange and is not: a request with
        nobody younger to evict preempts *itself*. It is the honest outcome. There
        is no block for its next token and no one to take one from, so the only
        alternatives are crashing the engine or writing that token over somebody
        else's K/V. Going back to the queue costs it a recompute and costs the
        older requests nothing, and it terminates, because the oldest request can
        never reach this branch: everyone else would have been preempted first,
        leaving it alone with a pool that `add_request` already proved big enough
        for it.
        """
        preempted: list[Request] = []
        pending = deque(sorted(self.running, key=lambda r: r.arrival))
        while pending:
            request = pending.popleft()
            need = self.blocks_needed_for(request)
            while need > self.allocator.num_free:
                victim = pending.pop() if pending else request
                self._preempt(victim)
                preempted.append(victim)
                if victim is request:
                    break
            if request.state is RequestState.RUNNING and need > 0:
                request.block_ids.extend(
                    self.allocator.allocate_for(need * self.allocator.block_size)
                )
        return preempted

    def _preempt(self, request: Request) -> None:
        """Evict a running request by recompute: blocks and slot back, tokens kept.

        It returns to the *head* of the waiting queue rather than the back. It is
        older than everything already queued (admission is FIFO, so anything still
        waiting arrived after it), it has work invested that the queue behind it
        does not, and sending it to the back would let a newcomer take the blocks it
        was just evicted from, which is a starvation loop rather than a policy.
        Preempting youngest first and pushing each victim onto the front leaves the
        queue in arrival order, which is the invariant admission assumes.
        """
        self.num_preemptions += 1
        self.preempted_tokens += request.num_tokens
        self._release_resources(request)
        request.preempt()
        self.running.remove(request)
        self.waiting.appendleft(request)

    def _admit(self) -> list[Request]:
        """Move requests from waiting to running while a slot and blocks are free.

        The loop stops at the first request that does not fit rather than looking
        past it: see the module docstring on why FIFO beats best-fit here. The
        allocation is `allocate_for`, which is atomic, so a request either holds
        every block its tokens need or is left untouched on the queue.

        The quantity is `blocks_needed_for`, not the worst case, which is the Day-33
        change and the reason a pool that fit one request now fits four. A resumed
        request pays for its generated tokens here too: it is admitted as a longer
        version of itself.

        **The watermark is waived for a request it would otherwise exclude**, which
        is Day 36's fix and the invariant behind it is one sentence: the watermark
        may delay a request, it may never exclude one. Without the waiver it can,
        and the way it happens is not misuse. A request is admitted holding one
        block, grows past `admissible_blocks` (growth ignores the watermark, on
        purpose), and is then preempted. Coming back it needs every one of those
        blocks at once, and admission subtracts a reserve that leaves fewer. The
        pool can be completely empty and nothing running, and no future iteration
        changes any of those three numbers: both queues stop, and the engine spins
        until something outside it notices. A fresh request whose prompt alone is
        larger than the reserve leaves hangs the same way, having been told yes at
        the door.

        The waiver drops the reserve and nothing else, so the request still waits
        for blocks that really exist. That is what makes it terminate: the oldest
        running request can never be preempted, so it finishes, so the pool drains,
        and `add_request` has already proved this request fits an empty one.
        """
        admitted: list[Request] = []
        while self.waiting and self._free_slots:
            request = self.waiting[0]
            need = self.blocks_needed_for(request)
            reserve = self.watermark_blocks if need <= self.admissible_blocks else 0
            if need > self.allocator.num_free - reserve:
                break
            self.waiting.popleft()
            request.block_ids = self.allocator.allocate_for(need * self.allocator.block_size)
            request.slot = heapq.heappop(self._free_slots)
            request.transition_to(RequestState.RUNNING)
            self.running.append(request)
            admitted.append(request)
        return admitted

    # --- what the pool is really holding --------------------------------------

    @property
    def reserved_blocks(self) -> int:
        """Blocks the running set holds."""
        return sum(len(r.block_ids) for r in self.running)

    @property
    def used_blocks(self) -> int:
        """Blocks the running set's real tokens actually need right now.

        Plus `lookahead`, which is zero unless the engine defers its output. Under
        deferral the headroom is not slack: those blocks hold K/V for tokens the
        forwards have already written and the requests have not been told about
        yet, so counting them as unused would report `reservation_waste` climbing
        for memory that is doing exactly the job it was bought for.
        """
        return sum(
            self.allocator.blocks_for_length(r.num_tokens + self.lookahead)
            for r in self.running
        )

    @property
    def reservation_waste(self) -> float:
        """Share of the held blocks holding no tokens: 0.0 since Day 33.

        Week 8's headline cost, kept as a measurement rather than deleted as a
        solved problem. Admission bought `worst_case_tokens`, so a request that
        stopped at token 3 of a possible 200 held ~99% of its blocks for text it
        never generated. Incremental allocation buys exactly what the tokens need,
        so held and used are the same number and this is zero by construction.

        Clamped at zero rather than allowed to go negative: between a sample and
        the next iteration a request holds one token more than its blocks cover,
        and the scheduler closes that gap at the top of the next `schedule` before
        anything forwards. What is left after this number is
        `fragmentation_waste`, which paging cannot remove.
        """
        reserved = self.reserved_blocks
        if not reserved:
            return 0.0
        return max(0.0, (reserved - self.used_blocks) / reserved)

    @property
    def fragmentation_waste(self) -> float:
        """Share of the *token slots* in held blocks that hold no token.

        The waste that survives incremental allocation: a block is the unit of
        allocation, so a sequence of 17 tokens with `block_size` 16 holds two blocks
        and leaves 15 slots empty until it grows into them. Internal fragmentation,
        bounded by `block_size - 1` tokens per sequence however long the sequence
        gets, which is why vLLM quotes a few percent for a real block size and a
        real workload, and why the block size is a tuning knob rather than a
        constant: larger blocks mean fewer tables and more dead tail.
        """
        capacity = self.reserved_blocks * self.allocator.block_size
        if not capacity:
            return 0.0
        live = sum(r.num_tokens for r in self.running)
        return max(0.0, (capacity - live) / capacity)
