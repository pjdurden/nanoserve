---
title: One request, end to end
nav_order: 3
---

# One request, end to end

This page follows a single completion through every file it touches, in the order it touches them. Keep the source open next to it: each step names the function to read.

## The short version

| # | What happens | Read |
| --- | --- | --- |
| 1 | JSON becomes token ids and a `SamplingParams`, or a 4xx | `server.py`: `completions` |
| 2 | The request goes on an inbox, and the handler waits | `serving.py`: `AsyncEngine._accept` |
| 3 | Between two steps, the loop moves it to the scheduler's queue | `serving.py`: `_run`, `_drain_inbox` |
| 4 | The scheduler gives it a row and some blocks | `scheduler.py`: `schedule`, `_admit` |
| 5 | **Prefill**: the whole prompt runs, and the first token comes out | `engine.py`: `_prefill` |
| 6 | **Decode**: one token per step, next to whoever else is running | `engine.py`: `_decode` |
| 7 | Each token is appended, and the stop rules run | `scheduler.py`: `Request.append_token` |
| 8 | New tokens go to the caller as text | `serving.py`: `_settle`, `detokenizer.py` |
| 9 | The row and the blocks go back | `scheduler.py`: `_release_finished` |

Steps 4 to 7 are one call to `Engine.step`. Everything else exists to get requests into that call and tokens out of it.

## Words used here

- **Row** (or slot): an index into the batch. A request keeps its row while it runs.
- **Block**: a fixed-size piece of KV memory, `block_size` tokens long. All rows draw from one pool.
- **Block table**: a row's list of block ids. Token `i` of a row lives in block `table[i // block_size]`.
- **Step** (or iteration): one call to `Engine.step`.

## 1. HTTP in

`POST /v1/completions` arrives in `completions`. Three checks run before the engine hears about it:

- `_check` refuses parameters this server does not implement. `stop`, `logprobs`, `echo` and the penalties are a 400 with the name in it, because ignoring them would return a different answer from the one asked for.
- `_sampling` builds the `SamplingParams`. Its validation matters more than it looks. The draw happens inside a forward shared with other callers, so a `NaN` temperature that got that far would raise for all of them.
- `_prompt_ids` tokenizes the prompt and checks every id against the vocabulary.

## 2. Onto the inbox

`Engine.step` blocks for a whole forward pass, so it runs in a worker thread. The scheduler has no lock, so no handler may touch it while a step is running. `_accept` therefore only builds a `Request`, appends its id to `_inbox`, and wakes the loop.

The caller then waits on one of two things: a future that resolves once (`generate`), or a queue that receives every token (`stream`). The engine cannot tell which.

## 3. Into the scheduler

`AsyncEngine._run` is the loop. Each turn, with no step in flight, it drains the inbox, applies aborts, and then steps.

`Engine.add_request` is the last place that can say no. It refuses a request whose prompt plus `max_tokens` could outgrow one cache row (`max_model_len`), and `Scheduler.add_request` refuses one that could outgrow the entire pool. Both come back as a 400. Anything accepted here fits an empty pool, so it always gets its turn.

## 4 to 7. The engine loop

This part you can run. `trace_request.py` puts two requests through the real engine on a tiny random model, with a pool of 5 blocks of 4 tokens. That is deliberately too small for both. A has 6 prompt tokens, B has 3, and each wants 8 more.

```
$ python trace_request.py
step prefill  decode  evicted  A                                 B                                 free
1    A        -       -        row 0 7 tok 6 kv [0, 1]           waiting 3 tok                     3
2    B        A       -        row 0 8 tok 7 kv [0, 1]           row 1 4 tok 3 kv [2]              2
3    -        A B     -        row 0 9 tok 8 kv [0, 1]           row 1 5 tok 4 kv [2]              2
4    -        A B     -        row 0 10 tok 9 kv [0, 1, 3]       row 1 6 tok 5 kv [2, 4]           0
5    -        A B     -        row 0 11 tok 10 kv [0, 1, 3]      row 1 7 tok 6 kv [2, 4]           0
6    -        A B     -        row 0 12 tok 11 kv [0, 1, 3]      row 1 8 tok 7 kv [2, 4]           0
7    -        A B     -        row 0 13 tok 12 kv [0, 1, 3]      row 1 9 tok 8 kv [2, 4]           0
8    -        A       B        row 0 14 tok 13 kv [0, 1, 3, 4]   waiting 9 tok                     1
9    B        -       -        finished 14 tok                   row 0 10 tok 9 kv [4, 3, 1]       2
10   -        B       -        finished 14 tok                   row 0 11 tok 10 kv [4, 3, 1]      2
done: A length, B length, 5 blocks free
```

`tok` is how many tokens the request has. `kv` is how many of them are in the cache, followed by the block ids that hold them. The state shown is the one *after* the step.

**Step 1: admission and prefill.** `_admit` needs room for 6 tokens, so A gets two blocks and row 0. `_prefill` runs all 6 prompt tokens in one forward, writes 6 K/V entries, and samples token 7 from the last position's logits.

Notice that A has 7 tokens and 6 cached. That gap of one never closes: a sampled token has no K/V until it is fed back in on the next step.

**Step 2: a newcomer joins.** B arrived while A was running. It is admitted in the next step, not after A finishes, and that is continuous batching. This step makes two forwards: a prefill for B and a decode for A. The decode feeds in one token, writes one K/V entry, and attends over A's own blocks.

**Step 4: blocks are bought when needed.** A now has 9 tokens to store and room for 8. `_grow_running` gives it block 3. Its blocks are `[0, 1, 3]`, which are not contiguous, and nothing cares, because every read goes through the table. B crosses a boundary in the same step and takes the last free block.

**Step 8: the pool is dry.** A needs a fourth block and none are free. The scheduler evicts the youngest running request, which is B. B loses its row and its blocks but keeps its 9 tokens. A takes one of the freed blocks and generates its eighth token, so `append_token` marks it finished with reason `length`.

**Step 9: reap and recompute.** `schedule` starts by releasing A's row and blocks. Now B fits again. It comes back as a *longer prompt*: its prefill runs over all 9 of its tokens and samples the tenth. The text is the same as if it had never been evicted, and `tests/test_soak.py` checks that.

**Step 10** is B's last token. One more `schedule` reaps it, and all 5 blocks are free again.

### Inside one decode

`_decode` is the hot path, and reads top to bottom:

1. `_sync_rows` copies any block the scheduler just bought into the row's block table.
2. `plan_decode` (`cache.py`) grows each row by one token and works out all the addressing: the new token's position, the slot its K/V goes to, and the slots each row reads.
3. The forward (`model.py`, then `layers.py`) computes q, k and v for the new token in every layer. `paged_attention` in `cache.py` writes k and v to their slots, then attends over exactly that row's history.
4. `BatchedSampler` (`sampling.py`) picks one token per row. Greedy rows share an argmax. Sampled rows are filtered in groups, then each draws from its own generator, so a seeded request does not depend on its neighbours.
5. `_collect` brings the tokens to the host, once for the whole batch, and appends them.

The options on `Engine.build` (`bucket_decode`, `capture_decode`, `defer_window` and the rest) make these five lines faster without changing the text. Read the plain path first.

## 8. Text out

After every step, `_settle` looks at each live request. A streaming caller gets its new tokens at once. A unary caller's future resolves on the step that produced its last token.

A token is not always a whole character: one emoji can be several tokens. `IncrementalDetokenizer` holds bytes back until they decode cleanly, so the streamed pieces join up to exactly the unary text.

For a stream, the first token is awaited *before* the response starts, because after the first byte the status code can no longer change.

## 9. Leaving early

A caller who disconnects should stop costing GPU time. Every route ends in the same place, `AsyncEngine.abort`, which is applied between steps:

| When the caller leaves | Who notices |
| --- | --- |
| Waiting for a unary answer | `run_until_client_leaves` |
| Waiting for a stream's first token | `run_until_client_leaves` |
| Mid-stream | Starlette cancels the body, and `_frames` closes the stream |

An abort marks the request finished. The next `schedule` releases its row and blocks through the same code as any other finish.

## Where to go next

- The two big ideas, with diagrams: [ARCHITECTURE.md](ARCHITECTURE.md)
- Requests that try to break the server for everyone else: `tests/test_one_bad_caller.py`
- Preemption under heavy pressure, audited after every step: `tests/test_soak.py`
