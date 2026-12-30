# How much of a target message was visible?

The [published results](README.md) cite a target message on **415 of 476**
questions. On **273** questions at least one matching component appeared in
full. On the other **142** hits, every matching component was clipped. Of the
273, **21** first showed a complete target component in a later block than the
first target reference. The remaining 61 questions had no target reference.

| Group | Questions | Target cited | Whole target component | Clipped hits only | Quote in same block |
| --- | ---: | ---: | ---: | ---: | ---: |
| funes-memory | 240 | 194 | 113 | 81 | 135 |
| thomasmustier-pi-sessions | 100 | 92 | 67 | 25 | 13 |
| swe-chat-zh | 100 | 95 | 63 | 32 | 23 |
| swe-chat-pt | 36 | 34 | 30 | 4 | 14 |
| **Coding** | **476** | **415** | **273** | **142** | **185** |

A message can contribute separate components such as dialogue, reasoning or
a tool call. Matching uses the message coordinate. A complete component can
be just one part of that message. A clipped excerpt can still contain the
answer. These diagnostics measure what the retriever displayed and cannot
establish answer accuracy.

## Reading the [per-question table](visibility.tsv)

- `group` and `number` identify the question by group and one-based row in
  the pinned question file. No question text or private trace is included.
- `rank` is the first of eight blocks citing any target message.
  `whole_rank` applies the same test to references in `whole`, which the
  renderer marks when it shows the complete original component. Zero means
  no qualifying block. A later match may refer to a different target.
- `parts` counts displayed component occurrences in `refs`, including repeats.
  `whole` counts complete occurrences. `target_parts` and `target_whole` count
  the corresponding occurrences matching any target message. Across all
  replies, 12,166 of 18,786 components were complete. Of 797 matching
  occurrences, 414 were complete.
- `fragments` counts half-open source intervals in `spans`. A head and tail
  count as two fragments of one component. There were 24,975 intervals.
- `chars` counts Unicode code points in the reply, including headings,
  ellipses and two LF characters between successive blocks. The total is
  6,793,102 characters. `reply_sha256` hashes the UTF-8 bytes of exactly
  `"\n\n".join(b["text"] for b in blocks)`, without a trailing separator
  or normalization.
- `quote_in_block` is 1 when a block both references the first listed
  target and contains the nonempty benchmark quote as an exact,
  case-sensitive substring. The quote can appear in another component of
  the same block. Other wording or a different valid target can score 0.

## Compare a private rerun

Use the [setup instructions](../README.md) to provision the models, dataset
and four indexes. Set `PYTHONHASHSEED=4` before starting Python. From the
repository root, use a fresh output directory and the default display budget.

```sh
python run.py search --offline --trace --output runs/traced
python audit.py --dataset .work/dataset --results runs/traced --output runs/local-visibility.tsv
```

The audit reads just the four question files from the default data cache.
For separate official rescoring, use `python verify.py --dataset recall-eval
--results runs/traced` with a [local checkout containing the pinned scorer](README.md).
The default data cache omits that program.

Keep the trace directory private. It contains verbatim history. The
[offline audit](../audit.py) requires only Python 3.11 and the standard
library. It uses the group names, pinned question and hit file digests, and
rank function from [verify.py](../verify.py). It reads one private reply at
a time, checks its ordered references and character count against the
adjacent hit file, checks span structure and compares both the hit records
and audit rows to this release. The optional output must be a new file.
A difference returns a nonzero exit code. Compare the local TSV with
`results/visibility.tsv` by group and row to locate it.

The reference table was generated from the original private default v10
traces. Their hit records matched every released row. The audit trusts the
renderer's component boundaries. Without the original index it cannot
independently check the source text behind an interval or prove that a
component was complete. A matching reply digest checks the displayed bytes.
It does not authenticate the trace metadata. Floating-point differences
across platforms can change close rankings, excerpts and hashes even when
aggregate retrieval counts agree.
