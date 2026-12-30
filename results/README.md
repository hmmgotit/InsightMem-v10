# Rescoring the Coding results

The four files contain 476 question IDs, 3,808 ordered result blocks and 18,786
message references. Each line contains only `id`, `hits` and `chars`. Each block
lists the `session_id` and zero-based `message` of every message shown in that
block. A reference can cover a short excerpt. Multiple references can appear
in one block, so eight blocks can show more than eight messages.

| Result directory | Questions | Hit@1 | Hit@5 | Found@8 | MRR | Median chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [funes-memory](funes-memory/hits.jsonl) | 240 | 94 | 175 | 194 | 0.531448 | 16,017 |
| [thomasmustier-pi-sessions](thomasmustier-pi-sessions/hits.jsonl) | 100 | 62 | 89 | 92 | 0.729762 | 15,154.5 |
| [swe-chat-zh](swe-chat-zh/hits.jsonl) | 100 | 72 | 93 | 95 | 0.814917 | 8,805.5 |
| [swe-chat-pt](swe-chat-pt/hits.jsonl) | 36 | 29 | 34 | 34 | 0.846759 | 14,923 |
| **Coding** | **476** | **257** | **391** | **415** | **0.656510** | **15,001** |

[scores.tsv](scores.tsv) includes the breakdown by question kind. Each question
has equal weight. The first block that contains any gold message determines
the rank. A miss contributes zero to mean reciprocal rank. The pooled Coding
row combines the four groups above and excludes ShareGPT. These questions
were used for development. The scores measure retrieval of a target message.
They do not establish whether a displayed excerpt answers the question.

## Run from the repository root

Use a standard Python 3.11 installation. No model, API key or third-party
Python package is required.

```sh
python verify.py
python verify.py --dataset recall-eval
python verify.py --dataset recall-eval --results my-results
```

The first command fetches only the [official scorer](https://huggingface.co/datasets/huggingface/recall-eval/blob/e885234031ff6b624b04cfb52734835d7390c1ee/score.py)
and four question files from the
[pinned dataset](https://huggingface.co/datasets/huggingface/recall-eval/tree/e885234031ff6b624b04cfb52734835d7390c1ee).
Downloads go to a temporary directory. The verifier checks SHA-256 digests
before running the scorer. No results are uploaded.

With `--dataset`, verification runs offline. Point the option to a directory
containing the unmodified upstream files at these relative paths.

```text
score.py
funes-memory/questions.jsonl
thomasmustier-pi-sessions/questions.jsonl
swe-chat/questions-zh.jsonl
swe-chat/questions-pt.jsonl
```

If matching local `sessions*.jsonl` files sit beside the questions, the
verifier checks their digests and the scorer checks session membership.
During export, every coordinate was also checked against the source index.
Reply length was recomputed from the eight displayed blocks separated by
two newlines. The release omits the displayed text and history, so rescoring
alone cannot check the excerpts or recount their characters.

The verifier checks the four released hit files against their SHA-256 digests.
It runs the pinned CLI with `--ranks` on each group, then on all 476 questions
with group-qualified IDs to avoid collisions. It independently checks every
rank, each summary row and the printed median. The saved table keeps six MRR
decimals and exact half-character medians. The CLI rounds these for display.

For a comparison, keep the bundled files intact. Pass `--results` a separate
directory with the same four subdirectories and one `hits.jsonl` in each.
Supply one record per question in the official format. The verifier accepts
different hit lists and counts changes in ranks, character counts and ordered
message references. Supplying `chars` is optional for a whole group. If any
group omits it, the pooled median is unavailable.
