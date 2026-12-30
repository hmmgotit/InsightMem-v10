# Rebuilding 476 Coding queries

The [v10.0.0 archive](https://github.com/hmmgotit/InsightMem-v10/tree/v10.0.0/results) is the reference. Regrading those four hit files requires no inference and gives **415/476**. A fresh rebuild runs inference. Use the tables below to compare that separate experiment.

[Download both hosted reruns](https://github.com/hmmgotit/InsightMem-v10/releases/download/v10.0.0/coding-reruns.zip) · [SHA-256](https://github.com/hmmgotit/InsightMem-v10/releases/download/v10.0.0/reruns.sha256) · [Public build and grading jobs](https://github.com/hmmgotit/InsightMem-v10/actions/runs/52721118951)

| Run | Hit@1 | Hit@5 | Found@8 | MRR | Median chars | Changed ranks | Changed sizes | Changed reference lists |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Released archive | 257 | 391 | 415 | 0.656510 | 15,001 | — | — | — |
| Local Windows 11 | 257 | 391 | 415 | 0.656510 | 15,001 | 0 | 0 | 0 |
| Hosted Ubuntu 24.04 | 256 | 388 | 415 | 0.654899 | 15,011 | 42 | 238 | 337 |
| Hosted Windows Server 2022 | 256 | 388 | 415 | 0.654899 | 15,011 | 42 | 238 | 337 |

The local rebuild reproduced all four hit files byte for byte. Its private display traces also matched all 476 rows of the [visibility audit](visibility.tsv), including the SHA-256 of the rendered reply on every question.

Both hosted builds found a target on 415 questions, with one gain and one loss relative to the original 415. In funes-memory, q011 fell from block 8 to a miss and q224 went from a miss to block 8. All other questions stayed on their original side of the Found@8 cutoff. The matching total does not mean identical retrieval.

| Set | Found@8 on each run | Hosted vs. original rank changes | Hosted vs. original size changes | Hosted vs. original reference changes |
| --- | ---: | ---: | ---: | ---: |
| funes-memory | 194/240 | 27 | 158 | 217 |
| thomasmustier-pi-sessions | 92/100 | 13 | 65 | 90 |
| swe-chat-zh | 95/100 | 0 | 0 | 0 |
| swe-chat-pt | 34/36 | 2 | 15 | 30 |

Ranks refer to the first result block containing a target coordinate. Reference changes include any edit or order change in any of the eight blocks, even after the first matching block. Sizes count Unicode characters. We compare full lists and sizes before summarizing. The two hosted builds produced identical hit files for each group.

## How we checked

- The local Windows 11 check used a Ryzen 5 5600, 64-bit Python 3.11.9, seed 4, pinned local data and the release indexer. Index creation used the reference encoder implementation. Its query embeddings matched the standalone encoder byte for byte on all 476 queries and two empty-input checks. Each of the four fresh SQLite indexes matched all nine reference tables in row order, including vector bytes. The reference implementation is not required for public reproduction.
- The hosted rebuild started with empty storage for each group and operating system. The [workflow](https://github.com/hmmgotit/InsightMem-v10/blob/fa6668e89d9560f3dfd630aafe441d8d1899fe7f/.github/workflows/reproduce.yml) used the public encoder, indexer and retriever. Linux used Docker on Ubuntu 24.04, Windows Server 2022 used Python 3.11 directly. This was run on GitHub Actions, not on Hugging Face Jobs. Changes from the tested commit to the [release](https://github.com/hmmgotit/InsightMem-v10/compare/fa6668e89d9560f3dfd630aafe441d8d1899fe7f...v10.0.0) affect the image workflow, ignore rules, documentation and optional comparison output only.
- The [first Linux test](https://github.com/hmmgotit/InsightMem-v10/actions/runs/52720246631) compared file digests. Only the Chinese file was byte-identical in that attempt. It did not retain hits. The next workflow saved the coordinates before comparison, rescored each run separately and reported differences even when a file differed. We have no controlled attribution of differences to a particular CPU, numerical library or encoder. No queries were selected across runs to improve scores.

## Regrade the hosted outputs without downloading models

In the v10.0.0 checkout, use a fresh output directory. The two subdirectories include all four hit files, score tables and per-question differences. The ZIP also includes a header explaining the field names.

```sh
set -e
base=https://github.com/hmmgotit/InsightMem-v10/releases/download/v10.0.0
curl -fLO "$base/reruns.sha256"
curl -fLO "$base/coding-reruns.zip"
sha256sum -c reruns.sha256
python -m zipfile -e coding-reruns.zip runs/reruns
python verify.py --results runs/reruns/ubuntu-24.04 --diff runs/linux.tsv
python verify.py --results runs/reruns/windows-2022 --diff runs/windows.tsv
```

Compare the two new TSVs with the matching `diff.tsv` in each extracted folder. To regenerate hits, follow the [full rebuild steps](../README.md#rebuild-and-search). See the [visibility audit](visibility.md) for why message retrieval and visible answer evidence can differ.
