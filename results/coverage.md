# Coverage of the Coding comparison

[coverage.tsv](coverage.tsv) lists **57 configurations** from the sources below.
They include 52 baseline settings, four Funes builds and this release of
InsightMem v10. Several rows describe the same system with one component
changed or removed. The comparison covers only these sources. It confers
no official or worldwide rank. The [benchmark maintainers](https://huggingface.co/datasets/huggingface/recall-eval/blob/e885234031ff6b624b04cfb52734835d7390c1ee/README.md#sharing-a-result)
do not review or rank submissions.

## What each number means

Each cell counts questions for which one of the first eight result blocks
references a target message. The total adds four counts with equal weight
per question. The groups are funes-memory (240), swe-chat in Chinese (100),
swe-chat in Portuguese (36) and thomasmustier-pi-sessions (100). Both
ShareGPT groups are excluded. The 476-question total is calculated here.
The table is sorted by total, with no distinction between tied counts.

For example, v10 found a target on 415 questions and Funes 1.14.0 on 404.
Funes found two more on funes-memory. The two tools differ substantially in
how many messages each block cites. These questions informed v10 development.
Retrieval counts alone cannot establish answer accuracy. See the
[paired analysis](comparison.md) for overlap, character counts and references.

## Source key and duplicate handling

| Key | Rows added | Evidence |
| --- | ---: | --- |
| v10 | 1 | [Frozen release scores](scores.tsv) and [verification instructions](README.md) |
| Funes | 4 | [Funes 1.14.0 and three ablations](https://huggingface.co/datasets/dacorvo/funes-recall-eval/blob/e0750c5650cb09e09314188a6a5e273eaf34e667/README.md) with type shares, reranking or both disabled in the ablations |
| D4 | 7 | [BM25 and five rerankers](https://huggingface.co/datasets/huggingface/recall-eval/discussions/4), including a separate pool of 50 for BGE |
| D5 | 5 | [Five Ettin rerankers](https://huggingface.co/datasets/huggingface/recall-eval/discussions/5) |
| D6 | 16 | [Four embedding models](https://huggingface.co/datasets/huggingface/recall-eval/discussions/6), each with four combinations of fusion and reranking |
| D7 | 24 | [Six Racine models](https://huggingface.co/datasets/huggingface/recall-eval/discussions/7), each with the same four combinations |

Repeated settings in D4 through D7 were checked for matching group counts
and attributed to their first appearance. In particular, D7 repeats all 18
settings from D6. The plus sign introduces a reranker. BM25 rerankers use a
pool of 30 unless a pool of 50 is indicated. The Funes counts use the
full-block Found@8 column. Its separate hit-only projection is excluded.

The four question files have identical Git blob IDs across the dataset
revisions cited in [D4 and D5](https://huggingface.co/datasets/huggingface/recall-eval/tree/277337eb81a92b262c693a35df021ad095574824),
[D6](https://huggingface.co/datasets/huggingface/recall-eval/tree/c64a3657024d3b36e97bf0daa8dce3da1b88b213)
and [D7](https://huggingface.co/datasets/huggingface/recall-eval/tree/e885234031ff6b624b04cfb52734835d7390c1ee).
The scorer change concerns floating-point summation for MRR and leaves
Found@8 unchanged. The v10 and Funes 1.14.0 rows can be independently
rescored with [compare.py](../compare.py). The remaining rows use the
published group counts. No missing groups were estimated.
