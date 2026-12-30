# InsightMem v10 and Funes 1.14.0 on the same Coding questions

InsightMem v10 found a target message in **415 of 476** questions (87.18%).
Funes 1.14.0 found one in **404** (84.87%). The gap was **11 questions**
or **2.31 percentage points**. Funes led on the largest group, `funes-memory`,
including 117 first-block hits versus 94 for v10.

## Paired results

Each row counts questions by whether a target message appeared in the first
eight blocks. The last column subtracts the Funes count from the v10 count.

| Group | Questions | Both found | Only v10 | Only Funes | Neither | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| funes-memory | 240 | 176 | 18 | 20 | 26 | −2 |
| thomasmustier-pi-sessions | 100 | 84 | 8 | 3 | 5 | +5 |
| swe-chat-zh | 100 | 86 | 9 | 2 | 3 | +7 |
| swe-chat-pt | 36 | 33 | 1 | 0 | 2 | +1 |
| **Coding** | **476** | **379** | **36** | **25** | **36** | **+11** |

### What did the 36 additional hits show?

Filter the [476 paired rows](paired.tsv) on `outcome = v10_only`.
For 23 of these 36 questions v10 displayed a complete component of a
target message. For the other 13 it displayed only clipped target
components. On 11 of the 36 questions a block referencing the first target
also contained the benchmark quote verbatim. These counts overlap.
See the [visibility definitions](visibility.md). We lack equivalent
component-level annotations for Funes, so these counts cannot establish
which system answered more questions.

The join key is the pair of group and original question ID. The rank
columns come from the two scorer runs in [compare.py](../compare.py).
A zero means no hit in eight blocks. The chars columns come directly
from each result and the refs columns sum the eight list lengths.
The final two columns come from [visibility.tsv](visibility.tsv), using
each group's original question order. This table was added to the main
branch after v10.0.0. Its input files are unchanged.

## Scores from the original result files

| Group | System | Hit@1 | Hit@5 | Found@8 | MRR | Median chars | Mean references |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| funes-memory | v10 | 94 | 175 | 194 | 0.531448 | 16,017 | 40.96 |
| funes-memory | Funes | 117 | 179 | 196 | 0.592966 | 19,413.5 | 21.05 |
| thomasmustier-pi-sessions | v10 | 62 | 89 | 92 | 0.729762 | 15,154.5 | 38.54 |
| thomasmustier-pi-sessions | Funes | 38 | 79 | 87 | 0.542869 | 15,656 | 19.09 |
| swe-chat-zh | v10 | 72 | 93 | 95 | 0.814917 | 8,805.5 | 36.89 |
| swe-chat-zh | Funes | 50 | 84 | 88 | 0.642286 | 10,866 | 19.04 |
| swe-chat-pt | v10 | 29 | 34 | 34 | 0.846759 | 14,923 | 39.22 |
| swe-chat-pt | Funes | 18 | 32 | 33 | 0.659987 | 15,988.5 | 18.64 |
| **Coding** | **v10** | **257** | **391** | **415** | **0.656510** | **15,001** | **39.47** |
| **Coding** | **Funes** | **223** | **374** | **404** | **0.597872** | **16,636** | **20.03** |

Each question has equal weight. Both systems returned eight blocks per
question, but v10 cited roughly twice as many messages in a shorter median
reply. Counting each message coordinate once per question gives means of
39.39 for v10 and 19.63 for Funes. The systems had different excerpt lengths
and reference counts. The scorer checks whether a block cites a target
message. It cannot establish that the excerpt contains a complete answer.

These four groups informed v10 development. This descriptive comparison
excludes both ShareGPT groups. The [benchmark's sharing policy](https://huggingface.co/datasets/huggingface/recall-eval/blob/e885234031ff6b624b04cfb52734835d7390c1ee/README.md#sharing-a-result)
provides no official ranking.

## Reproduce

Run either command from the project root with standard Python 3.11.

```sh
python compare.py
python compare.py --dataset recall-eval --funes funes-recall-eval
```

The first command uses the [frozen v10 results](README.md), the
[pinned recall-eval scorer and questions](https://huggingface.co/datasets/huggingface/recall-eval/tree/e885234031ff6b624b04cfb52734835d7390c1ee)
and the [published Funes 1.14.0 outputs](https://huggingface.co/datasets/dacorvo/funes-recall-eval/tree/e0750c5650cb09e09314188a6a5e273eaf34e667/results).
It downloads nine files into temporary storage and checks all input hashes.
The second command uses local copies of both dataset roots and runs offline.
Keep the four Funes files under `results/<group>/steps/1.14.0/recall.jsonl`.

The tool matches IDs within each group, checks all ranks against the
official CLI, then prints the two tables. It uses previously generated
retrieval outputs. No retrieval model runs and no local results are uploaded.

For other configurations, see the [benchmark baselines](https://huggingface.co/datasets/huggingface/recall-eval/blob/e885234031ff6b624b04cfb52734835d7390c1ee/README.md#baseline),
[reranker comparisons](https://huggingface.co/datasets/huggingface/recall-eval/discussions/4),
[Ettin results](https://huggingface.co/datasets/huggingface/recall-eval/discussions/5)
and [embedding and fusion results](https://huggingface.co/datasets/huggingface/recall-eval/discussions/7).
