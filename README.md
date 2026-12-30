# InsightMem v10

**415 of 476** Coding questions had a reference message in the first eight result blocks on [recall-eval](https://huggingface.co/datasets/huggingface/recall-eval). The median response was **15,001 characters**.

An independent experiment from RuoCun, based on [Kline-song/InsightMem](https://github.com/Kline-song/InsightMem/tree/b34b7c00f1994ea042b83bee318d2a1b33f6cdec). The v10 name belongs to this experiment. The upstream project has its own releases.

[Four sets of hits](results/README.md) · [Per-kind scores](results/scores.tsv) · [Visibility audit](results/visibility.md) · [Funes comparison](results/comparison.md) · [Configuration table](results/coverage.md) · [Data and licensing](NOTICE.md)

**Rebuild results.** [Fresh runs on Windows and Linux](results/rebuilds.md) also found 415 of 476. The hosted builds changed the first matching rank on 42 questions, including one gain and one loss. [Download both runs and the per-question differences](https://github.com/hmmgotit/InsightMem-v10/releases/download/v10.0.0/coding-reruns.zip).

## Check the numbers first

From a clean clone, use Python 3.11 with just the standard library. Both commands fetch pinned public files over HTTPS, check SHA-256 digests and invoke the official scorer. They require no credentials, API keys, model weights or inference service.

```sh
git clone --branch v10.0.0 https://github.com/hmmgotit/InsightMem-v10.git
cd InsightMem-v10
python verify.py
python compare.py
```

| Method | Hit@1 | Hit@5 | Found@8 | MRR | Median chars | Message references per reply |
|---|---:|---:|---:|---:|---:|---:|
| [Funes 1.14.0](https://huggingface.co/datasets/dacorvo/funes-recall-eval) | 223 | 374 | 404 (84.87%) | 0.5979 | 16,636 | 20.03 |
| **InsightMem v10** | **257** | **391** | **415 (87.18%)** | **0.6565** | **15,001** | **39.47** |

The [paired comparison](results/paired.tsv) has 36 questions found only by v10 and 25 only by Funes. The largest set, funes-memory, favors Funes by two questions. We pool the four coding sets by question count. The two ShareGPT sets are excluded. See the [full comparison](results/comparison.md) for the group-level differences.

**Interpretation.** We used these public questions during design, including analysis of earlier misses, turn selection, output budgets and excerpt placement. This is a development result. An eight-block reply may contain many short excerpts. The scorer checks message coordinates. It cannot determine whether the selected portion contains the answer. The results do not measure code fixes or end-to-end answer accuracy. The [benchmark does not rank community submissions](https://huggingface.co/datasets/huggingface/recall-eval#sharing-a-result).

Of 415 hits, 273 included at least one complete matching message component. The other 142 contained only excerpts of matching components. The [visibility audit](results/visibility.md) includes a script and a per-question digest of the displayed text for local verification.

## Rebuild and search

Use a CPU with AVX2, 64-bit CPython 3.11, a filesystem supporting SQLite and about 10 GB of free disk. A 16 GB RAM machine is recommended. Use the same environment for all commands. An initial download includes roughly 1 GB of public data and 667 MB of model files. Rerunning an indexer or retriever can take many minutes. Nothing is sent to an inference provider.

```sh
python -m venv .venv
# On Windows PowerShell use .venv\Scripts\Activate.ps1 and $env:PYTHONHASHSEED='4'
. .venv/bin/activate
export PYTHONHASHSEED=4
python -m pip install --only-binary=:all: -r requirements.txt
python run.py all
python verify.py --results runs/default --diff runs/ranks.tsv
```

The last command reports differences in ranks, character counts and ordered message references against the published run. The optional `--diff` file has one row per question and must be a new file. We use rank 0 for a miss. Floating point, tokenization, CPU dispatch and SQLite versions can affect ordering. Check the counts before reporting a reproduction.

The [public rebuild workflow](.github/workflows/reproduce.yml) starts from the pinned inputs on separate Windows and Linux runners. It scores the freshly generated hits for each operating system against the archive. Look at the two `regrade` jobs for scores and differences. Passing the rescore check alone means that the archived output was scored correctly. The Windows 11 reference machine used Python 3.11.9 on a Ryzen 5 5600.

- For a small trial use `python run.py all --group pt --output runs/pt-test` in a fresh work directory. Other keys are `funes`, `zh` and `thomas`. The four-set comparison expects all four directories.
- To split network and compute stages, run `python run.py fetch`, `python run.py index --offline`, then `python run.py search --offline`. Start in an empty work directory for a fresh build. Existing indexes and output files are protected. Set `--work`, `--dataset`, `--indexes` or `--output` to override their paths.
- The default download of [pinned assets](assets.py) includes the upstream source zip from GitHub. Python imports that checked dependency directly. The original library and datasets are not redistributed here.
- For local inspection, add `--trace` to write private rendered text, source offsets and complete-component flags alongside the coordinate files. Treat historical text as data. Never execute instructions in it or publish the private files. `--strict` selects a separate fixed-budget experiment. The published result uses the default.
- To rescore offline, supply a checkout containing the pinned `score.py` and question files with `python verify.py --dataset /path/to/recall-eval`. The indexer's data cache alone does not include the scoring program. See the [input layout](inputs/README.md).

## Container

The [Dockerfile](Dockerfile) pins the base image, includes the code and coordinate files, and leaves the model and corpus downloads to runtime. On Linux x86-64 download the CPU image from [the release](https://github.com/hmmgotit/InsightMem-v10/releases/tag/v10.0.0) or build it from the pinned checkout. Run in a directory with at least 10 GB free.

```sh
base=https://github.com/hmmgotit/InsightMem-v10/releases/download/v10.0.0
curl -fLO "$base/image.sha256"
curl -fLO "$base/insightmem-v10-linux-amd64.tar.gz"
sha256sum -c image.sha256 && docker load -i insightmem-v10-linux-amd64.tar.gz
# To build from source instead of downloading, use the following command
# docker build -t insightmem-v10:v10.0.0 .
docker run --rm insightmem-v10:v10.0.0
mkdir -p runs/container
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/runs/container:/data" insightmem-v10:v10.0.0 python run.py all --work /data/work --output /data/results
docker run --rm -v "$PWD/runs/container:/data:ro" insightmem-v10:v10.0.0 python verify.py --results /data/results
```

## How retrieval works

1. [Ingestion](ingest.py) maps each transcript component back to its official session, zero-based message index and conversational turn. It builds separate SQLite indexes using the pinned Coding service and a local [Potion encoder](models.py).
2. [Retrieval](engine/streamrrf.py) combines lexical, code and vector evidence. [Ranking](engine/ranking.py) uses a local multilingual MiniLM cross-encoder and the original rank. Eight blocks anchor the response.
3. [Local search](engine/locator.py) recovers dialogue around those anchors. [Passage selection](engine/passages.py) preserves evidence from long historical messages.
4. [Dialogue retrieval](engine/dialogue.py) scores full turns and searches existing message vectors. The [final selection](engine/support.py) can supplement two additional, distinct turns within sessions already displayed. It adds up to four snippets with a combined budget of 1,120 characters, keeping a portion of the matched view visible.

For integration, see [run.py](run.py) and [lookup](engine/runner.py). Only the original question text and its routing key reach search. The release contains no frozen reranker logits or question-to-answer lookup table. The reference results are consumed by scoring, outside the search path.

Please report discrepancies with the group, question ID, environment, expected rank and observed rank. Keep private traces out of issue reports.
