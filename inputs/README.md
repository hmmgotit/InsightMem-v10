# Coding input files

[files.json](files.json) pins public repository IDs, commits, paths, byte counts and SHA-256 digests for the four Coding groups in [recall-eval](https://huggingface.co/datasets/huggingface/recall-eval/tree/e885234031ff6b624b04cfb52734835d7390c1ee). The manifest contains no conversations, questions, reference answers, models or index data.

| Group | Questions | Sessions | Messages | Download bytes for that group alone |
| --- | ---: | ---: | ---: | ---: |
| `funes` | 240 | 139 | 38,703 | 28,928,884 |
| `pt` | 36 | 153 | 39,414 | 85,316,635 |
| `zh` | 100 | 635 | 104,646 | 179,270,810 |
| `thomas` | 100 | 715 | 161,068 | 769,881,493 |

The groups share one SWE-chat Parquet file. All four groups together need 27 unique files totaling 978,135,587 bytes. The Chinese group also uses one file from `woxQAQ/pi-web`. The Thomas group uses 16 external files. Each external file has its own conversion commit from the pinned session list.

## Data layout

The functions in [ingest.py](../ingest.py) accept a dataset directory. Use the same directory for all groups to share verified data files. A plain checkout keeps the three folders `funes-memory/`, `swe-chat/` and `thomasmustier-pi-sessions/` directly under that directory. External files go under `external/<owner>/<dataset>/<revision>/<path>`. Existing Hugging Face Hub caches using `datasets--<owner>--<dataset>/snapshots/<revision>/<path>` are also recognized. Pass the Hub cache root or the pinned recall-eval snapshot directory.

- `fetch(dataset, user)` checks existing files and downloads only missing files for one group. A size or digest mismatch stops the operation. Downloads are anonymous HTTPS requests for public data. No downloaded code is executed.
- `questions(dataset, user)` exposes only original question IDs and original question text. The raw files also contain reference fields. Keep them outside the retrieval path.
- `build(dataset, index_path, user, encoder)` runs locally with the pinned upstream dependency and the supplied local encoder. Use a fresh index path per group. It reads the exact session list, preserves source order and zero-based message positions, and checks the completed SQLite index before publishing it. Existing databases are never replaced.

Keep downloaded data and SQLite indexes outside the source tree. Coding traces can contain sensitive text. Access to the resulting index gives access to the underlying content.

## Sources and licenses

See the [pinned dataset card](https://huggingface.co/datasets/huggingface/recall-eval/blob/e885234031ff6b624b04cfb52734835d7390c1ee/README.md#licenses) for the original terms. Questions, session lists and [Funes traces](https://huggingface.co/datasets/huggingface/funes-memory) are under Apache-2.0. The card identifies the external pi-web and Thomas session datasets as MIT.

[SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) is distributed under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/). Credit Joachim Baumann, Vishakh Padmakumar, Xiang Li, John Yang, Diyi Yang and Sanmi Koyejo, [SWE-chat: Real-World AI Coding Sessions in the Wild](https://arxiv.org/abs/2604.20779), Third Conference on Language Modeling, 2026.
