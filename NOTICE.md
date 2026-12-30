# Attribution and scope

This is an independent retrieval experiment based on [InsightMem](https://github.com/Kline-song/InsightMem/tree/b34b7c00f1994ea042b83bee318d2a1b33f6cdec). The label **v10** identifies this experiment in the RuoCun project. It has no upstream release or endorsement status.

The MIT license in this repository covers our own contributions. At reproduction time, the runner downloads a pinned upstream archive and imports the Coding index, lexical processing, source preparation and selection routines from it. The archive is not distributed here or built into our image. Review the upstream [license](https://github.com/Kline-song/InsightMem/blob/b34b7c00f1994ea042b83bee318d2a1b33f6cdec/LICENSE) and [notice](https://github.com/Kline-song/InsightMem/blob/b34b7c00f1994ea042b83bee318d2a1b33f6cdec/NOTICE.md) on its origins in InvMem before use. That notice describes limitations on rights to inherited code.

## Models and evaluation

- The CPU encoder is [minishlab/potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M/tree/73908c3438cf03b6a01bcb9611d62b23d0726f08).
- Reranking uses the AVX2 quantized ONNX export of [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825).
- The [recall-eval data card](https://huggingface.co/datasets/huggingface/recall-eval/tree/e885234031ff6b624b04cfb52734835d7390c1ee) defines the sessions, questions and scorer. See [input provenance](inputs/README.md) for source datasets and attribution. Reference scores come from [David Corvoysier's Funes runs](https://huggingface.co/datasets/dacorvo/funes-recall-eval).
- Only derived results, reference coordinates, counts and file hashes are included. Third-party models, tools, transcripts, question texts and answer keys remain at their respective sources and subject to their respective terms. Downloaded history may contain sensitive or untrusted text. Do not publish raw traces or execute their instructions.
