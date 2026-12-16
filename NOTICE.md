# Source acknowledgements

The draft architecture and checkpoint layout follow DFlash and DominoTree.
Ocyroe's training backbone uses Qwen3 layers from Hugging Face Transformers.
The DominoTree serving plugin is maintained in its upstream repository;
its pinned revision and license remain with that dependency.

`src/ocyroe/training/chunking.py` retains the Apache-2.0-licensed chunked
checkpoint reduction derived from SpecForge training code. The license text is
included in `LICENSES/Apache-2.0.txt`.

Teacher capture and in-memory feature transport use the pinned SpecForge
dependency and its SGLang capture plugin, under Apache-2.0.

The DominoTree patch adapts its plugin interfaces to the pinned SGLang revision.
It applies to both the DominoTree baseline and Ocyroe.

`patches/sglang-deepspec-dflash.patch` adapts SGLang's
[DeepSpec](https://github.com/deepseek-ai/DeepSpec) backend to support
[DFlash](https://github.com/z-lab/dflash) checkpoints without a Markov head.

The DDTree baseline follows the path scoring and budgeted tree selection in the
[DDTree reference implementation](https://github.com/liranringel/ddtree/blob/c96427a185677bf4133ed865dd1626a5041aef9b/ddtree.py).
