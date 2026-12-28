# Data, model, and attribution

The bundled smoke samples are original text and judgments authored for this project.
Code and fixture use MIT. Do not commit downloaded corpora, converted files or weights.

## Optional full native Vietnamese retrieval benchmark

[MTEB VieQuADRetrieval](https://huggingface.co/datasets/mteb/VieQuADRetrieval/tree/1700b6dc1c2d9415fcb6f0350b9493db825e2337)
declares MIT on its card and credits an [UIT-ViQuAD2.0 mirror](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/blob/7e5d713f3e1a34b07db2e811db27774c376d10ce/README.md)
and Vietnamese Wikipedia. Cite [the original UIT-ViQuAD paper](https://aclanthology.org/2020.coling-main.233/)
and [shared task](https://arxiv.org/abs/2203.11400). The license of a benchmark wrapper
does not override underlying data terms. Keep those notices and check upstream
permissions before any redistribution. No upstream text or annotations are included.

Download the corpus, queries and qrels Parquets from one pinned revision. Example:

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements-data.txt
    mkdir -p datasets_local/mteb/files
    root=https://huggingface.co/datasets/mteb/VieQuADRetrieval/resolve/1700b6dc1c2d9415fcb6f0350b9493db825e2337
    for split in corpus queries qrels; do
      curl --fail --location --proto '=https' --proto-redir '=https' "$root/$split/validation-00000-of-00001.parquet" -o "datasets_local/mteb/files/$split.parquet"
    done
    python -m virobust.mteb_viequad --corpus datasets_local/mteb/files/corpus.parquet --queries datasets_local/mteb/files/queries.parquet --qrels datasets_local/mteb/files/qrels.parquet --output datasets_local/mteb/converted
    python -m virobust --data datasets_local/mteb/converted --k 5 --depth 20 --repeats 1 --output datasets_local/mteb/metrics

For a short pilot add --max-queries 40 to the converter. It selects sorted query IDs,
not a representative sample, but still uses the same full corpus and original qrels.
The model/perturbation choices differ from official MTEB leaderboard protocols.

The optional proxy converter uses UIT-ViQuAD2.0 answer-bearing contexts as proxy
qrels, without implying alternative passages are irrelevant. The mirror's data card
does not clearly specify annotation redistribution rights; use only if licensed:

    python -m virobust.viquad --input /path/to/validation.parquet --output datasets_local/viquad-proxy

## Optional pretrained dense model

[Intfloat multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/fd1525a9fd15316a2d503bf26ab031a61d056e98)
declares MIT. Install the optional pinned direct dependencies appropriate for your
environment. First download the local snapshot, then run without a hosted model.

    python -m pip install -r requirements-e5.txt
    hf download intfloat/multilingual-e5-small --revision fd1525a9fd15316a2d503bf26ab031a61d056e98 --include config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --local-dir models_local/e5
    python -m virobust --data datasets_local/mteb/converted --k 5 --repeats 1 --e5-model models_local/e5 --device cpu --output datasets_local/mteb/e5

Use --device cuda to encode on a compatible GPU; it refuses absent CUDA rather than
falling back to CPU. Vector scoring is still CPU. Only local safetensors are loaded
with no remote code. The report hashes local model files but treats their expected
revision as a provenance declaration: verify it at download. Record your environment
and device. No pretrained or CUDA runs were completed for the checked-in smoke.

## Related sources

- [MIRACL](https://github.com/project-miracl/miracl) and its [paper](https://doi.org/10.1162/tacl_a_00595)
  list 18 languages, none Vietnamese. Its official dataset cards declare Apache-2.0;
  underlying Wikipedia articles carry their [own terms and provenance](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
- [ZD AI Lab Vietnamese_RAG](https://huggingface.co/datasets/sailor2/Vietnamese_RAG/blob/main/README.md)
  declares Apache-2.0 and aggregates translated and source-specific data. Upstream terms
  can differ. It is not redistributed or scored here.
- [ViRE (Nguyen and Quan, EACL Findings 2026)](https://aclanthology.org/2026.findings-eacl.110/)
  and the [authors' evaluation toolkit](https://github.com/longstnguyen/ViRE)
  compare retrieval across six domains and ten Vietnamese datasets. ViRobustRAG
  instead isolates paired query-noise effects on one external corpus without
  evaluating generations; neither cross-domain generalization nor directly
  comparable benchmark scores are established here. The toolkit's code license
  does not replace any underlying dataset terms.

### Verification status

The three exact pinned Parquet links and columns were confirmed from the published
card and repository tree. An HTTPS resolved-file attempt from the development VM
timed out (curl exit 28). A bounded direct retry against the exact qrels URL and a
one-row official datasets-server request failed DNS resolution (curl exit 6).
The original development-VM verification used local schema fixtures. On 2026-12-23 a separate Colab CPU pilot successfully fetched the pinned Parquets, installed PyArrow 26.0.1, converted 40 sorted validation query IDs against the full 2,490-passage corpus and ran all paired methods. See [the measured aggregate table](../results/viequad-colab-cpu/table.md). No pretrained encoder or GPU was used; this is not a full evaluation. The notebook still defaults to the offline smoke.
