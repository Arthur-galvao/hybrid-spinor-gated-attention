# Spinor R1 data protocol

Two independently scored distributions; do not pool losses or call this agentic coding capability.

## Real code LM

- Source: [PiotrSty/code-search-net-mit](https://huggingface.co/datasets/PiotrSty/code-search-net-mit/tree/e7b053345de5afdd7999699ba040ebf65f77ef9f), revision `e7b053345de5afdd7999699ba040ebf65f77ef9f`. Official pinned [card](https://huggingface.co/datasets/PiotrSty/code-search-net-mit/blob/e7b053345de5afdd7999699ba040ebf65f77ef9f/README.md) describes 311,005 functions from 10,327 GitHub repositories, row license MIT and class permissive after per-repo GitHub license API audit. Public non-gated access verified; official parquet SHA-256 declared `2a5200a73a80dc4293e0a0d471e2c36c97e8f44a31b8e30a5d5e83df9a92eb01` in pinned manifest. This partial read verifies exact byte ranges, not full-file SHA-256.
- Download: fixed range reads from pinned parquet; 5 rowgroups [0,25,62,100,124] (10,077 rows) using 12,111,538 source bytes, under limit. Never execute corpus or dataset scripts.
- Selection: upstream `split=train` only, MIT/permissive fields and license source required, reject known benchmark-name markers in repo/path/text, length 80–8192 bytes, shuffle seed 16148, split by SHA256(lowercase repository name) first 32 bits modulo 10 (<2 heldout), cap train/val at 2400/600.
- Dedup global exact SHA256 stripped code and whitespace-normalized code; Jaccard check of 5-token shingle sets for candidates sharing one of 8 smallest shingle hashes. Approximate candidate retrieval means no guarantee against all near duplicates. No benchmark items intentionally trained; name filter does not guarantee universal benchmark decontamination.
- MIT copyright/permission notices may belong to originating projects. Original license detection is repo-level, no PII screening or file-level provenance verification; preserve local attribution metadata. Do not redistribute raw corpus, token arrays, or weights by default.
- Train 2,524,213 tokens, 2400 functions/139 repositories. Heldout 464,056 tokens, 600 functions/37 repositories. Repo and record digests independently checked disjoint, deterministic replay byte-identical. Language proportions differ (see code_stats.json); not a homogeneous evaluation.

## Synthetic next tool/state proxy

12,000 training and 1,200 heldout generated traces (fixed seeds 834 and 835) with independent project IDs, prompts, balanced four-class action in heldout. A textual bug-fix task gives file and state; action is read (R), write (W), test (T), or stop (S); completion R/W includes path, T includes pytest, S includes done. No downloaded or generated code executed. All prompts <=98 bytes. Same template and task/state distribution between splits; tests state-conditioned tool choice and simple exact command structure, not editing correctness, multi-step reasoning, software engineering benchmarks, or general agent capability.

## Encoding and replay

Raw UTF-8 byte IDs 0–255, PAD=256, BOS=257, EOS=258, SEP=259. Each independent record is bracketed BOS/EOS; code is docstring + two newlines + stripped function; agent trace is prompt plus completion. Concatenated arrays are separate per split, uint16. Models must not mix train/heldout; if context windows cross document boundaries this is a stream-LM choice, not additional observations. Run `python prepare_code.py` (numpy, pyarrow, network) and `python prepare_agent.py` (numpy) from this directory. All raw/cache/token/attribution files are local-only; commit scripts and aggregate stats.

Exact proxy action metric: argmax of the four next-byte logits for R/W/T/S, chance 25%; full record metric: greedy generated completion exactly matches reference including newline (EOS optional). Report both with sample counts and don't extrapolate to agentic coding capabilities.

