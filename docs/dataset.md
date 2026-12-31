# Dataset Plan

Target corpus: ~30B tokens, built in-house (no third-party datasets/APIs).

## Mix (v0)

| Source | Share | Tokens |
|---|---|---|
| English text/web | 50–55% | ~15–16B |
| English code (permissive) | 15–20% | ~5–6B |
| Bangla | 12–15% | ~4–5B |
| Hindi / Devanagari | 10–12% | ~3–4B |
| Instructions / identity / translation pairs | 2–5% | ~0.5–1B |

Small validation corpus first: ~1–2B tokens (English 70%, Bangla 15%, Devanagari 10%, code 5%).

## Sources

- Wikipedia / Wikisource / Wiktionary dumps (bn, hi, en)
- Project Gutenberg, public-domain Bangla books
- arXiv, government documents
- Common Crawl WARC/WET (language filtered)
- Permissively licensed code (MIT / Apache-2.0 / BSD)
- StackExchange data dump (CC BY-SA)
- Own crawler respecting `robots.txt`

## Pipeline (crates/zero-data)

1. **Collect** (`fetch`, `dump`) — download dumps/segments, crawl
2. **Extract** — HTML→text, PDF→text, raw code
3. **Script / Lang ID** — Bangla / Devanagari script detection + English lang ID
4. **Clean** — boilerplate/URL removal, length & quality filters, unsafe/PII filter
5. **Normalize** — Unicode NFC, careful handling of Bangla/Devanagari conjuncts
6. **Dedup** — exact hash + MinHash near-dedup
7. **Tokenize** — own BPE, packed `.0zdata` shards (u16 token IDs)
8. **Split** — deterministic train/val by document hash, eval decontamination

## Implemented pipeline (`crates/zero-data`)

Pure Rust (std + own crates). Intermediate documents use a small length-prefixed
`.0zdocs` stream format (`record.rs`). Binaries:

```sh
# manifest lines: `source [TAB dest]` (local file/dir, or plain http:// URL)
0z-data-fetch   --manifest manifest.txt --out staged/
0z-data-extract --input staged/ --out docs.0zdocs        # HTML->text, skips binary
0z-data-clean   --input docs.0zdocs --out clean.0zdocs   # lang ID, quality, exact+MinHash dedup
0z-data-tok     --input clean.0zdocs --vocab tok.0ztok --out shards/ \
                --tokens-per-shard 1000000 --val-permille 10
0z-data-pack    --out-dir packed/ --name train --tokens-per-shard 1000000 shards/train-*.0zdata
```

Libraries:

- `langid`: deterministic Unicode-range script counts; 25% Bangla/Devanagari
  letter share classifies bn/hi, code-marker density classifies code, else en.
- `clean`: conservative line-aware normalization preserving Bangla and
  Devanagari combining marks, newlines and code indentation (tabs expand to 4
  spaces); URL/email/phone stripping; min chars/words, symbol/digit ratio, line
  repetition filters; simple HTML-to-text with entity decoding.
- `dedup`: 128-bit normalized-text exact dedup + MinHash LSH (128 hashes, 32
  bands, 5-word shingles default) with exact Jaccard verification.
- `tokenize`: own BPE (`<|bos|>`/`<|eos|>` optional), deterministic val split
  by FNV hash permille, `.0zdata` u16 shard packing and re-sharding.

## Training/instruction data

- Pretraining/mid-training consume tokenized `.0zdata` shards (or directories)
  concatenated in sorted order; `0z train --stage pretrain|midtrain` handles
  window/document sampling, shuffling, validation and checkpoints.
- Post-training/fine-tuning consume JSONL instruction/chat records
  (`messages`, `prompt`+`response`, `user`+`assistant`, or
  `instruction`+`input`+`output`). They are tokenized with the model's own
  `.0ztok` and masked using the exact serving chat template; see
  `docs/training.md`. Tokenized chat shards can also be used with
  `--stage posttrain --vocab FILE.0ztok` (auto document-aligned + prompt mask).

## Storage

30B tokens ≈ 60 GB as `u16` in `.0zdata` shards; memmapped during training.
Train server needs 200 GB–1 TB disk.
