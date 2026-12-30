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
8. **Split** — train/val, eval decontamination

## Storage

30B tokens ≈ 60 GB as `u16` in `.0zdata` shards; memmapped during training.
Train server needs 200 GB–1 TB disk.
