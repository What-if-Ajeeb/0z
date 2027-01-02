#!/usr/bin/env python3
"""Read-only verification of P7 Variant A sample-draw vs target-turn accounting.

Replays the deterministic P7 training schedule from the materialized Variant A
mixture file and checks the manifest, token counts, and assistant-target-turn
reconciliation. Writes nothing.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
P7 = ROOT / "checkpoints/experiments/p7-data-mixture"
MANIFEST = P7 / "mixture_manifest.json"
MIXTURE = P7 / "variant_a/data/train_mixture.jsonl"
TOKEN_STATS = P7 / "preflight/variant_a_mixture_token_stats.tsv"
SEED = 42
DRAWS = 7000
MASK64 = (1 << 64) - 1


class RustRng:
    """Exact replica of zero-core::rng::Rng (SplitMix64 + xorshift64*)."""

    def __init__(self, seed: int):
        self.state = (seed + 0x9E3779B97F4A7C15) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def gen_range(self, n: int) -> int:
        return self.next_u64() % n


def shuffle(order: list[int], rng: RustRng) -> None:
    for i in range(len(order) - 1, 0, -1):
        j = rng.gen_range(i + 1)
        order[i], order[j] = order[j], order[i]


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = manifest["variants"]["variant_a"]["realized_training_schedule_seed42"]

    with MIXTURE.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    with TOKEN_STATS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(records) != len(rows):
        raise SystemExit(f"record/TSV length mismatch: {len(records)} != {len(rows)}")

    for row, rec in zip(rows, records):
        if row["id"] != rec["id"]:
            raise SystemExit(f"order/ID mismatch: {row['id']} != {rec['id']}")
        for key in (
            "reasoning_targets",
            "nonreasoning_targets",
            "input_tokens",
            "supervised_tokens",
            "samples",
        ):
            row[key] = int(row[key])
        rt = nt = 0
        for message in rec["messages"]:
            if message.get("role") != "assistant":
                continue
            reasoning = message.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                rt += 1
            else:
                nt += 1
        if (rt, nt) != (row["reasoning_targets"], row["nonreasoning_targets"]):
            raise SystemExit(f"assistant-target mismatch for {row['id']}")

    order = list(range(len(rows)))
    rng = RustRng(SEED)
    shuffle(order, rng)
    ptr = 0
    epochs = 0
    seen: set[str] = set()
    categories: Counter[str] = Counter()
    assistant_turns_per_draw: Counter[int] = Counter()
    reasoning_turns = nonreasoning_turns = 0
    input_tokens = supervised_tokens = 0
    extra_turns = 0

    for _ in range(DRAWS):
        if ptr >= len(order):
            ptr = 0
            epochs += 1
            shuffle(order, rng)
        idx = order[ptr]
        ptr += 1
        row = rows[idx]
        rec = records[idx]
        seen.add(row["id"])
        rt = row["reasoning_targets"]
        nt = row["nonreasoning_targets"]
        n_asst = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
        assistant_turns_per_draw[n_asst] += 1
        extra_turns += n_asst - 1
        categories[f"{rt}r_{nt}n"] += 1
        reasoning_turns += rt
        nonreasoning_turns += nt
        input_tokens += row["input_tokens"]
        supervised_tokens += row["supervised_tokens"]

    target_turns = reasoning_turns + nonreasoning_turns
    checks = {
        "sample_draws_equal_1750_updates_x_batch4": DRAWS == 1750 * 4,
        "schedule_reasoning_turns_match_manifest": reasoning_turns == expected["draws_reasoning_targets"],
        "schedule_nonreasoning_turns_match_manifest": nonreasoning_turns == expected["draws_nonreasoning_targets"],
        "schedule_reasoning_fraction_match_manifest": abs(
            reasoning_turns / target_turns - expected["draws_reasoning_fraction"]
        ) < 1e-15,
        "schedule_input_tokens_match_manifest": input_tokens == expected["trainer_tokens_seen_input_tokens"],
        "schedule_supervised_mask_tokens_match_manifest": supervised_tokens == expected["supervised_assistant_mask_tokens"],
        "schedule_unique_ids_match_manifest": len(seen) == expected["unique_ids_drawn"],
        "schedule_epochs_match_manifest": epochs == expected["full_epochs_completed_before_partial"],
        "target_turns_equal_sample_draws_plus_extra_turns": target_turns == DRAWS + extra_turns,
        "target_turns_equal_reasoning_plus_nonreasoning": target_turns == reasoning_turns + nonreasoning_turns,
        "multi_turn_draws_equal_extra_turns": assistant_turns_per_draw[2] == extra_turns,
        "source_records_equal_3495": len(records) == 3495,
        "source_assistant_target_turns_equal_3659": sum(
            row["reasoning_targets"] + row["nonreasoning_targets"] for row in rows
        ) == 3659,
        "source_reasoning_targets_equal_2910": sum(row["reasoning_targets"] for row in rows) == 2910,
        "source_nonreasoning_targets_equal_749": sum(row["nonreasoning_targets"] for row in rows) == 749,
    }

    result = {
        "audit": "P7 Variant A training sample-draw / assistant-target-turn reconciliation",
        "sources": [
            str(MIXTURE.relative_to(ROOT)),
            str(TOKEN_STATS.relative_to(ROOT)),
            str(MANIFEST.relative_to(ROOT)),
        ],
        "unit_definitions": {
            "training_sample_draw": (
                "One trainer sample draw = one whole materialized JSONL record selected for a batch slot. "
                "1,750 optimizer updates x batch size 4 = 7,000 sample draws. Not a token or assistant turn."
            ),
            "assistant_target_turn": (
                "One supervised assistant message turn (mask=1). Single-turn records contribute one target turn; "
                "two-assistant-turn records contribute two. Both turns in multi-turn records are supervised."
            ),
            "tokens": (
                "input_tokens / trainer tokens_seen counts input-feed tokens; supervised_tokens counts "
                "assistant mask-positive tokens. Neither is a sample draw or target-turn count."
            ),
        },
        "source_dataset": {
            "records": len(records),
            "assistant_target_turns": sum(
                row["reasoning_targets"] + row["nonreasoning_targets"] for row in rows
            ),
            "reasoning_target_turns": sum(row["reasoning_targets"] for row in rows),
            "nonreasoning_target_turns": sum(row["nonreasoning_targets"] for row in rows),
            "reasoning_fraction": sum(row["reasoning_targets"] for row in rows)
            / sum(row["reasoning_targets"] + row["nonreasoning_targets"] for row in rows),
        },
        "realized_schedule": {
            "sample_draws": DRAWS,
            "optimizer_updates": 1750,
            "batch_size": 4,
            "full_epochs_completed_before_partial": epochs,
            "unique_ids_drawn": len(seen),
            "assistant_turns_per_record_draw": {str(k): v for k, v in sorted(assistant_turns_per_draw.items())},
            "two_turn_record_draws": assistant_turns_per_draw[2],
            "extra_assistant_target_turns_from_multi_turn_records": extra_turns,
            "assistant_target_turn_draws": target_turns,
            "reasoning_target_turn_draws": reasoning_turns,
            "nonreasoning_target_turn_draws": nonreasoning_turns,
            "reasoning_fraction": reasoning_turns / target_turns,
            "record_category_draws": {k: categories[k] for k in sorted(categories)},
            "input_feed_tokens": input_tokens,
            "supervised_assistant_mask_tokens": supervised_tokens,
        },
        "reconciliation": {
            "equation": (
                "7,000 whole-record sample draws + 328 extra turns from 328 two-assistant-turn record draws "
                "= 7,328 assistant-target-turn draws = 5,828 reasoning + 1,500 non-reasoning."
            ),
            "sample_draws": DRAWS,
            "extra_assistant_target_turns": extra_turns,
            "assistant_target_turn_draws": target_turns,
            "reasoning_target_turn_draws": reasoning_turns,
            "nonreasoning_target_turn_draws": nonreasoning_turns,
            "reasoning_target_fraction": reasoning_turns / target_turns,
            "note": (
                "The 7,000 denominator is sample draws, not assistant target turns. The 79.53% reasoning "
                "fraction uses 5,828 / 7,328 assistant-target turns."
            ),
        },
        "checks": checks,
        "all_ok": all(checks.values()),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
