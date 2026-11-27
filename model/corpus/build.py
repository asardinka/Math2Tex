import argparse
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .io import formulas, json_line, normalize_formula, normalize_text, read_rows, save_json, sha256, valid_row
from .schema import DIFFICULTIES, TOPICS


def derive_seed(seed, *parts):
    key = "/".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def split_families(families, seed):
    groups = defaultdict(list)
    if len({family.id for family in families}) != len(families):
        raise ValueError("Duplicate family ID")
    for family in families:
        groups[family.topic, family.difficulty].append(family)
    strata = list(itertools.product(TOPICS, DIFFICULTIES))
    if set(groups) != set(strata):
        raise ValueError("Family registry does not match the taxonomy")
    splits = {name: {} for name in ("train", "validation", "synthetic_test")}
    for stratum in strata:
        group = sorted(groups[stratum], key=lambda family: family.id)
        if len(group) < 4:
            raise ValueError(f"Need at least 4 distinct families in {stratum}")
        Random(derive_seed(seed, *stratum)).shuffle(group)
        splits["validation"][stratum] = group[:1]
        splits["synthetic_test"][stratum] = group[1:2]
        splits["train"][stratum] = group[2:]
    return splits


class Corpus:
    def __init__(self, seed):
        self.seed = seed
        self.texts = set()
        self.formula_split = {}
        self.rejected = Counter()
        self.rejected_by_family = defaultdict(Counter)
        self.accepted = Counter()
        self.random = {}

    def register(self, row, split):
        if not valid_row(row):
            return "invalid_schema"
        text_key = normalize_text(row["text"])
        formula_keys = set(map(normalize_formula, formulas(row)))
        if text_key in self.texts:
            return "duplicate_text"
        if any(key in self.formula_split and self.formula_split[key] != split for key in formula_keys):
            return "formula_in_other_split"
        self.texts.add(text_key)
        self.formula_split.update(dict.fromkeys(formula_keys, split))
        self.accepted[row["family_id"]] += 1
        return None

    def generate(self, candidates, split, ordinal):
        for family in sorted(candidates, key=lambda item: self.accepted[item.id]):
            if family.id not in self.random:
                self.random[family.id] = Random(derive_seed(self.seed, family.id))
            rng = self.random[family.id]
            for _ in range(100):
                example = family.build(rng)
                row = {
                    "id": f"{split}-{ordinal:07d}",
                    "family_id": family.id,
                    "topic": family.topic,
                    "difficulty": family.difficulty,
                    "text": example.text,
                    "status": example.status,
                    "latex": example.latex,
                    "alternatives": list(example.alternatives),
                }
                reason = self.register(row, split)
                if reason is None:
                    return row
                self.rejected[reason] += 1
                self.rejected_by_family[family.id][reason] += 1
                if reason == "invalid_schema":
                    raise ValueError(f"Invalid reference for {family.id}: {row!r}")
        raise RuntimeError(f"Unable to get unique item {ordinal} for {split}: {[item.id for item in candidates]}")


class Summary:
    def __init__(self):
        self.by_topic = Counter()
        self.by_difficulty = Counter()
        self.by_status = Counter()
        self.by_stratum = defaultdict(Counter)
        self.families = Counter()
        self.unique_formulas = set()

    def add(self, row):
        topic, difficulty = row["topic"], row["difficulty"]
        self.by_topic[topic] += 1
        self.by_difficulty[difficulty] += 1
        self.by_stratum[topic][difficulty] += 1
        self.by_status[row["status"]] += 1
        self.families[row["family_id"]] += 1
        self.unique_formulas.update(map(normalize_formula, formulas(row)))

    def report(self):
        return {
            "count": self.by_topic.total(),
            "by_topic": dict(sorted(self.by_topic.items())),
            "by_difficulty": dict(sorted(self.by_difficulty.items())),
            "by_topic_and_difficulty": dict(sorted(self.by_stratum.items())),
            "by_status": dict(sorted(self.by_status.items())),
            "family_count": len(self.families),
            "by_family": dict(sorted(self.families.items())),
            "unique_formulas": len(self.unique_formulas),
        }


def build(output, seed, train_count, eval_count, closed_path):
    from . import algebra, analysis_topics, optimization, structures

    all_families = algebra.FAMILIES + analysis_topics.FAMILIES + optimization.FAMILIES + structures.FAMILIES
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(seed)
    closed = Summary()
    closed_ids, closed_families = set(), set()
    for row in read_rows(closed_path):
        if row["id"] in closed_ids or row["family_id"] in closed_families:
            raise ValueError(f"Duplicate ID or family in frozen test: {row['id']}")
        reason = corpus.register(row, "closed")
        if reason:
            raise ValueError(f"Frozen test row {row['id']}: {reason}")
        closed_ids.add(row["id"])
        closed_families.add(row["family_id"])
        closed.add(row)
    splits = split_families(all_families, seed)
    if closed_families.intersection(family.id for family in all_families):
        raise ValueError("Frozen test family ID collides with generated family")
    strata = list(itertools.product(TOPICS, DIFFICULTIES))
    Random(derive_seed(seed, "strata")).shuffle(strata)
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "parameters": {"train_count": train_count, "eval_count_per_split": eval_count},
        "family_split": {
            name: {family.id: {"topic": family.topic, "difficulty": family.difficulty}
                   for families in groups.values() for family in families}
            for name, groups in splits.items()
        },
        "files": {"closed": {"sha256": sha256(closed_path), **closed.report()}},
    }
    counts = {"validation": eval_count, "synthetic_test": eval_count, "train": train_count}
    with TemporaryDirectory(dir=output.parent, prefix=".building-") as staging:
        stage = Path(staging) / "data"
        stage.mkdir()
        for split, count in counts.items():
            path = stage / f"{split}.jsonl"
            prefixes = [value for value in (50_000, 150_000, 500_000) if value < count] if split == "train" else []
            summaries = {value: Summary() for value in [*prefixes, count]}
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for i, stratum in enumerate(itertools.islice(itertools.cycle(strata), count), 1):
                    row = corpus.generate(splits[split][stratum], split, i)
                    stream.write(json_line(row))
                    for size, summary in summaries.items():
                        if i <= size:
                            summary.add(row)
            manifest["files"][split] = {
                "sha256": sha256(path),
                **summaries[count].report(),
                "prefixes": {size: summaries[size].report() for size in prefixes},
            }
            print(f"{split}: {count:,}", flush=True)
        manifest["rejected"] = dict(corpus.rejected)
        manifest["rejected_by_family"] = dict(sorted(corpus.rejected_by_family.items()))
        save_json(stage / "manifest.json", manifest)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--closed", type=Path, default=Path("evaluation/closed_v1.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=500_000)
    parser.add_argument("--eval", type=int, default=768)
    args = parser.parse_args()
    if min(args.train, args.eval) < len(TOPICS) * len(DIFFICULTIES):
        parser.error("each split must contain at least one row per topic and difficulty")
    build(args.out, args.seed, args.train, args.eval, args.closed)
