"""Shared MatchBench protocol for the two closed-model entry points."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ROLE_PROMPT = (
    "You are an expert in visual rule matching. Given a textual instruction "
    "and an image displaying one problem figure with four visual answer options (A, B, C, D), "
    "identify the correct option. Respond with only one letter (A/B/C/D) without explanation.\n"
)


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: empty split or duplicate IDs")
    return rows


def subcategory(row):
    # Keep the fine-grained subtype, e.g. Gap-Completion-Shape.
    return row["image"].rsplit("-", 1)[0]


def select_examples(train, test, shots, seed):
    """Sample without replacement from the same training subtype.

    Use a fresh, local RNG for each shot setting. With fixed input order,
    both providers and all repetitions see exactly the same demonstrations.
    """
    pools = defaultdict(list)
    for row in train:
        pools[subcategory(row)].append(row)
    rng = random.Random(seed)
    examples = {}
    for query in test:
        key = subcategory(query)
        if len(pools[key]) < shots:
            raise ValueError(f"{key}: need {shots} training examples, found {len(pools[key])}")
        examples[query["id"]] = rng.sample(pools[key], shots)
    return examples


def prompt_header(shots):
    if not shots:
        return ROLE_PROMPT
    return ROLE_PROMPT + f"Given the following {shots} examples to learn the visual rule matching task:\n"


def prompt_parts(query, examples, image_dir):
    """Interleave text and JPEG paths. Only demonstrations include answers."""
    parts = [prompt_header(len(examples))]
    for index, example in enumerate(examples, 1):
        parts.extend([
            f"Example{index}:\nInput: Image: ",
            image_dir / example["image"],
            f"\nInstruction: {example['question']}\nOutput: {example['answer']}\n",
        ])
    parts.extend([
        "Input: Image: ",
        image_dir / query["image"],
        f"\nInstruction: {query['question']}\nOutput:",
    ])
    return parts


def parse_args(provider, default_model):
    parser = argparse.ArgumentParser(
        description=(
            f"Run {provider} on MatchBench. For each query, sample without replacement "
            "from the same training subcategory. Reuse the demonstrations across all "
            "repetitions. Each repetition calls the API separately."
        ),
        epilog=(
            f"Offline preview: python code/close_models/{provider}.py --shots 0 1 2 3 "
            "--image-dir PATH_TO_JPEGS --dry-run. After inference, run "
            "python code/evaluation/metrics.py --mode closed --runs 3."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=default_model, help="API model ID")
    parser.add_argument("--shots", type=int, choices=range(4), nargs="+", default=[0],
                        help="Shot settings to run, e.g. --shots 0 1 2 3")
    parser.add_argument("--runs", type=int, default=3, help="Independent API passes per setting")
    parser.add_argument("--seed", type=int, default=42, help="Demonstration sampling seed")
    parser.add_argument("--train-file", type=Path, default=ROOT / "data/train.jsonl")
    parser.add_argument("--test-file", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "data/img",
                        help="Folder containing the full set of MatchBench JPEGs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/closed")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview settings and check image availability without API calls or writes")
    args = parser.parse_args()
    if args.runs < 1 or len(set(args.shots)) != len(args.shots):
        parser.error("--runs must be positive and --shots must contain distinct values")
    return args


def run_experiment(provider, default_model, options, make_predictor):
    args = parse_args(provider, default_model)
    test = read_jsonl(args.test_file)
    train = read_jsonl(args.train_file) if any(args.shots) else []
    for field in ("id", "image"):
        if {row[field] for row in test}.intersection(row[field] for row in train):
            raise ValueError(f"Train and test splits overlap on {field}")

    plans = {}
    images = {row["image"] for row in test}
    for shots in args.shots:
        examples = select_examples(train, test, shots, args.seed)
        images.update(ex["image"] for group in examples.values() for ex in group)
        protocol = {
            "provider": provider, "model": args.model, "options": options,
            "shots": shots, "seed": args.seed, "sampling": "same_train_subcategory",
            "prompt": prompt_header(shots),
        }
        plans[shots] = (examples, protocol)
        print(json.dumps({
            **protocol, "runs": args.runs, "queries": len(test),
            "first_demo_ids": [ex["id"] for ex in examples[test[0]["id"]]],
        }))

    missing = sorted(name for name in images if not (args.image_dir / name).is_file())
    print(f"Required images: {len(images)}, missing: {len(missing)}")
    if args.dry_run:
        return
    if missing:
        raise FileNotFoundError(f"Missing {missing[0]} and {len(missing)-1} others. Check --image-dir.")

    jobs = {
        args.output_dir / f"{provider}_{shots}shot_run{run_id}.jsonl": (shots, run_id)
        for shots in args.shots for run_id in range(args.runs)
    }
    for path in jobs:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Use a fresh --output-dir.")
    predict = make_predictor(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, (shots, run_id) in jobs.items():
        examples, protocol = plans[shots]
        with path.open("x", encoding="utf-8") as stream:
            for query in test:
                demos = examples[query["id"]]
                pred, version, response_id = predict(prompt_parts(query, demos, args.image_dir))
                row = {
                    **query, "pred": (pred or "").strip() or "--",
                    "protocol": protocol, "run_id": run_id,
                    "demo_ids": [ex["id"] for ex in demos],
                    "returned_model": version, "response_id": response_id,
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        print(f"Saved {len(test)} predictions to {path}")
