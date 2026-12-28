"""Evaluate every requested run on the same test split, or fail explicitly."""

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def to_jsonl(data, path):
    with path.open("w", encoding="utf-8") as stream:
        for row in data:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_valid_simple(s, pattern_str):
    simple_pattern = re.compile(pattern_str, re.IGNORECASE | re.DOTALL)
    matches = simple_pattern.findall(s)
    return matches[0] if len(matches) == 1 else None


def parse_pred(d):
    pred = d['pred'].split('\n\n')[-1].strip()

    raw_patterns = ["{char}", "**{char}**", "({char})", "**({char})**", "option {char}", "**option {char}**"]
    patterns2label = {}
    pattern_list = []
    for i in range(4):
        lower_char = chr(ord('a') + i)
        for raw_pattern in raw_patterns:
            pattern = raw_pattern.format(char=lower_char)
            patterns2label[pattern] = lower_char
            pattern_list.append(pattern)
    pattern_str = "|".join(re.escape(c) for c in pattern_list)
    bounded_pattern_str = "|".join(f"(?<!\\w){re.escape(c)}(?!\\w)" for c in pattern_list)

    answer_patterns = [
        re.compile(rf'^({pattern_str})$', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.* is:?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.* is option?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.*answer:?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.*answer\*\*:?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.*output:?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.*output\*\*:?[\s\n]*({pattern_str})', re.IGNORECASE | re.DOTALL),
        re.compile(rf'.*({pattern_str}) is the correct', re.IGNORECASE | re.DOTALL),
    ]

    for answer_pattern in answer_patterns:
        match = answer_pattern.search(pred)
        if match:
            pred = match.group(1)

    if pred.lower() in patterns2label:
        return patterns2label[pred.lower()]
    simple_pred = is_valid_simple(pred, bounded_pattern_str)
    if simple_pred and simple_pred.lower() in patterns2label:
        return patterns2label[simple_pred.lower()]
    return None


def judge(data):
    for d in data:
        pred = parse_pred(d)
        gold = d['answer'].lower()
        extracted_ans = pred or ''
        d['extracted_ans'] = extracted_ans
        d['correct'] = 1 if extracted_ans == gold else 0


def init_cnt(num_options):
    d = {}
    for i in range(num_options):
        d[chr(ord('a') + i)] = {'tp': 0, 'fp': 0, 'fn': 0}
    return d


def cal_prf(inf):
    counter = init_cnt(4)
    for d in inf:
        if not d['extracted_ans']:
            counter[d['answer'].lower()]['fn'] += 1
        else:
            if d['correct']:
                counter[d['extracted_ans']]['tp'] += 1
            else:
                counter[d['extracted_ans']]['fp'] += 1
                counter[d['answer'].lower()]['fn'] += 1
    def compute_macro_prf(cnt, num_options):
        ps, rs, f1s = [], [], []
        for c in cnt.values():
            tp, fp, fn = c['tp'], c['fp'], c['fn']
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            ps.append(p)
            rs.append(r)
            f1s.append(f1)
        return sum(ps)/num_options, sum(rs)/num_options, sum(f1s)/num_options

    p, r, f1 = compute_macro_prf(counter, 4)
    return {
        'p': p,
        'r': r,
        'f1': f1,
    }


def init_cnt_acc(num_options):
    d = {}
    for i in range(num_options):
        d[chr(ord('a') + i)] = {'correct': 0, 'total': 0}
    return d


def cal_acc(inf, metrics):
    num_correct = len([d for d in inf if d['correct']])
    metrics['acc'] = num_correct / len(inf)

    counter = {}
    for d in inf:
        entry_type = d['image'].rsplit('-', 2)[0]
        if entry_type not in counter:
            counter[entry_type] = init_cnt_acc(4)
        if d['correct']:
            counter[entry_type][d['answer'].lower()]['correct'] += 1
        counter[entry_type][d['answer'].lower()]['total'] += 1
    for entry_type in counter:
        counter[entry_type]['acc'] = sum([m['correct'] for m in counter[entry_type].values()]) / sum([m['total'] for m in counter[entry_type].values()])
        for i in range(4):
            counter[entry_type][chr(ord('a') + i)]['acc'] = counter[entry_type][chr(ord('a') + i)]['correct'] / counter[entry_type][chr(ord('a') + i)]['total'] if counter[entry_type][chr(ord('a') + i)]['total'] else 0
    metrics['acc_per_type'] = counter


def merge_metrics(dicts, ndigits=2):
    def recursive_avg(ds):
        result = {}
        for k in ds[0].keys():
            values = [d[k] for d in ds]
            if isinstance(values[0], dict):
                result[k] = recursive_avg(values)
            else:
                avg = sum(values) / len(values)
                result[k] = round(avg*100, ndigits) if k in ['acc', 'p', 'r', 'f1'] else round(avg, ndigits)
        return result
    return recursive_avg(dicts)


def model_names(folder):
    order = folder / "order.txt"
    if order.is_file():
        return [s.strip() for s in order.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    return sorted({
        re.sub(r"_run\d+$", "", path.stem)
        for path in folder.glob("*.jsonl") if not path.stem.endswith("_judge")
    })


def run_paths(folder, model, runs):
    paths = [folder / f"{model}_run{i}.jsonl" for i in range(runs)]
    # Unnumbered predictions are only valid for an explicit single-run evaluation.
    single = folder / f"{model}.jsonl"
    if runs == 1 and single.is_file():
        if paths[0].is_file():
            raise ValueError(f"Ambiguous files: {single} and {paths[0]}")
        return [single]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{model}: expected {runs} runs, missing {path}")
    return paths


def validate_run(rows, path, reference, run_id, model):
    if len(rows) != len(reference) or {r["id"] for r in rows} != reference.keys():
        raise ValueError(f"{path}: missing, extra or duplicate test IDs")
    protocol = rows[0].get("protocol")
    for row in rows:
        query = reference[row["id"]]
        if any(row[key] != query[key] for key in ("image", "question", "answer")):
            raise ValueError(f"{path}: test entry {row['id']} does not match the split")
        if row.get("synthetic_projection"):
            raise ValueError(f"{path}: projected data cannot be scored as a model run")
        if row.get("protocol") != protocol or row.get("run_id", run_id) != run_id:
            raise ValueError(f"{path}: inconsistent protocol or run ID")
        if protocol is not None:
            expected_name = f"{protocol['provider']}_{protocol['shots']}shot"
            if (model != expected_name or row.get("run_id") != run_id
                    or len(row["demo_ids"]) != protocol["shots"]):
                raise ValueError(f"{path}: run metadata does not match {model} run {run_id}")
    return protocol


def eval_multirun(folder, model, runs, reference, save_judge=False):
    metrics_by_run = []
    details = []
    for run_id, path in enumerate(run_paths(folder, model, runs)):
        rows = read_jsonl(path)
        protocol = validate_run(rows, path, reference, run_id, model)
        demos = {row["id"]: row.get("demo_ids") for row in rows}
        if run_id == 0:
            first_protocol, first_demos = protocol, demos
        elif protocol != first_protocol or demos != first_demos:
            raise ValueError(f"{path}: settings or demonstrations changed between repetitions")
        judge(rows)
        metrics = cal_prf(rows)
        cal_acc(rows, metrics)
        metrics_by_run.append(metrics)
        details.append({
            "file": path.name, "n": len(rows),
            **{key: round(metrics[key] * 100, 2) for key in ("p", "r", "f1", "acc")},
        })
        if save_judge:
            to_jsonl(rows, path.with_name(f"{path.stem}_judge.jsonl"))

    # Average unrounded metrics over independent calls, not over pooled predictions.
    result = merge_metrics(metrics_by_run)
    result.update(num_runs=len(details), per_run=details, protocol=first_protocol)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="closed", help="Subdirectory under --results-root")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--test-file", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--models", nargs="+", help="Groups such as gpt_0shot gemini_0shot")
    parser.add_argument("--runs", type=int, default=3,
                        help="Require run0 through runN-1 (default 3). Use 1 for a single file.")
    parser.add_argument("--save-judge", "--save_judge", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    folder = args.results_root / args.mode
    models = args.models or model_names(folder)
    if not models or len(models) != len(set(models)):
        parser.error(f"Expected distinct model groups in {folder}")
    test = read_jsonl(args.test_file)
    reference = {row["id"]: row for row in test}
    if not test or len(reference) != len(test):
        parser.error("Test split is empty or contains duplicate IDs")
    results = {
        model: eval_multirun(folder, model, args.runs, reference, args.save_judge)
        for model in models
    }
    output = args.output or args.results_root / "eval" / f"{args.mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(models)} groups ({args.runs} runs each) to {output}")


if __name__ == "__main__":
    main()
