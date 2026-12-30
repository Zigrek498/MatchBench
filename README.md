# MatchBench: Benchmarking Visual Matching Reasoning in Multimodal Large Language Models

[Annotations](data/all.jsonl) · [Dataset](#dataset) · [Offline checks](#offline-checks) · [Closed models](#closed-models) · [Open models](#open-models) · [Evaluation](#evaluation) · [License](#license)

MatchBench contains **5,731 manually annotated visual matching questions** across five categories and 14 subtypes. Each image shows a problem figure and four possible answers. The model reads the instruction, compares the figures and returns a single letter from A to D.

The questions draw on educational platforms, social media and generative AI sources. Annotation included constructing distractors from common errors, filtering out questions solvable from text alone and reviewing the remaining examples in multiple rounds.

![Examples from MatchBench and other visual matching benchmarks. Q denotes the question and A the answer.](illustrations/comparison.png)

## Dataset

The [split statistics figure](illustrations/split.png) and the table below show the number of records in [train.jsonl](data/train.jsonl), [dev.jsonl](data/dev.jsonl) and [test.jsonl](data/test.jsonl) in this repository. The three splits have disjoint IDs and together cover [all.jsonl](data/all.jsonl). Each percentage is the category's share of all 5,731 questions.

| Category | Train | Dev | Test | Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Composition | 462 | 65 | 135 | 662 | 11.55% |
| Geometric transformation | 579 | 82 | 167 | 828 | 14.45% |
| Visual completion | 820 | 116 | 237 | 1,173 | 20.47% |
| Attribute consistency | 1,822 | 258 | 525 | 2,605 | 45.45% |
| 2D–3D correspondence | 323 | 46 | 94 | 463 | 8.08% |
| **MatchBench** | **4,006** | **567** | **1,158** | **5,731** | **100%** |

![Number of questions in each of the 14 matching subtypes](illustrations/classification.png)

Each JSONL line contains one question. The `image` field names the JPEG, which contains all four choices. The `answer` field holds the reference letter for scoring. The scripts do not require an `options` field.

```json
{"id": 1, "image": "Transformation-Reflection-00001.jpg", "question": "Choose the option that shows the original image mirrored.", "answer": "A"}
```

**Images.** [data/img/](data/img/) contains all **5,731 JPEGs** for the train, dev and test splits. Each record resolves to `data/img/<image>`. For example, [the image for question 1](data/img/Transformation-Reflection-00001.jpg) includes the problem and all four choices. The default paths cover both test questions and training demonstrations.

## Offline checks

Run the commands below from the repository root. The tests and previews use the Python standard library and make no API calls.

```bash
python -B -m unittest discover -s code/tests -v
python -B code/close_models/gpt.py --shots 0 1 2 3 --dry-run
python -B code/close_models/gemini.py --shots 0 1 2 3 --dry-run
```

The previews show the prompt, requested model, example IDs for the first query and missing image count. With the files in this repository, both commands should report `Required images: 4396, missing: 0`. This count covers the test images and the distinct training images sampled across the four shot settings with seed 42. Use `--image-dir /path/to/images` only if your JPEGs are elsewhere.

## Closed models

These settings describe the current scripts. For a particular experiment, use the saved protocol and response metadata to identify the model and settings for that run.

| Script | Default model ID | Request settings | API key variable |
| --- | --- | --- | --- |
| [gpt.py](code/close_models/gpt.py) | `gpt-6.2-astra` | `reasoning.effort=low`, `text.verbosity=low` | `OPENAI_API_KEY` |
| [gemini.py](code/close_models/gemini.py) | `gemini-3.8-flash` | `thinking_level=LOW` | `GEMINI_API_KEY` |

Both scripts use the [visual rule matching prompt and sampling code](code/close_models/util.py). Each test query includes its image and instruction. Only demonstrations include the answer.

- **Shots.** The default is zero-shot. Use `--shots 0 1 2 3` to run all four settings.
- **Sampling.** For each query, the script draws examples without replacement from the same training subtype. It derives the subtype by removing the final numeric suffix and extension from the image filename. For example, `Gap-Completion-Shape-00001.jpg` belongs to `Gap-Completion-Shape`.
- **Repetitions.** Each shot setting starts with seed `42` by default. With the same input order and seed, both providers use the same demonstrations for a given query and shot count. Each of the three passes makes separate API requests while keeping those demonstrations fixed.

For live inference, install the [provider SDKs](code/requirements/requirements_closed.txt) and set the relevant API key in your environment. Use `--model` to select another available model ID. **Live requests may incur charges.** Each command below makes 13,896 requests for a complete run over 1,158 questions, four shot settings and three passes, before retries.

```bash
python -m pip install -r code/requirements/requirements_closed.txt
python code/close_models/gpt.py --shots 0 1 2 3 --runs 3 --seed 42
python code/close_models/gemini.py --shots 0 1 2 3 --runs 3 --seed 42
```

The scripts write one file per setting and pass, such as `results/closed/gpt_3shot_run0.jsonl`. Each row includes the prediction, protocol, run ID, demonstration IDs and the model version and response ID returned by the provider when available. Use a fresh `--output-dir` for another experiment. Existing prediction files are never overwritten by these two scripts.

## Open models

The [inference scripts](code/open_models/inference/) read `data/test.jsonl` and use [config.py](code/open_models/inference/config.py) for paths and the visual rule matching prompt. Install the dependencies for your chosen model and place its weights under `models/<organization>/<model>`. Set `MATCHBENCH_MODEL_DIR` to change the directory that contains the organization folders and `MATCHBENCH_IMAGE_DIR` to override the default `data/img/` directory.

For example, [llava.py](code/open_models/inference/llava.py) loads `lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct`. It writes a single prediction file to `results/base/llava.jsonl`. Save any previous file before running the script again.

```bash
python code/open_models/inference/llava.py
```

### Fine-tuning

The [fine-tuning scripts](code/open_models/finetune/) are templates. For Swift, install the matching environment using [Swift 3 dependencies](code/requirements/requirements_swift3.txt) or [Swift 4 dependencies](code/requirements/requirements_swift4.txt) as a starting point. Install the corresponding `swift` CLI and replace the `xxx` values for `--dataset` and `--output_dir` with a Swift-compatible training dataset and a checkpoint directory. Then run the chosen script from the repository root.

```bash
bash code/open_models/finetune/llava.sh
```

[Phi fine-tuning](code/open_models/finetune/phi.sh) uses Accelerate and the train and dev annotations directly. Set its output directory before running it. It reads images from `data/img/` unless you set `MATCHBENCH_IMAGE_DIR`.

## Evaluation

[metrics.py](code/evaluation/metrics.py) reads prediction groups from `results/<mode>/` and writes `results/eval/<mode>.json` by default. Use the same test split and run count as inference. For example, the following commands evaluate the three-pass closed-model files and the single LLaVA file, respectively.

```bash
python code/evaluation/metrics.py --mode closed --runs 3
python code/evaluation/metrics.py --mode base --models llava --runs 1
```

For three passes, every selected group must have `_run0.jsonl`, `_run1.jsonl` and `_run2.jsonl` files. The evaluator checks the test records and requires the protocol and demonstration IDs to agree across repetitions. Missing or inconsistent runs stop evaluation. Use `--runs 1` explicitly for a single unnumbered file.

The report includes per-run scores, overall accuracy, macro precision, recall and F1 over A–D, and accuracy by category and reference option. The evaluator averages unrounded scores across runs, then reports percentages to two decimal places. Use `--save-judge` to write the parsed answers and correctness flags alongside the predictions.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
