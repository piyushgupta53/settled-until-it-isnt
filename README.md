# settled-until-it-isnt

Belief trails from ~17,000 mid-reasoning interruptions of DeepSeek-R1-Distill-Qwen-1.5B and -7B on 400 math problems (GSM8K + MATH-500): at every sentence boundary of each chain of thought, the model was forced to state its current answer. This dataset records what those answers were, when they stabilized, and when they changed after stabilizing.

## Contents

```
notebook.py                the marimo pipeline that generated everything
                           (generation, interruptions, lock-in analysis, probes, controls)
data/
  prompts.json             exact prompts, forcing suffixes, sampling settings, pid mapping
  traces_*.json            usable solutions as raw token ids, per model: prompt_ids,
                           gen_ids, think_end position, parsed final answer, censoring flag
  rollouts_*.json          every forced-answer interruption, per checkpoint per suffix:
                           parsed answer ("ans"), mean logprob of chosen tokens ("conf"),
                           first-answer-token entropy ("ent")
  probe_meta_*.json        per-checkpoint metadata: key (pid-tid), position, run length,
                           locked flag, will-flip label, eq-final flag, entropy, confidence
  summary_*.json           per-model headline numbers as computed by the pipeline
  corrected_stats.json     decision-point statistics: hold rates and flip conditionals with
                           problem-clustered bootstrap CIs, entropy/probe AUROCs on matched
                           examples, token-level theater fractions, 200-trace
                           suffix-paraphrase control
```

Hidden-state activation caches (~1 GB fp16) are excluded for size; `notebook.py` regenerates them from `traces_*.json` in under an hour on one GPU.

## Reading a belief trail

Keys are `"{pid}-{tid}"` (problem id, trace id). `rollouts_*.json[key]["acr"]["ans"]` is the model's forced answer at each checkpoint, in order. Example: problem 2 (GSM8K's house-flip problem, gold answer 70000), trace 0, 7B model:

```
20000, 120000, 120000, 120000, 120000, 120000, 70000, 70000, 70000
```

Five consecutive checkpoints on a wrong answer, then repaired late. `["acr"]["ent"][i]` is the entropy of the first answer token at checkpoint `i` (2.0 at the fake settling above). Problem text and gold answers come from the source datasets via the pid mapping in `data/prompts.json`.

## Reproducing

`notebook.py` is a [marimo](https://marimo.io) notebook with inline dependencies:

```
uvx marimo edit --sandbox notebook.py
```

Needs a CUDA GPU (~16 GB VRAM for the 7B); a few GPU-hours per model end to end. All stages cache into `data/` keyed by model tag, so partial re-runs are incremental. The trail and lock-in analyses reproduce from the JSONs alone, no GPU.

## License

MIT. Problems are from [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500); models are [DeepSeek-R1-Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B).
