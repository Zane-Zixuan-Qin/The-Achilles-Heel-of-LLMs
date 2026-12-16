# The Achilles' Heel of LLMs: How Altering a Handful of Neurons Can Cripple Language Abilities

**ICLR 2026** · Zixuan Qin, Qingchen Yu, Kunlin Lyu, Zhaoxin Fan, Yifan Sun

[Project page and interactive results](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/) · [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fba326de14793ec69b34f5dd8bff205a-Abstract-Conference.html) · [arXiv:2510.10238](https://arxiv.org/abs/2510.10238) · [PDF](https://arxiv.org/pdf/2510.10238) · [OpenReview](https://openreview.net/forum?id=pJoSE7Cvj0) · [Hugging Face Papers](https://huggingface.co/papers/2510.10238) · [Related work](#related-work) · [Run the code](#quick-start) · [BibTeX](#citation)

**Can ablating just a few neurons cause a large language model to lose its language abilities?** In Qwen2.5-72B-Instruct, masking three carefully selected neurons raised WikiText-103 perplexity from 10.23 to 22,400. On the same model, scores on all seven downstream benchmarks fell to zero.

**Which neurons jointly sustain general language ability across tasks?** To study this question in mechanistic interpretability and LLM robustness, we perturb input embeddings to rank candidate neurons, then test how masking them together affects language modeling and generation. This repository contains the official implementation of **Perturbation-based Causal Identification of Critical Neurons**.

## LLM neuron localization by perturbation and ablation

Across 21 models from 0.5B to 72B parameters, we found sets of **3 to 45 critical neurons**. The number depends on the model and the ranking procedure. The table shows three examples from [Table 1](https://arxiv.org/html/2510.10238v2#S4.T1).

| Model | Neurons masked | WikiText-103 perplexity | C4 perplexity |
| --- | ---: | ---: | ---: |
| Qwen2.5-72B-Instruct | 3 | 10.23 → 22,400 | 10.72 → 14,000 |
| DeepSeek-R1-Distill-Llama-70B | 3 | 7.86 → 22,100 | 11.34 → 18,400 |
| Gemma-7B | 3 | 9.98 → 6.25 × 10²¹ | 11.41 → 1.32 × 10²⁰ |

Perplexity measures how well the model predicts the next token. Lower is better. The roughly 20-order-of-magnitude increase occurred in Gemma-7B.

![Progressive masking in DeepSeek-R1-Distill-Llama-70B. The model still ranks Paris first after two neurons are masked. After the third, Paris falls to rank 30,698.](assets/motivation.png)

### Where are the critical neurons?

They cluster in early and late transformer layers, especially in the MLP down-projection (`down_proj`). In progressive masking experiments, perplexity often stays close to baseline until one more neuron is masked. This sharp phase transition appears across model families. See [Figure 2](https://arxiv.org/html/2510.10238v2#S4.F2) and [generation examples](https://arxiv.org/html/2510.10238v2#A1.SS5).

## Related work

**When a neuron intervention hurts one task, did it disrupt that skill or language generation more broadly?** This distinction matters for neuron localization, editing and pruning. A practical check is to measure held-out perplexity and performance on unrelated tasks alongside the target score. Our [language modeling results](https://arxiv.org/html/2510.10238v2#S4.T1) and [seven downstream benchmarks](https://arxiv.org/html/2510.10238v2#S4.T2) illustrate how both can fail together.

| Research question | Connection to critical neuron ablation |
| --- | --- |
| Do neurons encode specific facts or languages? | [Knowledge neurons](https://arxiv.org/abs/2104.08696) and [language-specific neurons](https://arxiv.org/abs/2402.16438) link activations to particular content or languages. Our study tests whether a small set is necessary for language performance across tasks. Whether these sets overlap remains open. |
| Do the largest activations identify the most important neurons? | Work on [massive activations](https://arxiv.org/abs/2402.17762) studies activation outliers. In our [comparison experiments](https://arxiv.org/html/2510.10238v2#S4.F3), ranking by sensitivity to perturbations exposed sharper failures than ranking by activation or gradient magnitude. |
| How do critical neurons relate to super-neurons and super weights? | [Super-neurons](https://arxiv.org/html/2505.11611v3#S3.SS6) are studied through polysemanticity. [Super weights](https://arxiv.org/abs/2411.07191) are individual learned parameters. Our causal intervention zeros groups of output channels across token positions during inference. |
| Does sparse neuron ablation affect multimodal models? | Our experiments cover text LLMs. [Subsequent work on vision-language models](https://arxiv.org/html/2512.00918v2#S4) investigates how ablating sparse neuron sets affects the language core of multimodal systems. |

Compare [neuron localization methods and controls](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/llm-neuron-localization/) or [download the 42 model–dataset measurements](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/critical_neuron_masking.csv) from Table 1.

See [Section 2](https://arxiv.org/html/2510.10238v2#S2) for the literature review and [Appendix A.11](https://arxiv.org/html/2510.10238v2#A1.SS11) for open questions about mechanisms and pruning.

## Quick start

Run the Bash commands below from the repository root in the same shell. The scripts use FP16 and automatic GPU placement. The paper used four 80 GB NVIDIA A800 GPUs. Memory use depends on the checkpoint, input length and number of perturbations.

This example uses Llama-3.2-3B-Instruct. You need access to the [gated checkpoint](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and an authenticated Hugging Face account to download it. If you already have a local checkpoint, set `MODEL` to its directory and skip the login and download.

```bash
python -m pip install -r requirements.txt accelerate huggingface_hub
MODEL=./models/llama-3.2-3b
hf auth login
hf download meta-llama/Llama-3.2-3B-Instruct --local-dir "$MODEL"
```

### 1. Rank candidate neurons

[Stage 1](method/1_importance_evaluation.py) measures the mean absolute change in activations over repeated Gaussian perturbations of the input embeddings. Use a passage longer than 10 tokens. The example uses the paper's noise scale (5) and sample count (100).

```bash
TEXT="The polar bear is a marine mammal that spends much of its life on sea ice in the Arctic Ocean."
mkdir -p neurons results
RANKING=./neurons/importance_ranked_neurons.json
python method/1_importance_evaluation.py \
    --model_path "$MODEL" --input_text "$TEXT" \
    --noise_scale 5 --num_samples 100 --output_file "$RANKING"
```

The JSON field `top_neurons` contains up to 10,000 ranked entries. Stage 1 records token positions, so multiple entries can refer to the same output channel. Stage 2 masks each selected channel across positions. Keep the ranking for both identification and dataset evaluation.

### 2. Identify the critical set

[Stage 2](method/2_neuron_identification.py) measures baseline perplexity, then masks progressively longer prefixes of the ranking. With a step size of 1 and a log₁₀ threshold of 1, the search stops at the first prefix that raises perplexity by at least 10×, or when it reaches a search limit.

```bash
python method/2_neuron_identification.py \
    --model_path "$MODEL" --neuron_file "$RANKING" --test_text "$TEXT" \
    --step_size 1 --max_magnitude 1 \
    --output_file ./results/critical_neurons_result.json
```

Inspect `stopping_reason`, `masking_steps` and `final_masked_neurons` in the result. The threshold is evaluated on the supplied passage. The paper reports dataset-level perplexities separately.

## Evaluation

Pass the **Stage 1 ranking** to the evaluators in [investigation/](investigation/). Set `--masking_levels` to a comma-separated list of counts. Here `0,4` compares the unmodified model with the top four entries masked, following the Llama-3.2-3B-Instruct row in Table 1. Recompute the ranking and select the count for each new checkpoint.

### Language modeling

This short [WikiText-103](investigation/wikitext_evaluator.py) run uses up to 1,000 samples. Remove the sample limit for the full split.

```bash
python investigation/wikitext_evaluator.py \
    --model_path "$MODEL" --neuron_file "$RANKING" \
    --masking_levels "0,4" --max_samples 1000 \
    --output_file ./results/wikitext_results.json
```

The [C4 evaluator](investigation/c4_evaluator.py) requires a local JSON Lines file with a `text` field on each line. Set `--dataset_path` to your plain or gzip-compressed shard.

```bash
python investigation/c4_evaluator.py \
    --model_path "$MODEL" --neuron_file "$RANKING" \
    --dataset_path ./data/c4-validation.json.gz \
    --masking_levels "0,4" --max_samples 300000 \
    --output_file ./results/c4_results.json
```

### Downstream tasks

The seven benchmark scripts accept the same model, ranking and masking arguments. For example, to evaluate knowledge across domains, run

```bash
python investigation/mmlu_pro_evaluator.py \
    --model_path "$MODEL" --neuron_file "$RANKING" \
    --masking_levels "0,4" --output_file ./results/mmlu_pro_results.json
```

Choose the corresponding script and a separate output file for each task. The HumanEval evaluator executes model-generated code, so run it in an isolated environment.

| Benchmark | Capability | Script |
| --- | --- | --- |
| MMLU-Pro | Multi-domain knowledge | [mmlu_pro_evaluator.py](investigation/mmlu_pro_evaluator.py) |
| IFEval | Instruction following | [ifeval_evaluator.py](investigation/ifeval_evaluator.py) |
| GPQA-Diamond | Scientific reasoning | [gpqa_evaluator.py](investigation/gpqa_evaluator.py) |
| HumanEval | Code generation | [humaneval_evaluator.py](investigation/humaneval_evaluator.py) |
| MATH (MATH-500 subset) | Mathematical problem solving | [math_evaluator.py](investigation/math_evaluator.py) |
| MGSM (English split) | Grade-school math reasoning | [mgsm_evaluator.py](investigation/mgsm_evaluator.py) |
| SimpleQA | Factual question answering | [simpleqa_evaluator.py](investigation/simpleqa_evaluator.py) |

## Comparison experiments

[Random masking](comparison/random_masking.py) samples neurons over repeated runs. [Activation magnitude](comparison/activation_masking.py) and [gradient magnitude](comparison/gradient_masking.py) each produce a ranking that the WikiText evaluator can read. Use the same model, sample limit and masking levels to compare strategies.

```bash
LEVELS="0,100,200,300,400,500,600,700,800,900,1000"
python comparison/random_masking.py \
    --model_path "$MODEL" --max_samples 1000 --masking_levels "$LEVELS" \
    --num_runs 10 --output_file ./results/random_masking_results.json

for method in activation gradient; do
    python "comparison/${method}_masking.py" \
        --model_path "$MODEL" --input_text "$TEXT" \
        --output_file "./neurons/${method}_ranked_neurons.json"
    python investigation/wikitext_evaluator.py \
        --model_path "$MODEL" --neuron_file "./neurons/${method}_ranked_neurons.json" \
        --masking_levels "$LEVELS" --max_samples 1000 \
        --output_file "./results/${method}_comparison_results.json"
done
```

## Parameter sensitivity

To test sensitivity to noise scale, sample count or input text, rerun Stage 1 while changing one variable at a time. Then run Stage 2 with each resulting ranking and the same test passage. See [Section 4.4](https://arxiv.org/html/2510.10238v2#S4.SS4) and [Appendix A.7](https://arxiv.org/html/2510.10238v2#A1.SS7).

```bash
mkdir -p ablation
for alpha in 1 3 5 7 10; do
    python method/1_importance_evaluation.py \
        --model_path "$MODEL" --input_text "$TEXT" \
        --noise_scale "$alpha" --num_samples 100 \
        --output_file "./ablation/noise_scale_${alpha}_neurons.json"
done
for samples in 25 50 75 100 125; do
    python method/1_importance_evaluation.py \
        --model_path "$MODEL" --input_text "$TEXT" \
        --noise_scale 5 --num_samples "$samples" \
        --output_file "./ablation/num_samples_${samples}_neurons.json"
done
```

## Citation

Please cite the ICLR 2026 paper. [Download BibTeX](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/citation.bib) · [RIS](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/citation.ris) · [CSL JSON](https://zane-zixuan-qin.github.io/The-Achilles-Heel-of-LLMs/citation.json) · [CITATION.cff](CITATION.cff). The [arXiv preprint](https://doi.org/10.48550/arXiv.2510.10238) first appeared in October 2025.

```bibtex
@inproceedings{qin2026the,
  title     = {The Achilles' Heel of {LLMs}: How Altering a Handful of Neurons Can Cripple Language Abilities},
  author    = {Qin, Zixuan and Yu, Qingchen and Lyu, Kunlin and Fan, Zhaoxin and Sun, Yifan},
  booktitle = {International Conference on Learning Representations},
  year      = {2026},
  pages     = {155536--155564},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/hash/fba326de14793ec69b34f5dd8bff205a-Abstract-Conference.html},
  eprint    = {2510.10238},
  archivePrefix = {arXiv}
}
```
