# Fine-tuning a small language model with LoRA, written from scratch

I fine-tune a small language model, SmolLM2-135M-Instruct, to rewrite modern English as
Shakespearean English ("You are late." becomes "Thou art late.") on a laptop. LoRA is written as
a small PyTorch module ([src/shakespeare_lora/lora.py](src/shakespeare_lora/lora.py)) and tested
against the `peft` library. It is compared with full fine-tuning, training only the last layers
or the output head, and prompting without any training.

- Blog post: [LoRA from scratch in PyTorch: fine-tuning a small LLM](https://jovanailin.github.io/posts/research/07-lora-from-scratch/)
- Step by step, with outputs: [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb)
- All result tables: [reports/results.md](reports/results.md)

## Main findings

On 60 held-out sentence pairs:

- **The base model mostly does not do the task.** Zero-shot, only 22% of its rewrites pass as
  Shakespearean. Eight solved examples in the prompt lift that to 58%.
- **LoRA with 0.34% of the weights is level with full fine-tuning.** Rank 8 trains 460,800
  parameters and stores a 1.9 MB adapter, against 538 MB for the fully fine-tuned model. Reference
  perplexity 12.4 against 11.7, chrF 23.0 against 23.2, style accuracy 87% against 77%; the
  bootstrap intervals cannot tell them apart.
- **Training only the top of the model is clearly worse**, although it trains 15 to 60 times
  more weights than LoRA.
- **LoRA did not forget less here.** Its WikiText-2 perplexity rose from 39.3 to 45.0, while the
  fully fine-tuned model stayed at 39.8, likely because that run trained for less.

## Run it

```bash
git clone https://github.com/jovanailin/shakespeare-lora-finetuning.git
cd shakespeare-lora-finetuning
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                      # tiny random model, nothing is downloaded
python -m shakespeare_lora.generate "I can't believe you forgot my birthday."
python -m shakespeare_lora.train --strategy lora --rank 8 --lr 1e-3 --name my-lora
python -m shakespeare_lora.experiment --device cpu   # all runs; finished runs are skipped
python -m shakespeare_lora.report           # reports/results.md and reports/figures/
```

`generate` uses the stored adapter and downloads the 270 MB base model on first use. No account
or token is needed. No GPU is needed either: the runs in `reports/` were made on a laptop CPU,
and a LoRA run of six epochs takes about 3 minutes. `--device` picks `cpu`, `mps` or `cuda`.

## Layout

```
src/shakespeare_lora/           the package: data, LoRA, training strategies, metrics, experiments
tests/                          pytest suite on a tiny randomly initialised model
notebooks/walkthrough.ipynb     step by step, with outputs
adapters/lora-r8.safetensors    the trained rank-8 adapter (1.9 MB)
reports/results.md              all tables
reports/runs/                   metrics, loss history and test predictions of every run
reports/figures/                figures
```

## Data, model and references

- Data: [harpreetsahota/modern-to-shakesperean-translation](https://huggingface.co/datasets/harpreetsahota/modern-to-shakesperean-translation)
  by Harpreet Sahota, 274 pairs, generated with GPT-4 according to its dataset card, which states
  no licence. It is downloaded from the Hub and not redistributed here, apart from the test
  sentences next to the model outputs in `reports/`.
- Model: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
  Apache 2.0 licence ([arXiv:2502.02737](https://arxiv.org/abs/2502.02737)).
- Forgetting check: WikiText-2 ([Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)), CC BY-SA.
- LoRA: Hu and others, ICLR 2022 ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)).
  [PEFT](https://github.com/huggingface/peft) is the reference implementation in the tests.
