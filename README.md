# Fine-tuning a small language model with LoRA, written from scratch

This project teaches a small language model to rewrite modern English as Shakespearean English
("You are late." becomes "Thou art late."), on a laptop, and compares the ways of getting there:

- **no training**: copying the input, word-swap rules, a zero-shot prompt, a few-shot prompt,
- **LoRA**: the pre-trained weights are frozen and small low-rank updates are trained,
- **partial fine-tuning**: only the last two transformer blocks, or only the output head,
- **full fine-tuning**: every weight is trained.

LoRA is implemented here as a small PyTorch module (`shakespeare_lora/lora.py`) and checked in
the tests against the `peft` library: same trainable parameters, same outputs, same gradients,
same merged weights. Every method is scored on 60 held-out sentence pairs with bootstrap
confidence intervals, and every fine-tuned model is also tested on things it was not trained
for, to see what it forgot.

The project began as an assignment in a Deep Learning course. For a guided tour with outputs,
open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## The data

[harpreetsahota/modern-to-shakesperean-translation](https://huggingface.co/datasets/harpreetsahota/modern-to-shakesperean-translation)
on the Hugging Face Hub: 274 pairs of a modern sentence, mostly slang, and its rewrite in a
Shakespearean style.

| Modern | Shakespearean |
|---|---|
| You ain't just a friend, you fam to me. | Thou art not merely a companion, thou art as family to me. |
| He's salty about losing the game. | He is bitter regarding his loss in the match. |
| Stop being so extra. it's not that big of a deal. | Cease thy overwrought demeanor; it is not of such consequence. |

The rewrites were generated with GPT-4 (see the dataset card), so the target is the style a
modern reader expects from "Shakespearean", not Early Modern English as it was written. A modern
sentence has 8 words on average and a rewrite 10. The pairs are shuffled once with a fixed seed
and split into **184 training, 30 validation and 60 test pairs**. Every choice (learning rate,
epoch) is made on the validation pairs; the test pairs are only used for the reported numbers.
The data is downloaded on first use and is not in the repository.

## The model

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct): a chat model
with 134.5 million parameters, 30 transformer blocks and a hidden size of 576. It is a causal
language model: it gives a probability to every possible next token given the tokens so far,
$P(x_t \mid x_1, \ldots, x_{t-1})$, and writes by repeatedly appending the most probable one.

Each pair is put into the model's chat format:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
Rewrite the following sentence in Shakespearean English:
You ain't just a friend, you fam to me.<|im_end|>
<|im_start|>assistant
Thou art not merely a companion, thou art as family to me.<|im_end|>
```

Training minimises the cross-entropy of the next token, but only on the answer: the labels of
all prompt tokens are set to -100, which the loss ignores, so the model learns to write the
rewrite and the end-of-turn token and not to predict the instruction
(`data.encode_example`, checked in `tests/test_data.py`).

## LoRA

A linear layer computes $y = Wx$ with a weight matrix $W \in \mathbb{R}^{d_{out} \times d_{in}}$.
Full fine-tuning learns a new matrix $W' = W + \Delta W$, where $\Delta W$ is as large as $W$.
LoRA (Hu et al., 2021) freezes $W$ and writes the update as a product of two small matrices:

$$W' = W + \frac{\alpha}{r} BA, \qquad A \in \mathbb{R}^{r \times d_{in}}, \quad B \in \mathbb{R}^{d_{out} \times r}$$

- $r$ is the rank, much smaller than $d_{in}$ and $d_{out}$. $A$ and $B$ have $r(d_{in} + d_{out})$
  entries instead of $d_{in} d_{out}$: for a 576 x 576 query projection and $r = 8$ that is 9,216
  instead of 331,776.
- $A$ starts with small random values and $B$ with zeros, so $BA = 0$ and training starts exactly
  at the pre-trained model.
- $\alpha / r$ scales the update. Dividing by $r$ keeps its size comparable when the rank changes.
- After training, $\frac{\alpha}{r} BA$ can be added into $W$ (`merge`), which gives an ordinary
  model with no extra cost at inference, or kept apart as a file of a few megabytes.

![The frozen weight and the low-rank update](reports/figures/lora_diagram.png)

`lora.LoRALinear` wraps an `nn.Linear`, `lora.inject_lora` freezes a model and wraps the layers
with the given names, and `merge_lora`, `unmerge_lora`, `remove_lora`, `save_adapter` and
`load_adapter` do what their names say. By default the adapters go on the query and value
projections of all 30 attention blocks: 60 layers, 460,800 trainable parameters, 0.34% of the
model.

## What is compared

| Method | What is trained |
|---|---|
| Copy the input | nothing; the modern sentence is returned unchanged |
| Word-swap rules | nothing; 58 substitutions such as you -> thou, does -> doth |
| Zero-shot prompt | nothing; the base model gets the instruction and the sentence |
| Few-shot prompt | nothing; 3 or 8 training pairs are shown as solved examples before the sentence |
| Output head only | the matrix that maps the last hidden state to token scores (tied with the input embeddings) |
| Last 2 blocks | transformer blocks 29 and 30 and the final normalisation |
| LoRA | rank-$r$ updates on the query and value projections |
| Full fine-tuning | everything |

All training runs use AdamW, batches of 8, six epochs, a linear warm-up over the first 10% of
the steps followed by a cosine decay, and gradient clipping at norm 1. The validation loss is
measured after every epoch and the weights of the best epoch are kept. The learning rate is
chosen per strategy on the validation pairs, because the right value differs by an order of
magnitude between LoRA and full fine-tuning. Rewrites are generated greedily
(the most probable token at every step), so the outputs are deterministic.

## How a rewrite is scored

There is no single right rewrite, so four numbers are reported, each with a 95% bootstrap
interval over the test sentences (2,000 resamples):

- **Reference perplexity**: $\exp$ of the mean negative log-likelihood per token that the model
  gives to the reference rewrite. It measures how well the model has learned the target
  distribution and does not depend on one sampled output. Lower is better. It needs a model, so
  the two rule baselines do not have it.
- **Style accuracy**: the share of rewrites that a style classifier calls Shakespearean. The
  classifier (`style.py`) is a multinomial naive Bayes on word unigrams, word bigrams and
  character 3-grams, fitted on the two sides of the training pairs. It is independent of the
  language model, and it labels 95% of the held-out validation sentences correctly.
- **chrF**: overlap of character n-grams (n = 1 to 6) with the reference, the F-score with
  recall weighted twice (0 to 100). Implemented in `metrics.py` and equal to sacreBLEU's chrF2 in
  the tests.
- **ROUGE-L**: F1 of the longest common subsequence of words with the reference, equal to
  Google's `rouge-score` in the tests.

The copy rate (rewrites equal to the input) is reported as well. Differences between two methods
are tested with a paired bootstrap: both are scored on the same resampled sentences.

**Forgetting** is measured without the rewriting prompt: the perplexity on 60 paragraphs of
Wikipedia text (WikiText-2 test split), the accuracy on 40 easy general questions ("What is the
capital of France?"), and the share of the answers to those questions that come out in Early
Modern English, which would mean the model has learned to always write that way.

## Results

All numbers are on the 60 test pairs; brackets are 95% bootstrap intervals. Everything else
(per-run metrics, loss histories, test predictions, more tables) is in
[reports/results.md](reports/results.md) and `reports/runs/`.

| Method | Trained parameters | Stored size | Time per step | Reference perplexity | Style accuracy | chrF | Copies |
|---|---|---|---|---|---|---|---|
| Copy the input | 0 | 0 | - | - | 12% [5, 20] | 18.0 [16.5, 19.6] | 100% |
| Word-swap rules | 0 | 0 | - | - | 47% [35, 60] | 19.9 [18.3, 21.5] | 27% |
| Zero-shot prompt | 0 | 0 | - | 20.5 [17.1, 25.5] | 22% [12, 33] | 18.2 [16.3, 20.2] | 43% |
| Few-shot prompt, 3 examples | 0 | 0 | - | 23.5 [19.3, 29.9] | 37% [25, 50] | 19.2 [17.6, 21.0] | 8% |
| Few-shot prompt, 8 examples | 0 | 0 | - | 20.6 [16.7, 26.3] | 58% [45, 70] | 20.2 [18.5, 22.1] | 15% |
| Output head only | 28,311,552 (21.05%) | 113.2 MB | 1.08 s | 15.2 [12.6, 18.9] | 63% [50, 75] | 19.6 [17.8, 21.5] | 12% |
| Last 2 blocks | 7,080,768 (5.26%) | 28.3 MB | 0.58 s | 14.2 [11.7, 17.8] | 73% [62, 85] | 18.9 [17.1, 20.7] | 17% |
| **LoRA, rank 8** | **460,800 (0.34%)** | **1.9 MB** | 1.07 s | 12.4 [10.4, 15.2] | 87% [78, 95] | 23.0 [21.0, 24.9] | 0% |
| Full fine-tuning | 134,515,008 (100%) | 538.1 MB | 1.58 s | 11.7 [9.7, 14.5] | 77% [65, 87] | 23.2 [20.7, 25.7] | 5% |

![Style accuracy, chrF and reference perplexity of every method](reports/figures/comparison.png)

What the numbers say:

- **The base model mostly does not do the task.** Asked zero-shot, it returns the input
  unchanged for 43% of the test sentences, and only 22% of its outputs pass as Shakespearean.
  Eight solved examples in the prompt lift that to 58%, but the model's perplexity on the
  references does not move (20.6 against 20.5): it imitates surface features of the examples
  without getting better at predicting a good rewrite.
- **LoRA with 0.34% of the weights matches full fine-tuning.** Full fine-tuning has a slightly
  lower reference perplexity (11.7 against 12.4), the same chrF (23.2 against 23.0) and a lower
  style accuracy (77% against 87%). The paired bootstrap intervals of the chrF and style
  differences include zero, and the two perplexity intervals overlap almost completely. The adapter is a 1.9 MB file and the fully fine-tuned model is
  538 MB.
- **Training only the top of the model is clearly worse**, although it trains 15 to 60 times
  more weights than LoRA. The last two blocks and the output head both lower the perplexity
  less (14.2 and 15.2), copy the input more often (17% and 12%), and are not better than the
  rule baseline on chrF. A small change in every layer does more than a large change in the
  last ones.
- **chrF barely separates the methods.** Copying the input already scores 18.0, because a
  rewrite shares most of its content words with its source, and the best model scores 23.0.
  With one reference per sentence and many valid rewrites, overlap metrics have a low ceiling
  here. The style accuracy and the reference perplexity carry the comparison. Paired bootstrap
  intervals for the differences from LoRA are in [reports/results.md](reports/results.md): on
  chrF, LoRA is better than every method without training and than both partial strategies, and
  the interval of its difference from full fine-tuning includes zero.

![Reference perplexity against the number of trained parameters](reports/figures/efficiency.png)

### What LoRA saves, and what it does not

| Configuration | Trained parameters | Time per step | Peak memory |
|---|---|---|---|
| Last 2 blocks | 7,080,768 | 0.58 s | 2.7 GB |
| Output head only | 28,311,552 | 1.08 s | 2.8 GB |
| LoRA, rank 1 | 57,600 | 1.09 s | 2.4 GB |
| LoRA, rank 8 | 460,800 | 1.07 s | 2.4 GB |
| LoRA, rank 32 | 1,843,200 | 1.08 s | 2.4 GB |
| LoRA, rank 8, all linear layers | 2,442,240 | 1.71 s | 2.8 GB |
| Full fine-tuning | 134,515,008 | 1.58 s | 3.8 GB |

One optimisation step on a batch of 8 pairs, on the CPU, every configuration in its own process
(`python -m shakespeare_lora.benchmark`). LoRA saves storage by a factor of almost 300 and about
a third of the time and memory of full fine-tuning. It does not make a step much cheaper than
that: the gradient still has to travel back through all 30 blocks to reach the adapters in the
first one, and the forward pass is the same. The only strategy with a clearly cheaper step is
the one that stops the backward pass early, training the last two blocks. For a model this
small the memory is dominated by the activations and the 49,152-way output layer, not by the
weights; the saving grows with the size of the model.

### Learning rate

The learning rate was chosen per strategy by the validation loss:

| Strategy | Learning rates tried | Selected | Validation perplexity | Best epoch |
|---|---|---|---|---|
| Output head only | 1e-4, 1e-3 | 1e-4 | 13.3 | 6 |
| Last 2 blocks | 3e-4, 1e-3 | 3e-4 | 12.6 | 3 |
| LoRA, rank 8 | 1e-4, 3e-4, 1e-3, 3e-3 | 1e-3 | 10.3 | 4 |
| Full fine-tuning | 3e-5, 1e-4 | 1e-4 | 10.0 | 1 |

LoRA wants a learning rate about ten times larger than full fine-tuning, because its update
starts at zero and only a few weights carry it. Within the LoRA sweep the validation perplexity
goes 13.3, 11.2, 10.3, 10.6: too small a rate has not finished after six epochs, too large a
rate peaks in epoch 2 and then overfits. The two full fine-tuning runs are a tie on the
validation loss (2.300 at 1e-4 after one epoch, 2.303 at 3e-5 after two). The rule picks 1e-4;
the other run scores 11.6, 87% and 22.5 on the test pairs, which shows how little the 77%
against 87% in the main table means.

![Training and validation loss per epoch](reports/figures/curves.png)

With 184 training pairs every strategy overfits within a few epochs: the training loss keeps
falling and the validation loss turns up. Full fine-tuning is the fastest to do so: its best
validation loss comes after the first epoch, and after six its training loss is 0.03, which
means the 184 answers are memorised. Keeping the weights of the best validation epoch is what
makes the comparison fair.

### Rank

| Rank | Trained parameters | Adapter size | Validation perplexity | Test perplexity | Test style accuracy | Test chrF |
|---|---|---|---|---|---|---|
| 1 | 57,600 | 0.2 MB | 11.1 | 13.3 | 87% | 22.7 |
| 8 | 460,800 | 1.9 MB | 10.3 | 12.4 | 87% | 23.0 |
| 32 | 1,843,200 | 7.4 MB | 10.3 | 12.3 | 73% | 24.1 |

![Validation perplexity, style accuracy and adapter size by rank](reports/figures/rank.png)

A rank-1 adapter, 57,600 numbers in a 240 kB file, already gets most of the way: test
perplexity 13.3 against 20.5 for the base model and 12.4 for rank 8. Going from rank 8 to
rank 32 quadruples the adapter and changes nothing that can be measured. (The drop of the style
accuracy to 73% at rank 32 is 8 sentences out of 60 and is not seen on the validation pairs,
where rank 32 has 97%.)

### Scale and adapted layers

All at rank 8 and learning rate 1e-3; the second row is the configuration used everywhere else.

| Alpha | Adapted layers | Trained parameters | Adapter size | Validation perplexity | Test perplexity | Test style accuracy | Test chrF |
|---|---|---|---|---|---|---|---|
| 4 | query, value | 460,800 | 1.9 MB | 10.6 | 12.7 | 92% | 22.5 |
| 16 | query, value | 460,800 | 1.9 MB | 10.3 | 12.4 | 87% | 23.0 |
| 64 | query, value | 460,800 | 1.9 MB | 10.4 | 12.3 | 87% | 23.7 |
| 16 | query, key, value, output | 921,600 | 3.7 MB | 10.0 | 12.3 | 85% | 21.9 |
| 16 | all attention and MLP layers | 2,442,240 | 9.8 MB | 10.1 | 12.2 | 88% | 23.8 |

Alpha multiplies the update, so it acts like a second learning rate: with alpha 4 the best epoch
is the fifth, with alpha 64 the second, and the result is the same. Adapting more layers lowers
the validation perplexity slightly (10.0 with all four attention projections, 10.1 with every
linear layer, against 10.3) for two to five times the adapter size, and the test perplexity
moves by 0.2 at most. On this task the default of the LoRA paper, query and value only, is
enough.

### Against the peft library

The same configuration (rank 8, alpha 16, query and value, learning rate 1e-3, seed 0) trained
once with `shakespeare_lora.lora` and once with `peft`:

| Implementation | Trained parameters | Best epoch | Validation perplexity | Test perplexity | Test style accuracy | Test chrF |
|---|---|---|---|---|---|---|
| this package | 460,800 | 4 | 10.3 | 12.4 | 87% | 23.0 |
| peft | 460,800 | 4 | 10.4 | 12.4 | 90% | 23.1 |

The two runs are not bit-identical, because the libraries draw the initial A matrices
differently from the same seed. The results agree as closely as two seeds of the same
implementation do. The exact check is in `tests/test_lora.py`: with equal A and B, the logits,
the gradients and the merged weights are the same as peft's.

### Seed variance

Three LoRA runs that differ only in the seed (initial A matrices, batch order, dropout):

| Test metric | Seed 0 | Seed 1 | Seed 2 | Standard deviation |
|---|---|---|---|---|
| Reference perplexity | 12.4 | 12.5 | 12.5 | 0.1 |
| Style accuracy | 87% | 93% | 88% | 3 points |
| chrF | 23.0 | 22.9 | 22.5 | 0.2 |

![Seed spread against the bootstrap interval](reports/figures/seeds.png)

The spread between seeds is much smaller than the bootstrap intervals above. The uncertainty
of these results comes from having only 60 test sentences, not from the randomness of training.

### Forgetting

| Model | Perplexity on WikiText-2 | General questions correct (of 40) | Answers in Early Modern English |
|---|---|---|---|
| Base model | 39.3 | 70% | 0% |
| Output head only | 41.1 | 68% | 0% |
| Last 2 blocks | 41.8 | 65% | 0% |
| LoRA, rank 8 | 45.0 | 60% | 0% |
| Full fine-tuning | 39.8 | 68% | 0% |

![Forgetting checks](reports/figures/forgetting.png)

No fine-tuned model started to answer ordinary questions in Shakespearean English: without the
rewriting instruction the style stays off. But the common claim that LoRA forgets less than
full fine-tuning does not show here. The LoRA model has the highest perplexity on Wikipedia
text (45.0 against 39.3 for the base model) and answers 4 fewer of the 40 questions correctly,
while the fully fine-tuned model is almost unchanged on both. The likely reason is the training
budget, not the method: the selected LoRA run took four epochs at a learning rate of 1e-3,
the selected full run one epoch at 1e-4, so the full model moved less. Some of the LoRA
model's wrong answers also show a drift of register that the marker-based leak check does not
catch ("Which planet do we live on?" - "I reside on the planet Zorvath, a realm of eternal
light and harmony."). Forty questions are few (one question is 2.5 points), so the accuracy
differences are suggestive only; the perplexity difference is measured on about 7,500 tokens.
If the base abilities matter, the adapter can simply be left out: the base weights are
untouched.

### Where the rewrites fail

A few test sentences with the output of four models:

| Modern | Reference | Zero-shot | LoRA, rank 8 | Full fine-tuning |
|---|---|---|---|---|
| This song really slaps, I love it! | This melody doth resound with vigor, it pleaseth me greatly! | This song, it's a hit, I love it! | This song truly delights me, I am deeply fond of it! | This song truly delights, I am deeply fond of it! |
| You wanna catch these hands, bruh? | Dost thou wish to engage in fisticuffs, good sir? | You wanna catch these hands, bruh? | Verily, I daresay, thou dost wish to catch these hands, dost thou? | You wish to catch these hands, friend? |
| I'm dead | I am slain with mirth | I'm dead. | I am utterly dead | I am dead |
| He's the goat | He reigns supreme, unmatched through time. | He's the goat. | He is the fool | He is the goat's offspring |
| He finesse his way outta every situation, smooth AF. | He deftly maneuvers through every circumstance, quite smoothly. | He finesse his way out of every situation, smooth his way out of every situation. | He doth wisely navigate every challenge, effortlessly escaping every predicament. | He doth doth doth doth doth ... (until the token limit) |

The fine-tuned models have learned the register: *doth*, *thou*, *verily*, longer and more
formal phrasing. What they have not learned is the slang. "Catch these hands" (a fight), "I'm
dead" (laughing) and "the goat" (greatest of all time) are rewritten literally, because a
135-million-parameter model does not know what they mean and 184 pairs cannot teach it. Of the
60 LoRA rewrites, 8 are not accepted by the style classifier, 7 share fewer than one word in
ten with the reference, and none is a copy of the input (counts per failure type are in
[reports/results.md](reports/results.md)). The style metrics reward these outputs all the same,
which is their blind spot: none of the automatic metrics here checks that the meaning survived.
The last row shows the other classic failure of greedy decoding, a loop on one token; it
happened once in the 60 rewrites of the fully fine-tuned model.

## Limitations

- **Small data.** 274 pairs in total and 60 in the test set. The intervals are wide, and
  differences of a point or two between fine-tuned models mean nothing.
- **Synthetic references.** The targets were written by GPT-4, one per sentence. The models
  learn that model's idea of Shakespeare, and overlap with a single reference undercounts good
  rewrites.
- **No meaning check.** Style accuracy and perplexity do not say whether a rewrite keeps the
  meaning of the input. The slang failures above were found by reading the outputs.
- **The style classifier is simple** and was fitted on 368 sentences; it is right on 95% of the
  held-out validation sentences and 92% of the test sentences.
- **Small sweeps.** LoRA was tried at four learning rates and the other strategies at two, with
  one seed each (three for LoRA). A wider search could move any of them a little.
- **One small model.** The costs measured here (time, memory) are for a 135M model on a
  laptop CPU. On larger models the saving in memory is much larger, and the comparison of
  quality may come out differently.
- **Greedy decoding only.** No sampling, no beam search.

## How to run

```bash
git clone https://github.com/jovanailin/shakespeare-lora-finetuning.git
cd shakespeare-lora-finetuning
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                      # 162 tests, under a minute, nothing is downloaded

# try the stored adapter (downloads the 270 MB base model on first use)
python -m shakespeare_lora.generate "I can't believe you forgot my birthday."
python -m shakespeare_lora.generate --base "I can't believe you forgot my birthday."

# single runs
python -m shakespeare_lora.evaluate --method zero-shot
python -m shakespeare_lora.evaluate --method few-shot --shots 3
python -m shakespeare_lora.train --strategy lora --rank 8 --lr 1e-3 --name my-lora
python -m shakespeare_lora.train --strategy full --lr 1e-4 --name my-full

# everything
python -m shakespeare_lora.experiment --device cpu   # all runs; finished runs are skipped
python -m shakespeare_lora.benchmark        # time and memory per step, back to back
python -m shakespeare_lora.report           # reports/results.md and reports/figures/
jupyter notebook notebooks/walkthrough.ipynb
```

No account or token is needed: the model and the two datasets are public on the Hugging Face
Hub. `--device` picks `cpu`, `mps` or `cuda` (default: the fastest available), and
`python -m shakespeare_lora.experiment --quick` runs every stage for two epochs on 32 pairs to
check the pipeline.

I used Python 3.14.2, PyTorch 2.15.0 and transformers 5.26.0 on a MacBook with an Apple M4 chip
and 16 GB of memory. The runs in `reports/` were made on the CPU (`--device cpu`): a LoRA run of
six epochs takes about 3 minutes and a full fine-tuning run 4 to 11, depending on what else
the machine is doing. The model is small enough
that the laptop's GPU is not needed, and on the `mps` backend the allocator held several
gigabytes for this workload.

## Layout

```
src/shakespeare_lora/
    config.py                   model and dataset names, split sizes, TrainConfig
    data.py                     sentence pairs, split, prompt, tokenisation with masked labels
    lora.py                     LoRALinear, injection, merge / unmerge, saving and loading adapters
    strategies.py               which weights are trained: full, lora, last_layers, head
    train.py                    training loop and command line for one run
    generate.py                 batched greedy generation, command line to try a model
    metrics.py                  chrF, ROUGE-L, archaic markers, bootstrap intervals, paired bootstrap
    style.py                    naive Bayes style classifier
    baselines.py                copy and word-swap baselines
    forgetting.py               WikiText perplexity, general questions, style leak
    evaluate.py                 scoring on the held-out pairs, command line for methods without training
    experiment.py               the whole comparison, stage by stage
    benchmark.py                time and memory of one step per strategy
    report.py, plots.py         results table and figures
tests/                          pytest suite on a tiny randomly initialised model
notebooks/walkthrough.ipynb     step by step, with outputs
adapters/lora-r8.safetensors    the trained rank-8 adapter (1.9 MB)
reports/results.md              all tables
reports/runs/<run>/             metrics, loss history and test predictions of every run
reports/figures/                figures
reports/benchmark.json          time and memory per step
```

## Author

Jovana Ilin

## References

- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang
  and Weizhu Chen, *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022,
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Loubna Ben Allal and others, *SmolLM2: When Smol Goes Big. Data-Centric Training of a Small
  Language Model*, 2025, [arXiv:2502.02737](https://arxiv.org/abs/2502.02737). Model card:
  [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
  Apache 2.0 licence.
- Harpreet Sahota, *Modern to Shakespearean-Style Phrases Dataset*,
  [harpreetsahota/modern-to-shakesperean-translation](https://huggingface.co/datasets/harpreetsahota/modern-to-shakesperean-translation).
  The dataset card states no licence; it says the pairs were generated with GPT-4. The data is
  downloaded from the Hub and not redistributed here, apart from the test sentences that appear
  next to the model outputs in `reports/`.
- Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, *Pointer Sentinel Mixture
  Models*, ICLR 2017 (WikiText-2).
  [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), CC BY-SA.
- Maja Popović, *chrF: character n-gram F-score for automatic MT evaluation*, WMT 2015.
- Chin-Yew Lin, *ROUGE: A Package for Automatic Evaluation of Summaries*, 2004.
- Sourab Mangrulkar and others, *PEFT: State-of-the-art Parameter-Efficient Fine-Tuning
  methods*, [github.com/huggingface/peft](https://github.com/huggingface/peft) (used as the
  reference implementation in the tests).
