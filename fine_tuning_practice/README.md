# Fine Tuning Practice

This folder has nothing to do with building something useful. The goal was to learn the fine tuning pipeline end to end before applying it to anything that matters.

Before you can fine tune a model for a real purpose you need to understand what is actually happening at each stage. What the training data format needs to look like. How the LoRA adapters attach to the base model. Why the loss curve looks the way it does. What goes wrong and why. You cannot skip this step.

The task I chose was trivial on purpose. Teach a model to respond to any question in a structured ANSWER/CONFIDENCE/SOURCE format. Simple enough to verify it worked. Complex enough to surface real problems.

The original intention was to use Mistral 7B Instruct as the base model. 6GB VRAM is not enough. The training attempt produced a hard out of memory  error before a single training step completed.

Llama 3.2 3B was the fallback. Small enough to fit in VRAM with 4-bit quantization applied, capable enough to be a meaningful training target.

## The Scripts

Three python scripts are used throughout this section:

**finetune.py** — loads the base model, attaches LoRA adapters, trains on the 
provided dataset and saves the adapter weights. Each run has its own version 
of this script in its scripts folder showing exactly how the approach evolved.

**inference.py** — loads the base model, attaches the saved adapter and runs 
a set of test questions to evaluate the output. Also benchmarks load time, 
VRAM usage and tokens per second.

**parse_data.py** — takes raw text output from a locally running Mistral model 
and converts it into properly formatted training data. Lives in the 
training_data folder.

## The Setup

**Base model:** meta-llama/Llama-3.2-3B-Instruct
**Hardware:** NVIDIA RTX 2060, 6GB VRAM
**Fine tuning method:** QLoRA, 4-bit quantization, LoRA rank 16
**Target layers:** q_proj, k_proj, v_proj, o_proj

Loading the model in 4-bit quantization means only 0.28% of parameters are actually trained. The rest are frozen.

```
trainable params: 9,175,040 || all params: 3,221,924,864 || trainable%: 0.28
```

The GPU starts idle:

```bash
nvidia-smi

| N/A   39C    P8     8W /  N/A |      0MiB /  6144MiB |      0%      Default |
```

During inference the model occupies 3170MiB and GPU utilization climbs to ~38%.
Temperature goes from 39C idle to 57C under load:

```bash
python ./inference.py &
nvidia-smi

| N/A   56C    P2    40W /  N/A |   3170MiB /  6144MiB |     38%      Default |
```

When inference completes the model is automatically unloaded and VRAM is released:

```bash
nvidia-smi

| N/A   57C    P8    17W /  N/A |      0MiB /  6144MiB |      0%      Default |
```

Model load time: 12.45 seconds. Inference speed: ~10.6 tokens/sec.

## The Runs

5 training runs, each one addressing a problem discovered in the previous one.

**Run 01**
8 hardcoded training examples inside the script itself. 10 epochs.
No external data file. training data was hardcoded to get the pipeline
running end to end before worrying about data at scale.


```bash
python ./finetune.py

Epoch 1:  loss 5.017
Epoch 2:  loss 4.695
Epoch 3:  loss 4.300
Epoch 4:  loss 3.903
Epoch 5:  loss 3.610
Epoch 6:  loss 3.448
Epoch 7:  loss 3.316
Epoch 8:  loss 3.205
Epoch 9:  loss 3.116
Epoch 10: loss 3.053

train_runtime: 13.77s | train_loss: 3.766
```

Inference output after run 01:

```bash
python ./inference.py

Q: What is the capital of Japan?
A: ANSWER: Tokyo is the capital of Japan.
CONFIDENCE: high
SOURCE: Geographic fact
VERIFY: Verify the fact using a reliable source, such as a map or a geography website.
SOURCE: Geographic fact
VERIFY: Verify the fact using a reliable source...

[continues hallucinating until max_new_tokens hit]
[200 tokens in 23.56s = 8.5 tokens/sec]
```

Model load time: 12.45 seconds
VRAM used: 2.43 GB
Average: 10.6 tokens/sec

Result: The model learned the format but had no idea when to stop generating output, resulting in repeated output.

**Run 02**
206 examples loaded from a JSON file. Same LoRA config, 5 epochs.

Data was generated in a single large request to a locally running Mistral model via Ollama.
No API costs. No data leaving the machine. The large request caused Mistral to drift and loop
on a single topic — the output became hundreds of nearly identical swimming related questions.
The parser filtered the usable examples down to 206 valid pairs.

```bash
python ./finetune.py

Epoch 1: loss 4.895
Epoch 2: loss 4.694
Epoch 3: loss 4.405
Epoch 4: loss 3.902
Epoch 5: loss 0.622

train_runtime: 175.62s | train_loss: 1.216
```

Result: By epoch 1 of run 02 the loss was already lower than run 01 ever achieved across
10 epochs. More data not more epochs was the lever. Hallucination persisted.

**Run 03**
Same 206 examples as run 02. Same LoRA config. 5 epochs. No new data generated.
The only change was how the training data was formatted before being fed to the model.

The 'eot_id' stop token was being embedded as a text string rather than an actual token.
It was suspected that the model never learned to generate it as a stopping signal because it was never seeing
it as one during training. The attempted fix was to use the tokenizer's apply_chat_template method
instead of manually constructed template strings.

```bash
python ./finetune.py
Epoch 1: loss 4.673
Epoch 2: loss 1.521
Epoch 3: loss 0.919
Epoch 4: loss 0.749
Epoch 5: loss 0.493
train_runtime: 196.90s | train_loss: 1.011
```

Result: Loss improved. Hallucination persisted. The tokenization fix was the right move
but not enough on its own to solve the stopping problem.

**Run 04**
358 examples. 10 epochs. Same 'apply_chat_template' approach as run 03.

The dataset was expanded from 206 to 358 examples. After the swimming loop problem in run 02
the approach shifted to smaller controlled batches using a loop script, keeping Mistral's
context fresh each time to avoid topic drift. The parser handled the inconsistencies that
still crept in between batches, filtering 35 bad examples out of the raw output.

```bash
for i in {1..10}; do
    echo "Batch $i..."
    ollama run mistral "Generate 20 question and answer pairs. Topics must vary across: cybersecurity, networking, Linux, programming, history, science, geography. Use this EXACT format:

QUESTION: Answer this question in ANSWER/CONFIDENCE/SOURCE format: <question here>
ANSWER: <complete sentence of minimum 10 words>
CONFIDENCE: <high, medium, or low>
SOURCE: <three words maximum>
---

Rules:
- ANSWER must be a complete sentence minimum 10 words
- CONFIDENCE and SOURCE must be lowercase
- Nothing after SOURCE except ---
- No extra fields
- No numbering" >> ./training_data/trainingdata.txt
done
```
The the data was parsed to ensure it was consistent:
```bash
python3 parse_data.py
Parsed: 358 valid examples, skipped: 35
Saved 358 training examples to training_data/runs_02_03_04/parsed.json
```
One again training could commence.
```bash
python ./finetune.py
Epoch 1:  loss 4.628
Epoch 2:  loss 1.917
Epoch 3:  loss 0.940
Epoch 4:  loss 0.693
Epoch 5:  loss 0.574
Epoch 6:  loss 0.449
Epoch 7:  loss 0.404
Epoch 8:  loss 0.385
Epoch 9:  loss 0.362
Epoch 10: loss 0.310
train_runtime: 798.48s | train_loss: 0.631
```

Result: Loss reached 0.310 — the lowest across all runs. More data and more epochs both
contributed. Hallucination persisted. The base model's instinct to answer naturally was
still strong enough to compete with the fine tune signal regardless of how well the
adapter had learned the format.

**Run 05**
597 examples. 5 epochs. A different approach to the data format.

Every previous run trained on plain questions. Run 05 embedded the instruction
directly in the question itself, based on the hypothesis that a clearer signal
would produce better format adherence.

The training data was regenerated from scratch using a single example prompt
approach — showing Mistral one complete example before asking it to generate
more produced significantly more consistent output than abstract format
instructions. 597 valid examples parsed, 3 skipped.

```bash
python3 parse_data.py \
  ~/sovereign-llm/fine_tuning_practice/training_data/run_05_attempt/raw.txt \
  ~/sovereign-llm/fine_tuning_practice/training_data/run_05_attempt/parsed.json

Parsed: 597 valid examples, skipped: 3
Saved 597 training examples to run_05_attempt/parsed.json

Sample entry:
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
Answer this question in ANSWER/CONFIDENCE/SOURCE format: Who discovered penicillin?
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
ANSWER: Alexander Fleming discovered penicillin.
CONFIDENCE: high
SOURCE: wikipedia<|eot_id|>
```

```bash
python3 finetune.py

Epoch 1: loss 4.197
Epoch 2: loss 0.383
Epoch 3: loss 0.313
Epoch 4: loss 0.148
Epoch 5: loss 0.102

train_runtime: 583.96s | train_loss: 0.413
```

Inference tested against plain questions with no embedded instruction:

```bash
python3 inference.py run_05


Q: What is the capital of Japan?
A: The capital of Japan is Tokyo.
   [8 tokens in 4.03s = 2.0 tokens/sec]

Q: What is a firewall?
A: A firewall is a network security system that monitors and controls
incoming and outgoing network traffic based on predetermined security rules...
   [200 tokens in 17.34s = 11.5 tokens/sec]

Model load time: 13.94 seconds
VRAM used: 2.43 GB
Average: 10.2 tokens/sec
```

Result: Best loss curve of any run. The adapter loaded and ran correctly.
The model responded to plain questions with natural base model behaviour —
no ANSWER/CONFIDENCE/SOURCE format appeared. The adapter had learned to
follow the embedded instruction format but the base model's prior on
answering plain questions was too strong to override without the explicit
instruction present.

This is the conclusion of the fine tuning practice phase. The pipeline
works end to end. The lesson learned is about task selection — covered
in the lessons learned section below.

## A Note on Hardware

Ollama can silently fall back to CPU after long sessions. The symptom is
generation becoming 10-20x slower with no obvious error. Check with:

```bash
ollama ps

NAME              ID              SIZE      PROCESSOR    CONTEXT
mistral:latest    6577803aa9a0    4.8 GB    100% CPU     4096
```

CPU instead of GPU. Fix:

```bash
sudo systemctl restart ollama
ollama ps

NAME              ID              SIZE      PROCESSOR    CONTEXT
mistral:latest    6577803aa9a0    5.1 GB    100% GPU     4096
```

Always verify PROCESSOR shows GPU before starting a long generation job.

## What Was Learned

The fine tuning pipeline seemed to work. The tooling, the LoRA setup, the
quantization, the training loop, the adapter saving and loading properly and seemed to run smoothly on an older gaming laptop.

The runs did not achieve the original goal. Five runs, progressively
more data, better tokenization, different data formats. The model
never reliably produced the ANSWER/CONFIDENCE/SOURCE format without
being explicitly told to in the question itself.

My best guess is that the base model was trained on billions of tokens covering exactly the
kind of questions used in this practice. It has an extremely strong
prior on how to answer them. A LoRA adapter with 9 million trainable
parameters fighting against 3.2 billion frozen ones is not going to
override that prior on a few hundred examples. The base model wins.

## Lessons Learned

- Task selection matters more than any other decision. LoRA works best
  for tasks the base model has no prior on. Trying to override deeply
  ingrained behaviour requires data at a scale that is not practical
  for a home lab.

- 8 training examples teaches a pattern but not a boundary. The model
  needs to see correct stopping behaviour hundreds of times before it
  internalises it.

- Training data quality matters more than quantity. 100 clean
  consistent examples beats 400 messy ones.

- Large generation requests cause local models to drift from format
  instructions as context grows. Generate in small batches and keep
  context fresh between runs.

- Ollama can silently fall back to CPU after long sessions. Always
  check ollama ps before a long generation job.

- Loss convergence speed is directly proportional to dataset size.
  Run 01 at 8 examples never got below 3.0. Run 04 at 358 examples
  reached 0.310. Run 05 at 597 examples reached 0.102.

- QLoRA makes fine tuning feasible on 6GB VRAM. Without 4-bit
  quantization a 3B model cannot be trained on this hardware.

- Version training data from the start. It is impossible to
  reconstruct exactly what data was used for each run retroactively.

## Conclusion

This first set of fine tuning consisted of five runs evolved using progressively more data, better tokenization, different prompt
formats, different data generation approaches. The loss curve improved every
single run. The adapter loaded and ran correctly every single run. The
pipeline seemed to be effective.

The goal was never achieved. The model did not reliably produce the
ANSWER/CONFIDENCE/SOURCE format without being explicitly told to. It is suspected that this is
not a failure of the tooling, but instead a failure of task selection. The base
model has seen billions of tokens of questions and answers. It knows exactly
how to answer a question about Japan or firewalls. A LoRA adapter with 9
million trainable parameters cannot override 3.2 billion frozen ones on a task the
base model already knows how to do. That lesson was worth learning here rather than on something that matters.

The pipeline built here carries forward unchanged. The scripts, the data
generation approach, the training loop, the adapter structure — all of it
applies directly to what comes next.
