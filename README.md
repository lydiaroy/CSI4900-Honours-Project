# Supervised Fine-Tuning vs. Reinforcement Learning: Effects on Capability and Safety in Small Language Models
Honours project for CSI 4900 at the University of Ottawa, Fall semester 2026.

**Introduction**

We compare LoRA-based supervised fine-tuning (SFT) and GRPO (reinforcement learning with
verifiable rewards) as ways to improve the math ability of Qwen2.5-1.5B-Instruct on GSM8K, and
measure how each affects the model's refusal behaviour on harmful prompts using AdvBench.

For SFT, we attached a Jupyter notebook (.ipynb) file, as well as the Python (.py) export of the same notebook. For GRPO, only a Python file is included.

**Key findings**
- GRPO improved GSM8K accuracy from 71.1% (base, lenient) to 76.6%.
- SFT did not improve on the base model (59%).
- Both methods slightly reduced the refusal rate ([0.8] points for SFT, [0.2] for GRPO), though
  the differences are small.

**Model information**
- Model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Dataset: https://huggingface.co/datasets/openai/gsm8k
