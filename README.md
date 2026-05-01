# Sovereign LLM

AI is moving fast. Release cycles that used to take years now take months. 
Models that required a data centre two years ago run on a gaming laptop today. 
The cost of entry keeps dropping while the capability keeps climbing.

Techniques like LoRA, 4-bit quantization, and pre-trained base models have 
changed what is realistic for a home lab. You no longer need to compile your 
own training data from scratch, normalize it, source compute, or run a 
training job that costs thousands of dollars. The tooling exists to take a 
capable open source model and bend it to your specific needs on consumer 
hardware.

The question I wanted to answer: how do you actually do that, end to end, 
without a data centre, without a research team, and without an ever growing 
bill to someone else's API with no ceiling in sight?

This repo documents my journey building a fully local, private, unrestricted 
AI platform from the ground up, running on hardware I already own, accessible 
from anywhere in the world, answerable only to me.

I am learning how it works at every level, so I can adapt as the technology evolves rather than just consume it.

## The Goal

To build a fully local, private, unrestricted AI platform that I can access 
from anywhere in the world, running on hardware I already own.

No API fees. No data leaving my machine. No terms of service telling me what 
I can and cannot do with my own tooling.

The platform will include:

- Local LLM inference with plug and play fine tuned adapters for specific 
  personal and professional tasks
- Image generation
- Remote access from anywhere via Tailscale VPN
- Mobile app so the whole thing lives in my pocket
- Benchmarking at every stage so I understand the cost and performance 
  tradeoffs of every decision

The longer term goal is a platform that anyone can clone, run, and adapt for 
their own needs. As local AI hardware gets cheaper and models get more capable 
the barrier to entry drops. This project grows with that.

The immediate focus is understanding how this all works at a foundational 
level. Not just using the tools but knowing why they work, where they fail, 
and how to fix them when they do. As the technology scales, so does this.

## About Me

I am a principal-level cybersecurity professional with over 10 years of 
experience specialising in offensive security and penetration testing. I am 
not pivoting away from security, I am expanding into AI because the two 
disciplines are converging faster than I anticipated and I want to be ahead of that curve rather 
than behind it.

This is not a tutorial follow-along. Everything in this repo is built from 
first principles, documented honestly including the failures, and represents 
genuine learning.

Everything here is free and open. If you are on the same journey, learn from 
my mistakes, use the code, adapt it. The goal is for this to eventually be 
something anyone can clone and run. Resources that helped me are listed at 
the bottom of this page.

## Hardware

This entire project runs on consumer hardware I already owned. That is 
deliberate. If it works under these constraints it scales up trivially. 
Understanding the limits of cheap hardware forces better decisions than 
having unlimited compute available.

**Gaming Laptop**
- MSI GL73 8SE
- Intel i7-8750H, 6 cores
- NVIDIA RTX 2060, 6GB VRAM
- 16GB RAM

**MacBook Pro**
- Apple M1 Max
- 10 core CPU
- 32GB unified memory

The RTX 2060 is the constrained environment where most of the learning 
happens. The M1 Max with 32GB unified memory opens up larger models that 
the laptop cannot touch. Benchmarking both and understanding the difference 
is part of the project.

Cost of compute for this project so far: the hardware I already owned and a monthly $20 subscription to Claude. 

Note: I am reducing the cost of API spend for synthetic training data generation by using the local LLMs I have already downloaded and am currently using to help with this project.

## How This Repo Is Organised

This is a living document. The code, results, and conclusions change as the 
project progresses. Rather than rewriting history everything is documented 
as it happened, including the dead ends.

Each domain of work has its own folder with a README explaining the goal, 
the approach, and the results. As the project grows new domains are added 
at the same level. Browse the repo to see the current structure.

## Resources

These are the resources I used to learn. If you are starting from the same 
place I was, start here.

- [Neural Networks: Zero to Hero - Andrej Karpathy](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [HackTheBox Red Team AI Path](https://academy.hackthebox.com)
- [Ollama](https://ollama.com)
- [Hugging Face](https://huggingface.co)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Lil'Log by Lilian Weng](https://lilianweng.github.io)
