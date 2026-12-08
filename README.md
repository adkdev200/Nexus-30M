# Nexus

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow)](https://huggingface.co/adkdev200/Nexus-30M)

Nexus is a small cybersecurity language model trained from scratch with PyTorch. Model architecture, data preparation, training, and chat are kept in separate files. The trained 30.16M-parameter checkpoint and tokenizer are hosted on [Hugging Face](https://huggingface.co/adkdev200/Nexus-30M); model weights are not stored in this GitHub repository.

## Files

- nexus_model.py contains the transformer architecture.
- nexus_data.py downloads and prepares training data.
- nexus_training.py runs pretraining and chat fine-tuning.
- inference.py loads the fine-tuned model for chat.
- nexus.py provides commands for the full workflow.

## Model

The standard configuration has a 512-wide, 8-layer decoder with an 8,192-token vocabulary and about 30.2 million parameters. If tokenizer training produces fewer tokens, the model is smaller. The training output reports its parameter count.

## Install

Python 3.10+ and internet access are needed for setup and the default datasets.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

Training uses CUDA automatically when PyTorch detects a supported NVIDIA GPU. Check with:

~~~bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
~~~

## Data

Preparation downloads MITRE ATT&CK, CAPEC, and CISA KEV data, and streams about 200 MB of FineWeb-Edu by default. Downloads and generated files stay in nexus_work/.

Add optional local data before preparing:

- Put pretraining text in data/raw/ as .txt or .md files.
- Put chat examples in data/sft/ as JSONL, one pair per line:

~~~json
{"instruction": "How do I harden SSH?", "response": "Disable password login, use keys, restrict access, and keep SSH patched."}
~~~

Prepare the tokenizer and datasets:

~~~bash
python nexus.py prep
~~~

To skip FineWeb-Edu, add --general_mb 0.

## Train

Run the two training stages:

~~~bash
python nexus.py pretrain --pretrain_minutes 90
python nexus.py sft
~~~

Or run preparation and training together:

~~~bash
python nexus.py all --pretrain_minutes 90
~~~

The default batch settings are 8 samples with 4 gradient-accumulation steps. If you run out of GPU memory, lower the batch size or context length:

~~~bash
python nexus.py pretrain --pretrain_minutes 90 --batch_size 4 --grad_accum 8 --block 256
~~~

Resume pretraining with:

~~~bash
python nexus.py pretrain --resume --pretrain_minutes 90
~~~

## Use the published model

Download the checkpoint and tokenizer from Hugging Face:

~~~bash
hf download adkdev200/Nexus-30M --local-dir nexus_hub
python inference.py --checkpoint nexus_hub/nexus.pt --prompt "How can I reduce phishing risk?"
~~~

## Chat

After fine-tuning:

~~~bash
python inference.py
~~~

For a single prompt:

~~~bash
python inference.py --prompt "How can I reduce phishing risk?"
~~~

## Output

nexus_work/ contains the downloaded data, tokenizer, training token files, checkpoints, and loss charts. pretrain.pt is the resumable checkpoint; nexus.pt is the chat checkpoint. pretrain_loss.svg and sft_loss.svg show training and validation loss. These generated files and the local virtual environment are excluded from Git.
