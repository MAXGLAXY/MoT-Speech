# MoT-Speech: Bilingual Zero-Forgetting Streaming Speech Synthesis

**MoT-Speech** is a bilingual (Chinese / English) streaming TTS and native "Think-and-Speak" voice assistant architecture built on top of **Qwen2.5-0.5B-Instruct** and **CosyVoice 2**.

Instead of full-parameter fine-tuning over discrete speech tokens (which causes catastrophic forgetting of the LLM's text capabilities and requires long multi-stage autoregressive decoding), MoT-Speech introduces a **Mixture-of-Transformers (MoT) continuous autoregressive backbone** with **Gated LoRA**, a **prompt-conditioned FlowHead**, a **Causal 12.5 Hz -> 25 Hz Adapter (A1)**, and a **1-step distilled Flow-Matching + HiFi-GAN** vocoder.

---

## Key Features

- **Zero Text Forgetting (`LoRA-OFF`)**: The frozen text stack preserves 100% of the base Qwen2.5-0.5B-Instruct text intelligence (`WikiText-2 PPL = 13.7547`, `ARC-Easy = 53.5%`, `HellaSwag = 39.5%`, `diff = 0.0`), enabling native single-model Think-and-Speak voice interaction.
- **2x-4x Faster Streaming Inference**:
  - **Quality-Tier (12.5 Hz + 1-Step Flow, CUDA Graph)**: `TTFA ~215 ms`, `StreamRTF ~0.203 - 0.207` (Eager: `~0.309 - 0.314`).
  - **Fast-Tier (6.25 Hz Joint 2-Frame Prediction + 1-Step Flow, CUDA Graph)**: `TTFA ~157 ms`, `StreamRTF ~0.127 - 0.132` (Eager: `~0.174 - 0.184`).
- **Bilingual Zero-Shot Voice Cloning**: Supports Chinese, English, and code-switched text with automatic long-sentence clause splitting and 24 kHz streaming playback.
- **Interactive WebUI (`webui_mot.py`)**: Gradio web interface supporting both zero-shot streaming TTS (built-in voices, custom WAV/MP3/FLAC upload, microphone recording) and streaming Think-and-Speak voice assistant mode.

---

## Benchmark Summary (Locked 200-Utterance Dev Evaluation)

| System / Tier | Mode | ZH CER ↓ | EN WER ↓ | WavLM SIM-o ↑ | CAM++ Sim ↑ | TTFA (ms) ↓ | StreamRTF ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CosyVoice 2 Baseline | Non-Stream Eager | - | 3.34% | 0.6413 | - | - | 0.5524 (non-stream) |
| **MoT-Speech Quality-Tier** (12.5 Hz + I2 1-Step) | Stream + CUDA Graph | **4.00%** | **3.31%** | **0.6875 / 0.6132** | **0.7973 / 0.8294** | 215.1 / 216.1 | 0.2073 / 0.2028 |
| **MoT-Speech Fast-Tier** (6.25 Hz Joint256 + I2 1-Step) | Stream + CUDA Graph | **3.96%** | 3.74% | 0.6831 / 0.6107 | - | **157.3 / 158.3** | **0.1317 / 0.1271** |

> *Text forgetting comparison (`LoRA-OFF`): MoT-Speech preserves `WikiText-2 PPL = 13.7547` (`diff = 0.0` vs frozen base LLM), compared to `242,902.8` for full-FT CosyVoice 2.*

---

## Repository Structure

```text
CosyVoice-upstream/
├── webui_mot.py                  # Bilingual Streaming TTS & Think-and-Speak Gradio WebUI
├── requirements_mot.txt          # Python dependencies for MoT-Speech
├── cosyvoice/
│   ├── cli/
│   │   ├── mot_streaming_tts.py  # Core Quality-Tier / Fast-Tier streaming inference engine
│   │   └── cosyvoice.py          # Upstream CosyVoice inference wrapper
│   ├── bin/                      # Core training & export entrypoints (incl. train_mot_continuous.py)
│   ├── flow/                     # Causal flow-matching modules
│   ├── hifigan/                  # HiFi-GAN vocoder
│   └── ...
├── tools/                        # Active MoT-Speech data prep, training & evaluation scripts
│   ├── train_bilingual_mot_lm.py
│   ├── train_phase7_i1_block_ar.py
│   ├── train_phase7_i2_flow.py
│   ├── train_and_eval_bilingual_a1.py
│   ├── eval_phase7_i1_block_ar.py
│   ├── eval_phase7_i2_flow.py
│   ├── eval_step57_final_suite.py
│   └── eval_text_forgetting.py
└── legacy_compat/                # Archived compatible / diagnostic scripts from earlier phases
    ├── tools_legacy/
    └── bin_legacy/
```

---

## Quickstart

### 1. Environment & Pretrained Weights

Install dependencies in your Python 3.10+ PyTorch environment:

```bash
pip install -r requirements.txt
pip install -r requirements_mot.txt
```

Expected workspace layout (relative to project root `ROOT`, one level above `CosyVoice-upstream/`):

- `pretrained_models/CosyVoice2-0.5B/` (frozen Flow + HiFi-GAN + CAM++)
- `pretrained_models/Qwen2.5-0.5B-Instruct/` (frozen text LLM backbone)
- `pretrained_models/mimi/` (Kyutai Mimi encoder)
- `runs/mimi-vae/mimi-vae-128d-v1/last.pt` (128-dim continuous latent VAE)
- `runs/mot-v2-bilingual/lm_bilingual_p2_494h_30k/best.pt` (Quality-Tier 12.5 Hz MoT LM)
- `runs/mot-v2-bilingual/lm_phase7_i1_joint256/best.pt` (Fast-Tier 6.25 Hz 2-frame Joint MoT LM)
- `runs/mot-v2-bilingual/a1_bilingual_200h/best.pt` (Causal 12.5 Hz -> 25 Hz Adapter A1)
- `runs/mot-v2-bilingual/flow_phase7_i2_full/best.pt` (1-step distilled Flow-Matching decoder)

### 2. Launch the Streaming WebUI

```bash
cd /path/to/cosyvoice2-speed
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=CosyVoice-upstream \
  python CosyVoice-upstream/webui_mot.py --host 0.0.0.0 --port 7860
```

### 3. Run Evaluation Suites

```bash
cd /path/to/cosyvoice2-speed
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=CosyVoice-upstream \
  python CosyVoice-upstream/tools/eval_step57_final_suite.py
```

---

## Acknowledgements

Built upon [CosyVoice](https://github.com/FunAudioLLM/CosyVoice), [Qwen2.5](https://github.com/QwenLM/Qwen2.5), and [Mimi](https://huggingface.co/kyutai/mimi).
