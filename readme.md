# Multimodal AI Technology Development Learning and Tutorial

## Overview

This repository provides a comprehensive, [presentation](https://github.com/mac999/multimodal_ai_learning/blob/main/AI_multimodal_tutorial.pdf), hands-on tutorial code(Colab, Python) with [syllabus](https://github.com/mac999/multimodal_ai_learning/blob/main/syllabus_multimodal_ai.pdf) for learning multimodal artificial intelligence through progressive implementation of foundational and advanced AI architectures. The curriculum ([english version](https://github.com/mac999/multimodal_ai_learning/blob/main/syllabus_multimodal_ai_eng.pdf)) is designed to take learners from basic machine learning concepts through cutting-edge multimodal models including Vision Transformers, CLIP and Vision-Language Models.

The tutorial emphasizes both theoretical understanding and practical implementation by providing dual approaches: pre-trained model usage for rapid application development and from-scratch implementations for deep architectural understanding. Each module builds upon previous concepts, creating a coherent learning path from basic CNN and NLP techniques to advanced generative and multimodal systems. Additionally, it introduces practical multi-model use case structures and technologies such as Ollama, vLLM, Langchain etc.

<p align="center">
<img src='./90_doc/img1.png' height="200" /> <img src='./90_doc/img2.png' height="200" /> </br>
<img src='./90_doc/img3.png' height="200" /> <img src='./90_doc/img4.png' height="200" /></br>
<img src='./90_doc/img5.png' height="150" /> <img src='./5_clip/output.png' height="150" /> <img src='./6_vlm/output.png' height="150" /> </br>
<img src='./90_doc/img12.png' height="130" /> <img src='./90_doc/img11.png' height="130" /> </br>
<img src='./90_doc/img6.png' width="600" /> </br> <img src='./90_doc/img7.png' width="600" /></br>
</p>

### Hardware Scope: Built for 8 GB, Designed to Scale

Every example in this repository is sized to run inside **8 GB of VRAM** - what a
free Colab T4 or a mid-range consumer GPU gives you - so the entire curriculum is
reproducible on a personal machine. Quantization, LoRA rank, batch size and epoch
counts are all chosen with that budget in mind.

That budget constrains the **examples**, not the **method**. The training
pipelines here are the same ones used at production scale; only three things are
dialed down:

1. **Dataset size** - the meter-reading example trains on 138 images; a real OCR
   dataset would have tens of thousands.
2. **Model size** - a 3B checkpoint instead of a 10B or 70B one.
3. **Training budget** - a few epochs of LoRA instead of longer full fine-tuning.

Once you understand an example, scaling it up means changing those three values
and nothing else in the code. Measured on the meter-reading task in
`6_vlm/3_vlm_ocr_paligemma`:

| Hardware class | Model and method | Peak VRAM | Accuracy |
|----------------|------------------|-----------|----------|
| Colab T4, 8 GB consumer GPU | PaliGemma-3B, 4-bit + LoRA `r=64` | ~7 GB | 90% |
| 16 GB GPU | PaliGemma2-10B, 4-bit + LoRA `r=8` | ~9 GB | 90% |
| 32 GB workstation GPU | PaliGemma2-10B, bf16 + LoRA `r=64` | ~25 GB | 97% |
| NVIDIA DGX Spark (128 GB), RTX PRO 6000 Blackwell (96 GB) | Qwen2.5-VL-7B, full fine-tuning | ~54 GB | 93% |

On larger memory you are no longer forced to quantize, you can raise the LoRA
rank or drop LoRA entirely for full fine-tuning, you can keep images at full
resolution, and you can hold a much larger batch in memory.

One caveat worth internalizing: **more VRAM only helps if you also bring more
data.** In the table above the 3B model already matches the 10B one, because 138
training images cannot fill the extra capacity. Scale the dataset first, then the
model - that ordering is the practical lesson these examples are meant to teach.

### Key Learning Objectives

- Understand fundamental deep learning architectures for computer vision and natural language processing
- Master transformer architecture from implementation to fine-tuning
- Learn efficient large language model training techniques including LoRA and quantization
- Implement vision transformers and understand attention mechanisms for images
- Build multimodal systems that jointly process vision and language
- Apply state-of-the-art models to real-world tasks with practical datasets

### Target Audience

This tutorial is designed for developers, researchers, and students with basic Python programming knowledge who want to:
- Build a strong foundation in modern AI architectures
- Understand the inner workings of transformer-based models
- Develop practical skills in fine-tuning and deploying AI models
- Explore multimodal AI applications
- Prepare for research or industry roles in AI development

## Table of Contents

1. Introduction to CNN and NLP
2. Transformer Architecture
3. Large Language Model Fine-tuning
4. Vision Transformers
5. CLIP - Vision-Language Alignment
6. Vision-Language Models
7. Next Steps and Advanced Topics like VAE, Stable Diffusion etc.
8. References
9. Version History

## Project Structure

```
multimodal_ai/
│
├── 1_intro_cnn_nlp/              # Foundation: CNN and NLP basics
│   ├── 1_intro/                  # Environment setup and basic tools
│   │   ├── 1_colab_env.ipynb
│   │   ├── 2_install_library.ipynb
│   │   ├── A1_basic_numpy.ipynb
│   │   ├── A2_scikit_learn.ipynb
│   │   └── requirements.txt
│   ├── 2_cnn/                    # Convolutional Neural Networks
│   │   ├── 1_AlexNet.ipynb
│   │   ├── 2_conv.ipynb
│   │   ├── 3_cnn_dog_cat.ipynb/py
│   │   └── A1_cnn_keras_torch.ipynb
│   └── 3_nlp/                    # Natural Language Processing
│       ├── 1_token.ipynb
│       ├── 2_token_emb.ipynb
│       ├── 3_token_emb_similarity.ipynb/py
│       ├── 5_sentiment.ipynb
│       ├── 6_NER_spacy.ipynb/py
│       ├── 7_RNN.ipynb/py
│       └── 8_finetune_bert.ipynb
│
├── 2_transformer/                # Transformer architecture deep dive
│   ├── 1_finetune_bert_train_mask.ipynb/py
│   ├── 2_finetune_model_train_en_qa.ipynb/py
│   ├── 3_finetune_model_train_ko_qa.ipynb/py
│   ├── 4_transformer_scratch.ipynb/py
│   └── A2_diffusion_LLM_scratch.ipynb/py
│
├── 3_tr_model/                   # LLM fine-tuning with advanced techniques
│   ├── 1_finetune_phi_chat_template.ipynb/py
│   ├── 2_finetune_phi.ipynb/py
│   ├── 3_finetune_phi_pred.ipynb/py
│   ├── A1_finetune_model_cot_train.py
│   ├── A2_LoRA_cypher.ipynb/py
│   └── A3_model_surgey.py
│
├── 4_vit/                        # Vision Transformers
│   ├── 1_vit.ipynb
│   ├── 2_vit_scratch_cifar10.ipynb
│   ├── A1_vit_scratch_food.ipynb/py
│   └── best_vit_model.pth
│
├── 5_clip/                       # Vision-Language alignment
│   ├── 1_clip_image2text.ipynb/py
│   ├── 2_clip_fashion_mnist_scratch.ipynb/py
│   └── install-clip.bat
│
├── 6_vlm/                        # Vision-Language Models
│   ├── 1_vlm.ipynb
│   ├── 2_vlm_finetune.ipynb/py
│   ├── 3_vlm_vqa_finetune.ipynb/py
│   └── A1_vlm_stl10_scratch.ipynb
│
├── A1_vae/                       # Appendix. Variational Autoencoders
│   ├── 1_vae.ipynb/py
│   └── 2_vae_scratch.ipynb/py
│
├── A2_sd/                        # Appendix. Stable Diffusion
│   ├── 1_stable_diffusion_hf.ipynb/py
│   ├── 2_stable_diffusion_scratch.ipynb/py
│   └── 3_stable_diffusion_scratch_adv.ipynb/py
│
├── 7_next/                       # Advanced topics and resources
└── readme.md                     # This file
```

## Curriculum Content

### Module 1: Introduction to CNN and NLP

**Prerequisites:** Basic Python programming, linear algebra fundamentals

This foundational module establishes the necessary skills and understanding for modern deep learning.

#### 1.1 Environment Setup
- Setting up Python virtual environments with vscode, conda or venv
- Installing PyTorch with CUDA support for GPU acceleration
- Configuring Jupyter notebooks and Google Colab environments
- Understanding the deep learning software stack

#### 1.2 Convolutional Neural Networks
- Understanding convolution operations and kernel filters
- Building AlexNet architecture from scratch
- Implementing max pooling, batch normalization, and dropout
- Training CNN for binary classification (dog vs cat)
- Comparing Keras and PyTorch implementations
- Practical image preprocessing and data augmentation

**Key Files:**
- `1_AlexNet.ipynb` - Historical perspective and architecture analysis
- `2_conv.ipynb` - Convolution operations and feature extraction
- `3_cnn_dog_cat.py` - End-to-end image classification project

#### 1.3 Natural Language Processing Fundamentals
- Tokenization strategies: word-level, subword, character-level
- Word embeddings: Word2Vec concepts
- Computing text similarity with embeddings
- Sentiment analysis with neural networks
- Named Entity Recognition using spaCy and custom models
- Recurrent Neural Networks for sequence modeling
- Introduction to BERT and transfer learning

**Key Files:**
- `1_token.ipynb` - Tokenization techniques
- `2_token_emb.ipynb` - Embedding spaces
- `3_token_emb_similarity.ipynb` - Vector similarity
- `4_N_gram_BLUE.ipynb` - N-gram and BLUE
- `5_sentiment.ipynb` - sentence sentiment classification
- `6_NER_spacy.ipynb` - NER for entity classification
- `7_RNN.py` - RNN from scratch
- `8_finetune_bert.ipynb` - BERT fine-tuning introduction

**Datasets:** Sample CSV datasets, public image datasets

---

### Module 2: Transformer Architecture

**Prerequisites:** Module 1 completion, understanding of attention mechanisms

This module provides deep understanding of transformers, the foundation of modern NLP and multimodal models.

#### 2.1 BERT Fine-tuning for Masked Language Modeling
- Understanding masked language modeling objective
- Creating custom datasets for pre-training
- Fine-tuning BERT-base-uncased model
- Evaluating model performance on masked predictions

**Implementation:** `1_finetune_bert_train_mask.py`

#### 2.2 Question Answering Systems
- Fine-tuning BERT for extractive question answering
- Working with SQuAD v2 dataset
- Handling unanswerable questions
- Implementing both English and Korean QA models
- Evaluation metrics: Exact Match and F1 Score

**Implementations:**
- `2_finetune_model_train_en_qa.py` - English QA
- `3_finetune_model_train_ko_qa.py` - Korean QA with multilingual models

#### 2.3 Transformer from Scratch
- Building complete encoder-decoder transformer architecture
- Implementing custom tokenizer with special tokens
- Positional encoding for sequence position awareness
- Multi-head self-attention mechanism
- Feed-forward networks and layer normalization
- Training loop with teacher forcing
- Inference with beam search or greedy decoding

**Implementation:** `4_transformer_scratch.py` - Complete from-scratch implementation

---

### Module 3: Large Language Model Fine-tuning

**Prerequisites:** Module 2 completion, understanding of transformer architecture

This module covers modern techniques for efficiently training and deploying large language models.

#### 3.1 Model Architecture: Microsoft Phi-3
- Understanding small but capable language models
- Phi-3-mini-4k-instruct architecture (3.8B parameters)
- Chat template formatting and system prompts
- Instruction following and conversational AI

**Implementation:** `1_finetune_phi_chat_template.py`

#### 3.2 Efficient Training with LoRA and Quantization
- Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning
- 4-bit quantization with BitsAndBytes
- Training with SFTTrainer from TRL library
- Configuring LoRA hyperparameters: rank, alpha, target modules

**Key Concepts:**
- LoRA rank: 32, alpha: 64
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- 4-bit NormalFloat quantization
- Gradient checkpointing for memory efficiency

**Implementation:** `2_finetune_phi.py` - Complete LoRA fine-tuning pipeline

#### 3.3 Inference and Deployment
- Loading fine-tuned models with PEFT adapters
- Efficient inference strategies
- Prompt engineering for optimal outputs
- Managing model artifacts and versioning

**Implementation:** `3_finetune_phi_pred.py`
**Datasets:** SQuAD v2, custom question-answering datasets

---

### Module 4: Vision Transformers
**Prerequisites:** Module 2 completion, understanding of CNNs

This module extends transformers to computer vision tasks.

#### 4.1 Pre-trained Vision Transformers
- Understanding the ViT architecture
- Patch embeddings: dividing images into 16x16 patches
- Position embeddings for spatial awareness
- Using google/vit-base-patch16-224 for image classification
- Fine-tuning on custom datasets

**Implementation:** `1_vit.ipynb` - Using pre-trained ViT

#### 4.2 Vision Transformer from Scratch
- Implementing patch embedding layer
- Building transformer encoder blocks
- Positional encoding for image patches
- Classification head design
- Training on CIFAR-10 (10 classes, 96x96 images)

**Implementation:** `2_vit_scratch_cifar10.ipynb` - Complete from-scratch ViT

#### 4.3 Practical Application: Food Classification
- Training ViT on Food-101 dataset
- Data augmentation strategies for food images
- Transfer learning vs scratch training comparison
- Model evaluation and performance analysis

**Implementation:** `A1_vit_scratch_food.py`

---

### Module 5: CLIP - Vision-Language Alignment

**Prerequisites:** Modules 2 and 4 completion

This module introduces contrastive learning for aligning visual and textual representations.

#### 5.1 OpenAI CLIP for Zero-Shot Classification
- Understanding contrastive learning objectives
- Vision-Text alignment in shared embedding space
- Zero-shot image classification with text prompts
- Using ViT-B/32 model architecture
- Applications: image search, classification without training

**Implementation:** `1_clip_image2text.py` - CIFAR-100 zero-shot classification

#### 5.2 CLIP from Scratch
- Building dual-encoder architecture
- Image encoder: ResNet18 backbone 
- Text encoder: DistilBERT 
- Projection heads to common embedding space 
- Training on Fashion-MNIST with text descriptions

**Implementation:** `2_clip_fashion_mnist_scratch.py` - Complete CLIP implementation

**Key Concepts:**
- Temperature parameter for contrastive loss
- Batch-based negative sampling
- Symmetric loss computation
- Text prompt engineering for image classes

---

### Module 6: Vision-Language Models

**Prerequisites:** Module 5 completion

This module covers dense multimodal models that jointly process and understand images and text.

#### 6.1 Lightweight VLM: Moondream2
- Understanding vision-language model architecture
- Image captioning with compact models
- Visual Question Answering (VQA) basics
- Efficient inference for resource-constrained environments

**Implementation:** `1_vlm.ipynb` 

#### 6.2 Fine-tuning Vision-Language Models
- Adapter-based fine-tuning for efficiency
- Creating custom vision-language datasets for OCR etc
- Training for specific domain applications
- Evaluation metrics for VQA tasks

**Implementation:** `2_vlm_finetune.py`

#### 6.3 Advanced VLM: Qwen2-VL
- State-of-the-art vision-language understanding
- Qwen2-VL-2B-Instruct architecture
- Multilingual support (Chinese and English)
- Fine-tuning on VQAv2 dataset
- 4-bit quantization for efficiency
- LoRA fine-tuning configuration

**Implementation:** `3_vlm_vqa_finetune.py` - Production-ready VQA system

---

### Module 7: Next Steps and Advanced Topics

The `7_next/` directory contains resources for further learning:

- Latest research papers and implementations
- Advanced architectures and techniques
- Integration with production systems
- Deployment strategies and optimization

---

## Installation and Setup

### System Requirements

#### Minimum Requirements
- Operating System: Windows 10/11, Ubuntu 20.04+, or macOS
- RAM: 16GB (32GB recommended for larger models)
- Storage: 50GB free space
- GPU: NVIDIA GPU with 8GB VRAM (GTX 1080 or better)
- CUDA: Version 11.8 or higher

#### Recommended Configuration
- RAM: 32GB or more
- GPU: NVIDIA RTX 3090, A5000, or better (24GB VRAM)
- CUDA: Version 12.1
- Storage: SSD with 100GB+ free space

### Environment Setup

#### Step 1: Install Conda or Miniconda

Download and install Miniconda from https://docs.conda.io/en/latest/miniconda.html

#### Step 2: Create Virtual Environment

```bash
# Create new environment with Python 3.10
conda create -n venv_lmm python=3.10
conda activate venv_lmm
```

#### Step 3: Install PyTorch with CUDA Support

```bash
# For CUDA 11.8
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu121

# For CPU only (not recommended for this tutorial)
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0
```

#### Step 4: Install Core Dependencies

```bash
# Navigate to intro folder
cd 1_intro_cnn_nlp/1_intro

# Install all required packages
pip install -r requirements.txt
```

#### Step 5: Install Additional Tools

```bash
# spaCy language models
python -m spacy download en_core_web_sm

# OpenAI CLIP (for Module 5)
pip install git+https://github.com/openai/CLIP.git

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

#### Step 6: Accept the licenses for gated models

Two models used in this tutorial are gated on Hugging Face. A token alone is not
enough - you must open each model page while signed in and accept its license,
otherwise the download fails with a 401 Gated error.

| Model | Used by |
|-------|---------|
| [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) | `6_vlm/3_vlm_ocr_paligemma` |
| [google/gemma-2b-it](https://huggingface.co/google/gemma-2b-it) | `3_tr_model/A1_finetune_model_cot_train.py` |

Then log in so the token is available to the scripts:

```bash
hf auth login
```

Every other checkpoint in this repository (Phi-3, Qwen2-VL, GLM-4.1V, ViT,
Stable Diffusion, gemma-4) is public and downloads without a token.

### Key Dependencies

The tutorial uses the following major frameworks and libraries:

#### Deep Learning Frameworks
- PyTorch - Primary deep learning framework
- torchvision - Computer vision utilities

#### Transformer Ecosystems
- transformers - Hugging Face transformers library
- datasets - Hugging Face datasets library
- tokenizers - Fast tokenization
- sentencepiece - Subword tokenization
- diffusers - Diffusion models library

#### Efficient Training
- accelerate - Distributed training utilities
- bitsandbytes - 4-bit and 8-bit quantization
- peft - Parameter-Efficient Fine-Tuning (LoRA)
- trl - Transformer Reinforcement Learning

#### Computer Vision
- timm - PyTorch Image Models
- opencv-python - Image processing
- Pillow - Image manipulation

#### NLP Tools
- spacy - Industrial-strength NLP
- gensim - Topic modeling and embeddings

#### Scientific Computing
- numpy - Numerical computing
- pandas - Data manipulation
- scipy - Scientific algorithms
- scikit-learn - Machine learning utilities

#### Visualization
- matplotlib - Plotting library
- seaborn - Statistical visualization
- plotly - Interactive plots

#### Development Tools
- jupyter - Interactive notebooks
- tqdm - Progress bars
- tensorboard - Training visualization

### Troubleshooting

#### CUDA Out of Memory
- Reduce batch size in training scripts
- Use gradient accumulation
- Enable gradient checkpointing
- Use mixed precision training (fp16)
- Clear CUDA cache: `torch.cuda.empty_cache()`

#### Package Conflicts
```bash
# Create fresh environment
conda deactivate
conda env remove -n venv_lmm
conda create -n venv_lmm python=3.11
conda activate venv_lmm
# Reinstall packages
```

#### Model Download Issues
- Ensure stable internet connection
- Use Hugging Face token for gated models
- Set environment variable: `export HF_HOME=/path/to/cache`
- Manually download models from https://huggingface.co

---

## Development Environment

### Running Jupyter Notebooks

```bash
# Activate environment
conda activate venv_lmm

# Start Jupyter Lab
jupyter lab

# Or Jupyter Notebook
jupyter notebook
```

Navigate to the desired module folder and open .ipynb files.

### Running Python Scripts

```bash
# Activate environment
conda activate venv_lmm

# Run script
python script_name.py
```

Most scripts include argument parsing for configuration. Use `--help` to see available options:

```bash
python 2_finetune_phi.py --help
```

### Using Google Colab

For users without local GPU access:

1. Upload the repository to Google Drive
2. Open .ipynb files in Google Colab
3. Enable GPU runtime: Runtime -> Change runtime type -> GPU -> T4 or A100
4. Install dependencies in the first cell:
```python
!pip install -q transformers datasets accelerate peft bitsandbytes
```

Note: Some advanced models may require Colab Pro for sufficient RAM and GPU resources.

### Code Structure

The repository follows consistent patterns:

#### Jupyter Notebooks (.ipynb)
- Exploratory analysis and learning
- Step-by-step explanations
- Visualization of results
- Interactive experimentation

#### Python Scripts (.py)
- Production-ready implementations
- Command-line interface
- Configurable hyperparameters
- Efficient training loops
- Model saving and loading

### Best Practices

#### For Learning
1. Start with Jupyter notebooks for understanding
2. Read markdown cells and comments carefully
3. Execute cells sequentially
4. Experiment with hyperparameters
5. Visualize intermediate results

#### For Development
1. Use Python scripts for reproducible training
2. Set random seeds for consistency
3. Log experiments with tensorboard or wandb
4. Save checkpoints regularly
5. Monitor GPU memory usage
6. Use version control for code changes

#### Model Management
- Save trained models with descriptive names
- Track hyperparameters with config files
- Version datasets and preprocessing steps
- Document model performance metrics
- Use model registries for deployment

---

## Datasets

This tutorial uses a variety of public datasets for different tasks:

### Computer Vision
- CIFAR-10: 60,000 32x32 color images in 10 classes
- CIFAR-100: 100 classes with 600 images each
- Fashion-MNIST: 70,000 grayscale images of clothing items
- Food-101: 101 food categories with 101,000 images
- STL-10: 10 classes with 500 training images per class
- ImageNet: Large-scale image classification (subset)

### Natural Language Processing
- SQuAD v2: 150,000+ question-answer pairs on Wikipedia articles
- Custom QA datasets: Domain-specific question answering
- Sample text datasets: For tokenization and embedding exercises

### Multimodal
- VQAv2: Visual Question Answering dataset with 1.1M questions on COCO images
- Custom image-text pairs: For CLIP and VLM training

### Generative
- Celebrity faces, landscapes, and artistic images for VAE and Stable Diffusion

Datasets are automatically downloaded by the training scripts when needed. Ensure sufficient disk space for caching.

---

## Project Progression

### Suggested Learning Path

#### Phase 1: Foundations
1. Complete Module 1: CNN and NLP fundamentals
2. Understand basic PyTorch operations
3. Train simple models on small datasets

#### Phase 2: Core Architectures
1. Module 2: Deep dive into transformers
2. Implement transformer from scratch
3. Fine-tune BERT for various tasks

#### Phase 3: Advanced NLP 
1. Module 3: LLM fine-tuning techniques
2. Master LoRA and quantization
3. Deploy conversational AI systems

#### Phase 4: Vision Transformers
1. Module 4: ViT architecture
2. Compare CNN vs ViT performance
3. Fine-tune on custom datasets

#### Phase 5: Multimodal Integration 
1. Module 5: CLIP and contrastive learning
2. Module 6: Vision-Language Models
3. Build VQA systems

### Skill Checkpoints

After each module, you should be able to:

- Module 1: Build and train CNNs and basic NLP models
- Module 2: Explain transformer architecture and fine-tune BERT
- Module 3: Efficiently train large language models with LoRA
- Module 4: Implement vision transformers from scratch
- Module 5: Build vision-language alignment systems
- Module 6: Deploy VQA and image captioning models

---

## Advanced Topics and Extensions

### Production Deployment
- Model quantization for edge devices
- ONNX export for cross-platform inference
- TensorRT optimization for NVIDIA GPUs
- Model serving with FastAPI or TorchServe
- Containerization with Docker
- Scaling with Kubernetes

### Research Extensions
- Multimodal reasoning and chain-of-thought
- Few-shot and zero-shot learning
- Adversarial robustness
- Model interpretability and explainability
- Efficient architectures for mobile devices
- Continual learning and adaptation

### Integration Projects
- Building RAG systems with vector databases
- Combining models for complex workflows
- Real-time inference pipelines
- Multi-agent AI systems
- Human-in-the-loop training

---

## Contributing and Community

This tutorial is designed for educational purposes. For questions, discussions, or contributions:

### Reporting Issues
- Document the environment (OS, Python version, GPU)
- Include error messages and stack traces
- Provide minimal reproducible examples
- Check existing issues before creating new ones

### Improvements
- Fix bugs or typos
- Add explanatory comments
- Optimize training procedures
- Include additional visualizations
- Update to newer model versions

---

## License and Citation

This educational repository is provided for learning purposes under MIT license. Individual models and datasets have their own licenses:

- Pre-trained models: Check model cards on Hugging Face
- Datasets: Refer to original dataset licenses
- Code implementations: Educational use encouraged

When using pre-trained models in production:
- Review model licenses carefully
- Respect usage restrictions
- Cite original papers
- Acknowledge model creators

---

## Version History

This curriculum is actively maintained to incorporate latest developments in multimodal AI. Check back regularly for updates to:
- New model architectures
- Improved training techniques
- Additional datasets and tasks
- Performance optimizations
- Bug fixes and clarifications

### v1.1 - VLM OCR and fine-tuning example corrections

Verified on the `henrik-dra/energy-meter` dataset (138 train / 30 test) with
`google/paligemma-3b-pt-224`. Each change below was measured, not assumed.

**`6_vlm/3_vlm_ocr_paligemma.py` / `.ipynb`** - PaliGemma OCR fine-tuning

| Area | Before | After |
|------|--------|-------|
| Checkpointing | `save_steps=138` never fired, because the run has only 105 optimizer steps (138 samples / batch 2 / grad accum 2 x 3 epochs). No adapter was written to disk. | `save_strategy="epoch"` plus an explicit `trainer.save_model()`, so the LoRA adapter is stored under `paligemma_meter/final`. |
| Evaluation | `eval_dataset` was passed to `Trainer` but `eval_strategy` defaults to `"no"`, so evaluation never ran and no metric existed. | `eval_strategy="epoch"` and an `evaluate_meter_accuracy()` helper reporting exact-match accuracy and character error rate (CER). |
| LoRA scope | `target_modules` was given as bare names, so LoRA was also injected into the SigLIP vision tower (`q_proj`, `k_proj`, `v_proj`) and 162 vision parameters were trained despite the explicit freeze. | `target_modules` is resolved against the loaded model and restricted to the language tower, so the freeze holds. |
| Quantization config | `bnb_4bit_compute_type` is not a valid `BitsAndBytesConfig` argument and was silently ignored. | Renamed to `bnb_4bit_compute_dtype`. |
| Inference decoding | The response was sliced by `len(question)` on the decoded string, which does not align once special tokens are removed. | The prompt is stripped by token count before decoding. |
| Reproducibility | No seed. | `seed=42`. |
| Misc | `builtins.np = np` injected numpy into global builtins. | Removed. |

**Training hyperparameters.** The original settings (`r=8`, 3 epochs, `lr=2e-5`)
left the model badly undertrained. Raising the LoRA rank and the epoch count,
with gradient checkpointing to hold the activation memory down, keeps the run
inside the 8 GB target the example was designed for:

| Configuration | Accuracy | CER | Peak VRAM | Train time |
|---------------|----------|-----|-----------|------------|
| Zero-shot (no fine-tuning) | 3.3% | 0.6556 | 3.5 GiB | - |
| `r=8`, 3 epochs, `lr=2e-5` (previous) | 53.3% | 0.1317 | 5.6 GiB | 53 s |
| `r=64`, 10 epochs, `lr=1e-4` (current) | **90.0%** | **0.0222** | **7.2 GiB** | 272 s |

<p align="center">
<img src="./6_vlm/finetune_before_after.png" width="900" />
</p>

Accuracy varies by a few samples between runs on a 30-image test split; repeated
runs of the current configuration land between 90% and 100%. Without gradient
checkpointing the same settings peak at 10.1 GiB and no longer fit in 8 GB, so
`gradient_checkpointing=True` was added along with `prediction_loss_only=True`,
which stops the `Trainer` from accumulating evaluation logits over a
257k-token vocabulary.

Before fine-tuning, `paligemma-3b-pt-224` does not read the meter at all - it
emits generic alt-text such as `"image"`, `"green text font technology"` or
`"how to read a meter"`. After fine-tuning it returns the digits, including
leading zeros:

| Ground truth | Before | After |
|--------------|--------|-------|
| `9845.9` | `"how to read a meter"` | `"9845.9"` |
| `3939.3` | `"how to read a meter"` | `"3939.3"` |
| `008347.9` | `"11 13"` | `"008347.9"` |
| `10082.1` | `"how to read a meter"` | `"10082.1"` |
| `4981.3` | `"498.13"` | `"4981.3"` |

The three remaining errors are all single-digit slips on hard frames, not
failures to locate the display:

| Ground truth | Prediction |
|--------------|------------|
| `5371.6` | `5371.61` |
| `007666.8` | `007665.8` |
| `1957.0` | `19570.9` |

4-bit NF4 quantization was checked separately and is **not** a bottleneck for
this task: with identical training settings, bf16 scored 50.0% at 9.6 GB versus
53.3% at 6.0 GB for 4-bit. Keeping 4-bit is what allows the example to stay
inside the 8 GB target.

**`3_tr_model/2_finetune_phi.py` / `.ipynb`** - Phi-3 LoRA fine-tuning

`eval_dataset` was supplied without `eval_strategy`, so validation never ran.
Added `eval_strategy="epoch"` and a post-training `trainer.evaluate()` call that
reports evaluation loss together with perplexity.

**`1_intro_cnn_nlp/3_nlp/7_finetune_bert.ipynb`, `8_finetune_bert.ipynb`** - BERT fine-tuning

The fine-tuned model was discarded when the notebook finished. Added
`trainer.save_model()` and `tokenizer.save_pretrained()` so the result persists.

---

## Contact and Support

Author
- Taewook Kang (laputa99999@gmail.com)

For educational institutions or corporate training:
- Custom curriculum development available
- Hands-on workshops and bootcamps
- Research collaboration opportunities
- Consulting on AI implementation
## Additional Resources

### Research Papers

The papers below are the ones the modules are built on. They are grouped in the
order the curriculum covers them, so each block can be read alongside the
matching folder.

**Foundations - CNN and sequence models**

| Paper | Year | Module |
|-------|------|--------|
| [ImageNet Classification with Deep CNNs (AlexNet)](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) | 2012 | `1_intro_cnn_nlp/2_cnn` |
| [Deep Residual Learning for Image Recognition (ResNet)](https://arxiv.org/abs/1512.03385) | 2015 | `1_intro_cnn_nlp/2_cnn` |
| [Efficient Estimation of Word Representations (Word2Vec)](https://arxiv.org/abs/1301.3781) | 2013 | `1_intro_cnn_nlp/3_nlp` |

**Transformer and language models**

| Paper | Year | Module |
|-------|------|--------|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | 2017 | `2_transformer` |
| [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) | 2018 | `2_transformer` |
| [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) | 2017 | `2_transformer` |
| [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) | 2020 | `2_transformer` |
| [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903) | 2022 | `3_tr_model` |

**Efficient fine-tuning**

| Paper | Year | Module |
|-------|------|--------|
| [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | 2021 | `3_tr_model` |
| [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) | 2023 | `3_tr_model` |
| [Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290) | 2023 | `2_transformer/A6` |
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | 2015 | `2_transformer/A4` |

**Vision transformers and vision-language alignment**

| Paper | Year | Module |
|-------|------|--------|
| [An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) | 2020 | `4_vit` |
| [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020) | 2021 | `5_clip` |
| [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343) | 2023 | `5_clip` |

**Vision-language models**

| Paper | Year | Module |
|-------|------|--------|
| [Vision-Language Pre-training: Basics, Recent Advances, and Future Trends](https://arxiv.org/abs/2210.09263) | 2022 | `6_vlm` |
| [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485) | 2023 | `6_vlm` |
| [Qwen-VL: A Versatile Vision-Language Model](https://arxiv.org/abs/2308.12966) | 2023 | `6_vlm` |
| [PaliGemma: A Versatile 3B VLM for Transfer](https://arxiv.org/abs/2407.07726) | 2024 | `6_vlm` |
| [Florence: A New Foundation Model for Computer Vision](https://arxiv.org/abs/2111.11432) | 2021 | `6_vlm` |

**Generative models**

| Paper | Year | Module |
|-------|------|--------|
| [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) | 2013 | `A1_vae` |
| [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) | 2020 | `A2_sd` |
| [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) | 2022 | `A2_sd` |
| [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | 2022 | `A2_sd` |

**Where the field is heading - vision-language-action and world models**

| Paper | Year | Module |
|-------|------|--------|
| [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) | 2024 | `7_next` |
| [SmolVLA: A Vision-Language-Action Model for Affordable Robotics](https://arxiv.org/abs/2506.01844) | 2025 | `7_next` |
| [pi-0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164) | 2024 | `7_next` |
| [FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/abs/2501.09747) | 2025 | `7_next` |
| [pi-0.7: a Steerable Model with Emergent Capabilities](https://www.pi.website/blog/pi07) - Physical Intelligence | 2026 | `7_next` |
| [GR00T N1: An Open Foundation Model for Generalist Humanoid Robots](https://d1qx31qr3h6wln.cloudfront.net/publications/GR00T_1_Whitepaper.pdf) - NVIDIA | 2025 | `7_next` |
| [Gemini Robotics: Bringing AI into the Physical World](https://arxiv.org/abs/2503.20020) - Google DeepMind | 2025 | `7_next` |
| [World Simulation with Video Foundation Models for Physical AI](https://arxiv.org/abs/2511.00062) - NVIDIA | 2025 | `7_next` |
| [Fei-Fei Li's World Labs speeds up the world model race with Marble](https://techcrunch.com/2025/11/12/fei-fei-lis-world-labs-speeds-up-the-world-model-race-with-marble-its-first-commercial-product/) - TechCrunch | 2025 | `7_next` |

These last entries are not implemented in the exercises. They are the direction
the SOTA section of the course points to: once a model can read an image and
follow an instruction, the next step is acting in the physical world and
simulating it.

### Datasets Used in the Exercises

All of these download automatically on first run, except the meter images, which
come from the Hugging Face Hub. Sizes are given so you can plan disk space.

**Vision**

| Dataset | Content | Size | Used by |
|---------|---------|------|---------|
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 32x32 images, 10 classes | 170 MB | `4_vit/2_vit_scratch_cifar10` |
| [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | 101,000 food photos, 101 classes | 5 GB | `4_vit/A1_vit_scratch_food` |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 28x28 clothing images | 30 MB | `5_clip/2_clip_fashion_mnist_scratch` |
| [STL-10](https://cs.stanford.edu/~acoates/stl10/) | 96x96 images, 10 classes + unlabeled | 2.5 GB | `6_vlm/A1_vlm_stl10_scratch` |
| [MNIST](http://yann.lecun.com/exdb/mnist/) | 70,000 handwritten digits | 11 MB | `A1_vae`, `A2_sd` |

**Language**

| Dataset | Content | Size | Used by |
|---------|---------|------|---------|
| [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | 150,000+ QA pairs with unanswerable questions | 45 MB | `2_transformer`, `3_tr_model` |
| [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) | 50,000 movie reviews for sentiment | 130 MB | `1_intro_cnn_nlp/3_nlp` |

**Vision-language**

| Dataset | Content | Size | Used by |
|---------|---------|------|---------|
| [henrik-dra/energy-meter](https://huggingface.co/datasets/henrik-dra/energy-meter) | 168 photos of electricity meters with digit labels (138 train / 30 test) | 60 MB | `6_vlm/3_vlm_ocr_paligemma` |

A note on scale: the meter dataset is deliberately tiny so the OCR fine-tuning
example finishes in minutes on a laptop GPU. It is enough to reach roughly 90%
accuracy, but it is also the reason a larger model stops helping - see
[Hardware Scope](#hardware-scope-built-for-8-gb-designed-to-scale) above.


### Online Courses
- Deep Learning Specialization - Andrew Ng
- Fast.ai Practical Deep Learning
- Hugging Face NLP Course
- Stanford CS231n: Computer Vision
- Stanford CS224n: Natural Language Processing

### Documentation
- PyTorch Documentation: https://pytorch.org/docs/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Diffusers Documentation: https://huggingface.co/docs/diffusers/
- PEFT Documentation: https://huggingface.co/docs/peft/

### Community
- Hugging Face Forums: https://discuss.huggingface.co/
- PyTorch Forums: https://discuss.pytorch.org/
- Papers With Code: https://paperswithcode.com/
- Reddit r/MachineLearning

---

## Acknowledgments

This curriculum stands on work released freely by others - the papers, the model
weights, the libraries and the labeled datasets that make hands-on teaching
possible at all.

- The PyTorch team for the deep learning framework
- Hugging Face for the libraries and the Hub that put these models a few lines of code away
- Google Research, OpenAI, Microsoft, Meta AI and Alibaba for publishing both the papers and the weights
- StabilityAI for open-source diffusion models
- The authors and maintainers of the public datasets listed above, whose labeling effort this course depends on
- The broader open-source AI community

Every model and dataset referenced here remains under its own license - please
check each one before using it beyond study.
