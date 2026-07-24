# M.Sc. in AI: Project-Portfolio (In Progress)

## Table of Contents
* [Generative AI](#generative-ai)
  - [Teaching an LLM to Count (GRPO)](#teaching-an-llm-to-count-grpo) [[GitHub-z0101]](https://github.com/umscai/z0101)
  - [NASA Mission Intelligence: Developing a RAG-Based Chat System](#nasa-mission-intelligence-developing-a-rag-based-chat-system) [[GitHub-z0102]](https://github.com/umscai/z0102)
  - [OmniTrainer: Multimodal Customer Service Trainer](#omnitrainer-multimodal-customer-service-trainer) [[GitHub-z0103]](https://github.com/umscai/z0103)
* [AI Programming with Python](#ai-programming-with-python)
  - [CNN Image Classifiers Comparison](#cnn-image-classifiers-comparison) [[GitHub-z0201]](https://github.com/umscai/z0201)
  - [Deep Learning-Based Botanical Classification via Transfer Learning](#deep-learning-based-botanical-classification-via-transfer-learning) [[GitHub-z0202]](https://github.com/umscai/z0202)
* [ML with Pytorch](#ml-with-pytorch)
  - [Finding Donors Project (Supervised)](#finding-donors-project-supervised) [[GitHub-z0302]](https://github.com/umscai/z0302)
  - [Create Your Own Image Classifier (Deep Learning)](#create-your-own-image-classifier-deep-learning) [[GitHub-z0301]](https://github.com/umscai/z0301)
  - [Identify Customer Segments (Unsupervised)](#identify-customer-segments-unsupervised) [[GitHub-z0303]](https://github.com/umscai/z0303)
* [Agentic AI](#agentic-ai)
  - [Autonomous Trip Planner](#autonomous-trip-planner) [[GitHub-z0401]](https://github.com/umscai/z0401)
  - [Agentic Jira-Style Management](#agentic-jira-style-management) [[GitHub-z0402]](https://github.com/umscai/z0402)
  - [AI Research Agent on Gaming Industry](#ai-research-agent-on-gaming-industry) [[GitHub-z0403]](https://github.com/umscai/z0403)
  - [Multi-Agent Orchestration System](#multi-agent-orchestration-system) [[GitHub-z0404]](https://github.com/umscai/z0404)
* [Deep Learning with Pytorch](#deep-learning-with-pytorch)
  - [CNN from scratch for MNIST](#cnn-from-scratch-for-mnist) [[GitHub-z0501]](https://github.com/umscai/z0501)
  - [Landmark Classification](#landmark-classification) [[GitHub-z0502]](https://github.com/umscai/z0502)
  - [Multilingual Sentiment Analysis](#multilingual-sentiment-analysis) [[GitHub-z0503]](https://github.com/umscai/z0503)
  - [Face Generation](#face-generation) [[GitHub-z0504]](https://github.com/umscai/z0504)
* [Agentic AI Engineer with LangChain and LangGraph](#agentic-ai-engineer-with-langchain-and-langgraph)
  - [Report-Building Agent](#report-building-agent) [[GitHub-z0601]](https://github.com/umscai/z0601)
  - [Energy Advisor](#energy-advisor) [[GitHub-z0602]](https://github.com/umscai/z0602)
  - [Building Agents Autonomous Knowledge Agent](#building-agents-autonomous-knowledge-agent) [[GitHub-z0603]](https://github.com/umscai/z0603)
  - [PriceScout: Agentic Analyst](#pricescout-agentic-analyst) [[GitHub-z0604]](https://github.com/umscai/z0604)
* [Data Engineer wirh AWS](#data-engineer-wirh-aws)
  - [Data Modeling with Cassandra](#data-modeling-with-cassandra) [[GitHub-z0701]](https://github.com/umscai/z0701)
  - [Cloud Data Warehouses](#cloud-data-warehouses) [[GitHub-z0702]](https://github.com/umscai/z0702)
  - [STEDI Human Balance Analytics](#stedi-human-balance-analytics) [[GitHub-z0703]](https://github.com/umscai/z0703)
  - [Data Pipelines with Airflow](#data-pipelines-with-airflow) [[GitHub-z0704]](https://github.com/umscai/z0704)
* [Data Analyst](#data-analyst)
  - [Investigate a Dataset](#investigate-a-dataset) [[GitHub-z0801]](https://github.com/umscai/z0801)
  - [Real World Data Wrangling with Python](#real-world-data-wrangling-with-python) [[GitHub-z0802]](https://github.com/umscai/z0802)
  - [Communicate Data Findings](#communicate-data-findings) [[GitHub-z0803]](https://github.com/umscai/z0803)
* [Statistics for Data Analysis](#statistics-for-data-analysis)
  - [Describe Health and Sleep Quality Data](#describe-health-and-sleep-quality-data) [[GitHub-z0804]](https://github.com/umscai/z0804)
  - [Calculate Basketball Scoring Probabilities](#calculate-basketball-scoring-probabilities) [[GitHub-z0805]](https://github.com/umscai/z0805)
  - [Analyze A/B Test Results](#analyze-ab-test-results) [[GitHub-z0806]](https://github.com/umscai/z0806)
  - [Model Salary Data with Linear Regression](#model-salary-data-with-linear-regression) [[GitHub-z0807]](https://github.com/umscai/z0807)
* [Ethics in AI for AI Masters Program](#ethics-in-ai-for-ai-masters-program)
  - [AI Ethics for Personalized Budget Prediction](#ai-ethics-for-personalized-budget-prediction) [[GitHub-z0901]](https://github.com/umscai/z0901)




## Generative AI
__Course Skills__:<br>
- __Generative AI Fundamentals__:Prompt Engineering for Classification | Foundation Model Concepts | Model Adaptation | Generative AI Fluency |
Generative AI Evaluation Implementation | Ethical AI Awareness | Generative AI Evaluation | Applying Generative AI to
Use Cases | Text generation | Basic PyTorch | Prompt Engineering | Generative AI Awareness | Neural network basics
| Deep learning | Reinforcement Fine-Tuning using GRPO | Foundation Models<br>
- __Large Language Models (LLMs) and Retrieval Augmented Generation (RAG)__: Large Language Models | LLM Analysis and Capabilities | Retrieval-Augmented Generation | Prompt Engineering<br>
- __Multimodal AI Applications__: Image pre-processing | Word embeddings | Ethical AI | AI Audio and Speech Analysis | Diffusion Models | Yolo algorithm
| Model evaluation | Text generation | Computer vision fluency | Image classification | Large Language Models |
Image generation | Image segmentation | Computer Vision Transformers | Gemini API | Tokenization | Multimodal AI
Implementation<br>

### Teaching an LLM to Count (GRPO)
The objective of this project is to augment a pre-trained **Large Language Model (LLM)** with a specialized cognitive skill: precise character-level frequency analysis (letter counting). Standard LLMs often struggle with this due to sub-word tokenization, which obscures individual characters. We will move beyond zero-shot or few-shot prompting to implement a robust, automated fine-tuning pipeline.

#### Technical Methodology

1. **Base Model Selection:** We begin with a high-performance, pre-trained base model (e.g., **Qwen2.5-3B-Instruct**), which provides a strong linguistic foundation but requires domain-specific alignment for granular character counting.
2. **Fine-Tuning Architecture (PEFT/LoRA):** To maintain computational efficiency and prevent catastrophic forgetting, we utilize **Parameter-Efficient Fine-Tuning (PEFT)**. Specifically, we apply **LoRA (Low-Rank Adaptation)** to the attention and MLP layers, training only a small subset of weights rather than the entire parameter space.
3. **Reinforcement Learning Framework (GRPO):** Rather than standard Supervised Fine-Tuning (SFT), we will employ **Group Relative Policy Optimization (GRPO)**. This is a "critic-free" RL framework that:
  * Generates a group of multiple candidate responses for each prompt.
  * Scores them against each other to calculate "relative advantage."
  * Eliminates the need for a separate Value Model, significantly reducing VRAM requirements.
4. **Reward Function Engineering:** To automate the alignment process and avoid **RLHF (Reinforcement Learning from Human Feedback)**, we define deterministic reward functions:
  * **Accuracy Reward:** Binary or scalar score based on the mathematical correctness of the count.
  * **Format Reward:** High weight given to responses that follow a specific "Chain-of-Thought" (CoT) format (e.g., using `<think>` tags).

5. **Compute Stack (Unsloth & vLLM):**
  * **Unsloth:** Used as the training backend to accelerate the LoRA gradient updates and minimize memory overhead.
  * **vLLM:** (Virtual LLM) Integrated as the fast inference engine to handle the high-throughput generation required for the GRPO group sampling.

#### GRPO Training Architecture

| Component | Responsibility | Technical Benefit |
| --- | --- | --- |
| **vLLM (Rollout Engine)** | Fast generation of  responses per prompt | Drastically reduces the time spent in the "inference" phase of RL training. |
| **Reward Functions** | Deterministic verifiers (Python logic) | Eliminates human-in-the-loop, allowing for millions of automated feedback steps. |
| **Unsloth (Optimizer)** | LoRA weight updates via Triton kernels | 2x-3x faster training and allows 4-bit/8-bit QLoRA on consumer hardware. |
| **GRPO Strategy** | Group-relative advantage calculation | No "Critic" model needed; saves ~50% VRAM compared to traditional PPO. |


#### Project GRPO Diagram
using unsloth  and vLLM
![png](./z0101/demo_files/demo_3_0.png)<br>
#### Training Progress
The following gragh shows the training progress for 200 steps where reward increasing and it's variance decreasing, which shows the successful tuning!<br>
![png](./z0101/demo_files/demo_5_0.png)<br>

---
---

### NASA Mission Intelligence: Developing a RAG-Based Chat System
__Project Outline:__
1. **Data Ingestion:** Selected text files are partitioned into overlapping chunks, converted into embedding vectors using OpenAI’s embedding models, and stored in a local **ChromaDB** vector database.
2. **Retrieval:** User queries are converted into embeddings to retrieve the  most similar context vectors from ChromaDB.
3. **Augmentation & Generation:** Conversation history is managed through summarization, truncation, or sliding windows. This history—combined with the retrieved context, user query, and a curated system prompt—is fed into an OpenAI LLM to generate a response.
4. **Evaluation & Optimization:** The pipeline is tested and evaluated using the **RAGAS** (RAG Assessment) framework. Using a dataset of prepared questions and reference answers, the system is tuned by adjusting parameters such as chunk size, overlap, model selection, and temperature.
5. **User Interface:** A **Streamlit** GUI has been developed to handle user queries, display responses, and provide real-time feedback on "reference-free" evaluation metrics.<br>
#### Project RAG Diagram
![png](./z0102/demo_files/demo_3_0.png)<br>

**Sample QA and Evaluation**
```bash
(zpyenv2) max@m221:test_component$ python test_evaluation_dataset.py --dataset ../test_dataset/evaluation_dataset_02_NQA.json --backend 1 --model 1 --n-docs 5
...
--------------------------------------------------------------------------------
Q3-disaster-analysis: did chamber pressure decreased during mission, and why?
A3-disaster-analysis:  As a result of these vibrations, the engine chamber pressure decreased to the level where the two low-level thrust sensors, the thrust- okay sensors, initiated center engine cut-off.
--------------------------------------------------------------------------------

🔎 Retrieving 5 documents...
✅ Retrieved 5 documents:

   [1] technical - as13_tec
       Mission: apollo_13
       Preview: han we've seen on previous flights, and it started at about 160 seconds into the...

   [2] technical - as13_tec
       Mission: apollo_13
       Preview: suit pressure down there?

053:34:53 CC
We're reading 4.3, Fred.

053:34:59 LMP
...

   [3] technical - as13_tec
       Mission: apollo_13
       Preview: ton.

053:42:24 CC
Apollo 13, Houston.

053:42:30 CDR
Go ahead, Houston.

053:42...

   [4] technical - as13_tec
       Mission: apollo_13
       Preview: si per hour between then and now, the Pressure should read about 710 psi. Stand ...

   [5] technical - as13_tec
       Mission: apollo_13
       Preview: CC
Okay. And one other thing we noticed. When you pressurized the RCS, we got an...

🤖 Generating response (using gpt-4o-mini)...
✅ Response generated:

   Yes, the chamber pressure decreased during the mission. This decrease was a result of vibrations that started at about 160 seconds into the S-II burn, which caused the engine chamber pressure to decrease to a lower level [Document 1].

📊 Evaluating response quality...
✅ Evaluation scores:
   faithfulness              1.0000
   answer_relevancy          0.8894
   bleu_score                0.0181
   rouge_score               0.3143
   non_llm_context_precision_with_reference 1.0000

```
**Evalation Results Explained By Gemini**

These metrics are part of the **RAG (Retrieval-Augmented Generation)** evaluation framework, likely using a tool like **Ragas** or **DeepEval**. They measure different "health" indicators of your AI system.

Here is a breakdown of what your specific scores mean:

### 1. Faithfulness (1.0000)

* **What it is:** Measures if the answer is derived *only* from the retrieved context. It checks for "hallucinations."
* **Your Score (Perfect):** A 1.0 means your model stayed completely 180° true to the provided data. Every claim made in the response can be found in the source documents you gave it.

### 2. Answer Relevancy (0.8894)

* **What it is:** Measures how well the answer actually addresses the user's question. It ignores the context and just looks at the **Question vs. Answer**.
* **Your Score (Good):** A 0.88 suggests the answer is very helpful and stays on topic, though there might be slight "fluff" or minor parts of the question that weren't fully addressed.

### 3. BLEU Score (0.0181)

* **What it is:** A traditional NLP metric that counts **exact word matches** between your model's answer and a "ground truth" (human) reference.
* **Your Score (Very Low):** Don't panic! A low BLEU score is common in LLMs. It means your AI didn't use the *exact same words* as the human reference. Because LLMs paraphrase, BLEU is often a poor measure of actual quality for chat-style answers.

### 4. ROUGE Score (0.3143)

* **What it is:** Similar to BLEU, but focuses on **recall**—how much of the human reference was captured by the AI.
* **Your Score (Average):** 0.31 means the AI captured about 31% of the overlapping phrases from the reference. This is better than your BLEU score, suggesting the "essence" of the answer is there, even if the wording is different.

### 5. Non-LLM Context Precision with Reference (1.0000)

* **What it is:** This evaluates your **Retriever**. It checks if the "correct" documents (the ones that contain the answer) were ranked at the very top of the results.
* **Your Score (Perfect):** A 1.0 indicates that your search engine/vector database is working perfectly—it found the exact right information and put it at the top of the list for the model to read.

---

### Summary of your Results:

* **The Good:** Your retrieval system is perfect (**Context Precision**), and your model is not lying or hallucinating (**Faithfulness**).
* **The Neutral:** Your **BLEU/ROUGE** scores are low, but that usually just means your AI is writing in its own style rather than copying the reference answer word-for-word.
* **The Takeaway:** This is a very "safe" and "accurate" RAG pipeline.

---
---

### OmniTrainer: Multimodal Customer Service Trainer
In the context of multimodal Large Language Models (LLMs) and customer service, **OmniTrainer** refers to a framework or platform designed to train "omni-modal" AI agents. These agents are trained to process and respond to multiple forms of data—text, voice, images, and video—simultaneously, rather than in silos.<br>
While the term is sometimes used for physical rehabilitation equipment, in the AI space, it represents the shift toward **holistic, cross-modal training** for support agents.

### Core Components of OmniTrainer
An OmniTrainer system typically utilizes three key modules to build a customer service expert:
1. **Input Fusion (The "Senses"):** Instead of just reading a chat transcript, the model is trained on a variety of data types. This includes product manuals (text), troubleshooting videos (video/audio), and circuit diagrams (images).
2. **Omni-modal Reasoning:** The model doesn't just convert audio to text to understand it; it learns to "reason" across modalities. For example, it can listen to the *tone* of a customer's voice while looking at a *screenshot* of an error they sent to determine the urgency of the issue.
3. **Cross-Modal Generation:** The trainer teaches the AI to respond in the most helpful format. If a customer asks, "How do I fix this part?" the agent might respond with a text explanation accompanied by a generated image or a specific clip from a training video.
<br>

#### project Block Diagram

![png](./z0103/demo_files/demo_3_0.png)<br>

#### Front-End: Gradio
![png](./z0103/demo_files/demo_5_0.png)<br>

#### Back-End: FastAPI REST API
![png](./z0103/demo_files/demo_7_0.png)<br>
![png](./z0103/demo_files/demo_8_0.png)<br>

#### Universal Instrumentation & AI Evaluation: The OTel-Phoenix Stack
- __OpenTelemetry__ (The Trace Provider): Standardizes data collection by capturing high-fidelity Spans and Traces across your Python services. It abstracts the transport layer, ensuring all LLM inputs, outputs, and intermediate tool calls are recorded in a vendor-neutral format.
- __Arize Phoenix__ (The Backend & Evaluator): Serves as the localized OpenInference repository for storage and visualization. It applies automated heuristic and LLM-based evaluations to the incoming trace data to identify latency bottlenecks, retrieval failures, and grounding errors.<br>
![png](./z0103/demo_files/demo_10_0.png)<br>

#### Analytics
![png](./z0103/demo_files/demo_12_0.png)<br>

---
---
---

## AI Programming with Python
__Course Skills__:<br>
- __Beginner Python PCEP™ Certification Prep:__ Python functions | Python methods | Text processing in Python | Functional Python | Boolean expressions | Python
operators | Basic Python | List comprehension | Python syntax | Python data types | Jupyter notebooks | Python best
practices | Python variables | Control flow in Python | Python Certified Entry-Level Programmer | Python string methods
| Python exception handling | Built-in Python functions | Python function definition | Python data structures | Python
collections<br>
- __Numpy, Pandas, Matplotlib:__ Python package management | Pandas | Pip | Jupyter notebooks | Anaconda | matplotlib | NumPy | Python packaging<br>
- __Neural Networks - AI Programming with Python:__ Logistic regression | Deep learning framework proficiency | Classification models | Feedforward neural networks | Deep
learning | Transfer learning | Training neural networks | Neural network basics | Basic PyTorch | Gradient descent |
Perceptron | Neural network mechanics | Backpropagation | PyTorch<br>
- __Programming Transformers with PyTorch:__ Generative AI Awareness | Text generation | Attention mechanisms | GPT | Hugging Face | Transformer neural networks
| Foundation Model Concepts | Word embeddings | PyTorch | Natural language processing | NLP transformers<br>

---
---

### CNN Image Classifiers Comparison
Basic skill to use inference function to classify images (dog breeds) with different architecture (VGG16, ResNet18, and AlexNet)<br>
Sample elapsed time for classification of 40 images:
- VGG16:  17 sec
- ResNet18: 5 sec
- AlexNet: 2 sec

![png](./z0201/demo_files/demo_3_0.png)<br>

---
---

### Deep Learning-Based Botanical Classification via Transfer Learning
**Technical Summary:** This project implements an automated image classifier designed to categorize `102` distinct flower species (using `6552` training image). Utilizing a transfer learning methodology, the system leverages a pre-trained deep convolutional neural network (CNN) within the __PyTorch__ framework. By freezing the feature extraction layers and fine-tuning the fully connected classifier head, the model efficiently adapts high-level visual features to the specific nuances of botanical taxonomy, ensuring high accuracy with optimized computational overhead.

#### Command Line Training Script
```console
(zpyenv3) max@m221:z0202$ python train.py -h
usage: train.py [-h] [--data_dir DATA_DIR] [--out_dir OUT_DIR] [--learning_rate LEARNING_RATE] [--dropout DROPOUT] [--num_epochs NUM_EPOCHS] [--momentum_beta1 MOMENTUM_BETA1] [--no_decoupled_decay] [--model_name {efficientnet_b0,vgg16,resnet18}]
                [--hidden_units HIDDEN_UNITS [HIDDEN_UNITS ...]] [--gpu]

Train a deep learning model on a flowers dataset.

options:
  -h, --help            show this help message and exit
  --data_dir DATA_DIR   Dataset directory
  --out_dir OUT_DIR, --save_dir OUT_DIR
                        Output directory for checkpoints and logs
  --learning_rate LEARNING_RATE
                        Learning rate for optimizer
  --dropout DROPOUT     Dropout rate for the model's classification head
  --num_epochs NUM_EPOCHS
                        Number of training epochs
  --momentum_beta1 MOMENTUM_BETA1
                        Momentum for SGD (not used here) or Beta1 for Adam
  --no_decoupled_decay  Disable AdamW (decoupled weight decay)
  --model_name {efficientnet_b0,vgg16,resnet18}, --arch {efficientnet_b0,vgg16,resnet18}
                        Architecture to use
  --hidden_units HIDDEN_UNITS [HIDDEN_UNITS ...]
                        List of hidden units (e.g., --hidden_units 512 256)
  --gpu                 Use GPU for inference if available
(zpyenv3) max@m221:z0202$

```

#### Command Line Prediction Script
```console
(zpyenv3) max@m221:z0202$ python predict.py -h
usage: predict.py [-h] [--top_k TOP_K] [--category_names CATEGORY_NAMES] [--gpu] input checkpoint

Predict image class using a trained checkpoint.

positional arguments:
  input                 Path to the input image
  checkpoint            Path to the model checkpoint

options:
  -h, --help            show this help message and exit
  --top_k TOP_K         Return the top K most likely classes
  --category_names CATEGORY_NAMES
                        Path to JSON file mapping categories to real names
  --gpu                 Use GPU for inference if available
(zpyenv3) max@m221:z0202$

```

#### Sample Prediction Call
```console
(zpyenv3) max@m221:z0202$ python predict.py  ./flowers/test/53/image_03652.jpg ./out0/checkpoint_efficientnet_b0.pth --category_names cat_to_name.json --gpu --top_k 5
Using device: cuda
Loading a Model from Checkpoint data
Loading Model with best weight for inference

Results for ./flowers/test/53/image_03652.jpg:
01- 85.48981%: class-053: Primula
02- 06.58298%: class-046: Wallflower
03- 01.37029%: class-026: Corn Poppy
04- 01.32544%: class-096: Camellia
05- 01.27690%: class-070: Tree Poppy
(zpyenv3) max@m221:z0202$

```

#### Sample Training Run and Results

```console
(zpyenv3) max@m221:z0202$ python train.py --model_name efficientnet_b0 --num_epochs 20 --hidden_units 640 256 --gpu
Data directory validation passed for : flowers folder structure.
train: 6552  (80.0%)
valid: 818   (10.0%)
test : 819   (10.0%)
Adding custom classification head to pre-trained model-efficientnet_b0 for fine-tuning/training
-------------------------------

Starting training on device: cuda
{'epoch': '0001', 'train_loss': '2.416221', 'train_acc': '0.540140', 'valid_loss': '1.072499', 'valid_acc': '0.838631'}
{'epoch': '0002', 'train_loss': '0.861861', 'train_acc': '0.851954', 'valid_loss': '0.513159', 'valid_acc': '0.903423'}
{'epoch': '0003', 'train_loss': '0.501707', 'train_acc': '0.903694', 'valid_loss': '0.365354', 'valid_acc': '0.926650'}
{'epoch': '0004', 'train_loss': '0.362634', 'train_acc': '0.925672', 'valid_loss': '0.296672', 'valid_acc': '0.933985'}
{'epoch': '0005', 'train_loss': '0.280905', 'train_acc': '0.934371', 'valid_loss': '0.280596', 'valid_acc': '0.936430'}
{'epoch': '0006', 'train_loss': '0.254990', 'train_acc': '0.937118', 'valid_loss': '0.262645', 'valid_acc': '0.940098'}
{'epoch': '0007', 'train_loss': '0.231915', 'train_acc': '0.940324', 'valid_loss': '0.255474', 'valid_acc': '0.925428'}
{'epoch': '0008', 'train_loss': '0.192442', 'train_acc': '0.950244', 'valid_loss': '0.220377', 'valid_acc': '0.946210'}
{'epoch': '0009', 'train_loss': '0.163469', 'train_acc': '0.959249', 'valid_loss': '0.215704', 'valid_acc': '0.944988'}
{'epoch': '0010', 'train_loss': '0.155733', 'train_acc': '0.959096', 'valid_loss': '0.223175', 'valid_acc': '0.940098'}
{'epoch': '0011', 'train_loss': '0.150089', 'train_acc': '0.959554', 'valid_loss': '0.220589', 'valid_acc': '0.944988'}
{'epoch': '0012', 'train_loss': '0.154149', 'train_acc': '0.956349', 'valid_loss': '0.224056', 'valid_acc': '0.944988'}
{'epoch': '0013', 'train_loss': '0.129248', 'train_acc': '0.965659', 'valid_loss': '0.223066', 'valid_acc': '0.938875'}
{'epoch': '0014', 'train_loss': '0.125063', 'train_acc': '0.965354', 'valid_loss': '0.217449', 'valid_acc': '0.944988'}
{'epoch': '0015', 'train_loss': '0.117510', 'train_acc': '0.968864', 'valid_loss': '0.190636', 'valid_acc': '0.948655'}
{'epoch': '0016', 'train_loss': '0.118217', 'train_acc': '0.966422', 'valid_loss': '0.196016', 'valid_acc': '0.949878'}
{'epoch': '0017', 'train_loss': '0.112734', 'train_acc': '0.966880', 'valid_loss': '0.212886', 'valid_acc': '0.938875'}
{'epoch': '0018', 'train_loss': '0.112814', 'train_acc': '0.968864', 'valid_loss': '0.198145', 'valid_acc': '0.943765'}
{'epoch': '0019', 'train_loss': '0.105522', 'train_acc': '0.969170', 'valid_loss': '0.186463', 'valid_acc': '0.949878'}
{'epoch': '0020', 'train_loss': '0.106457', 'train_acc': '0.970849', 'valid_loss': '0.197783', 'valid_acc': '0.947433'}

Training completed in: 14m 44s
-------------------------------

Starting final evaluation on Test dataset
Test Loss: 0.2639 	Acc%: 92.1%

Test evaluation completed in: 0m 4s
-------------------------------

Checkpoint items:

{'best_model_param_path': PosixPath('out/best_model_param_efficientnet_b0.pth'),
 'best_state_dict': OrderedDict([...]),
 'best_val_acc': 94.988,
 'class_to_idx': {...},
 'decoupled_weight_decay': True,
 'dropout': 0.2,
 'hidden_units_list': [...],
 'learning_rate': 0.001,
 'model_name': 'efficientnet_b0',
 'momentum_beta1': 0.8,
 'num_classes': 102,
 'num_epochs': 20,
 'optimizer_state': {...},
 'out_path': PosixPath('out'),
 'state_dict': OrderedDict([...]),
 'test_acc': 92.063,
 'training_history_path': PosixPath('out/training_history_efficientnet_b0.csv')}
-------------------------------

Saving final checkpoint...

Saved checkpoint in: out/checkpoint_efficientnet_b0.pth
(zpyenv3) max@m221:z0202$

```

![png](./z0202/demo_files/demo_3_1.png)<br>

---
---
---

## ML with Pytorch
__Course Skills__:<br>
- __Supervised Learning:__ Naive bayes classifiers | Model evaluation | Support vector machines | Decision trees | Convolutional kernels
| scikit-learn | Perceptron | Categorical data visualization | Statistical modeling fundamentals | Chart types |
Quantitative data visualization | Linear regression | Spam detection | Logistic regression | Professional presentations |
Hyperparameter tuning<br>
- __Introduction to Neural Networks with PyTorch:__ Gradient descent | AI algorithms in Python | Training neural networks | NumPy | Backpropagation | Overfitting
prevention | Deep learning fluency | PyTorch<br>
- __Unsupervised Learning:__ Gaussian mixture models | Single linkage clustering | K-means clustering | Dimensionality reduction | Market
segmentation | Cluster models | Principal component analysis | Independent component analysis | Dbscan<br>

### Finding Donors Project (Supervised)
The goal of this project is to use `scikit-learn` tools to find potential donors for charity based on census data, while the binary target (income) has an unbalanced distribution (25% vs 75%).
`Adaboost` selected for training and hyperparameter optimization, and considering unbalanced target, the `F0.5-Score` used as metric (with $\beta<1$ more emphasis on precison than recall), after some round of course tuning, the following plot shows the final fine tuning of 3 selected hyperparameters

![png](./z0302/demo_files/demo_2_0.png)



#### Discussion

|     Metric     | Unoptimized Model | Optimized Model | Optimized Model on reduced data |
| :------------: | :---------------: | :-------------: | :-----------------------------: |
| Accuracy Score |      0.8284       |     0.8692      |               0.8582            |
| F-score        |      0.6478       |     0.7475      |               0.7251            |



- optimized model provide `10%` improvement on our `F-Score` metric which is proper metric for our target with un-balanced distribution.
- Using `feature_importances_` available for `AdaBoost`, we can select top 5 (most important) features, and use them as reduced data/feature, and the question is:
- _If training time was a factor, would you consider using the reduced data as your training set?_
  - If training time or computational resources were a constraint, I would **strongly consider** using the reduced dataset. In a production environment, the "cost" of training and the **inference latency** (the time it takes for the model to make a single prediction) are often more critical than a marginal 2% gain in F-score.
  - However, this decision is governed by the **Rule of Diminishing Returns**. As noted, our top 5 features represent roughly **80% of the cumulative importance**. If the application is high-stakes—such as a large-scale charity campaign where a 2% increase represents millions of dollars in potential donations—I would aim for a "middle ground," selecting enough features to reach a **90-95% importance threshold** to recover that lost performance while still saving time.
  - __The rule of diminishing returns in feature selection__ states that
adding more features to a machine learning model initially increases performance, but eventually yields smaller, marginal gains. Beyond an optimal point, additional features may lead to higher computational costs and lower performance, often referred to as negative returns

---
---

### Create Your Own Image Classifier (Deep Learning)
The goal for this project is to create an image classifier for [CIFAR10](https://www.cs.toronto.edu/~kriz/cifar.html) images, which are 32x32 images!
The idea is to use ResNet18 which is used for input image size `224x224` with `1000` classes at output, and modified for our image size with `10` classes at output, and re-train the full model without keeping any layer/weight in frozen mode.

#### ResNet18-CIFAR10 Mode Diagram
![png](./z0301/demo_files/demo_42_0.png)

### Sample CIFAR10 images
![png](./z0301/demo_files/demo_13_0.png)

#### Training Progress

![png](./z0301/demo_files/demo_25_1.png)

#### Train/Validation/Test Accuracy
```consol
    Evaluate Training Set with best-model
    Eval Loss: 0.0027 	Acc%: 100.0%

    Evaluate Validation Set with best-model
    Eval Loss: 0.1626 	Acc%: 95.5%

    Evaluate TEST Set with best-model
    Eval Loss: 0.1828 	Acc%: 95.0%
```

#### Confusion Matrix on Test Data (10 classes)
![png](./z0301/demo_files/demo_32_0.png)

#### Visualizing trained Model Filters (What is the AI seeing?)
![png](./z0301/demo_files/demo_34_0.png)


#### What make AI decide at last layers? (Grad-CAM)
**Grad-CAM** (_Gradient-weighted Class Activation Mapping_) is a powerful technique for "explainable AI."
It produces a heatmap over an image, highlighting the specific pixels that the model used to make its decision.
For example, if the model predicts "dog," Grad-CAM might show high intensity around the ears and snout, proving it isn't just looking at the grass in the background.<br>
![png](./z0301/demo_files/demo_38_0.png)

#### Create Gradio App on Hugging Face (Free Tire)

Note: on HuggingFace free tire space, model will stop/sleep after a while; when we visit the space, we have to click restart button to trigger the build again, this will take some times, then we can use the model<br>
[Link: https://huggingface.co/spaces/yxar/cifar10-classifier](https://huggingface.co/spaces/yxar/cifar10-classifier)

![image.png](./z0301/demo_files/e5759249-7099-469b-8dd0-5bd6c99e3c27.png)


---
---

### Identify Customer Segments (Unsupervised)
**Goal:** Identify the core customer base for a German mail-order company by applying unsupervised learning to demographic data. By segmenting the general population and comparing it against the existing customer base, we can pinpoint which demographics are most likely to respond to marketing efforts.

#### 1. Robust Data Preprocessing & Strategy

The dataset presented significant real-world challenges, including complex missingness and mixed data types.

* **Missing Data Analysis:** Identified that data was **Missing Not at Random (MNAR)**. Instead of simple deletion, rows with high missingness were isolated as a distinct "special cluster" to be integrated into the final analysis, ensuring no loss of potential behavioral insights.
* **Feature Engineering:** Standardized disparate missing value codes to `NaN`, performed log transformations on skewed numerical features to normalize distributions, and re-engineered mixed/categorical variables for compatibility with distance-based algorithms.
* **Scaling & Imputation:** Applied a consistent pipeline of median imputation and standard scaling to prepare the data for dimensionality reduction.

#### 2. Dimensionality Reduction (PCA)

To handle multicollinearity and reduce noise, I utilized **Principal Component Analysis (PCA)**.

* **Variance Goal:** Retained **90% of the explained variance**.
* **Feature Interpretation:** Analyzed the top positive and negative feature loadings for the first 3 PCA components to understand the underlying demographic "drivers" (e.g., wealth, household size, or movement patterns).

#### 3. Clustering & Optimal K Selection

I employed **K-Means Clustering** to segment the population.

* **Evaluation:** While the Elbow Method and Calinski-Harabasz scores showed a strict decrease, I utilized **Silhouette Scores** to provide deeper insight into cluster separation and stability, eventually identifying the optimal number of segments.
* **Segment Characterization:** Integrated the "high-missingness" rows back into the analysis to ensure a comprehensive view of the population.

#### 4. Business Insights & Impact

By comparing the cluster proportions between the general population and the customer dataset, I identified:

* **The Core Target (Overrepresented):** Specific clusters (e.g., Clusters 5 and 14) where the company has a high penetration rate.
* **The "Cold" Segments (Underrepresented):** Demographics (e.g., Clusters 3 and 4) that rarely engage with the brand.
* **Actionable Strategy:** Using `inverse_transform` on cluster centroids, I mapped these segments back to their original demographic attributes (age, income, social status), providing the marketing team with a clear "persona" for future targeted campaigns.

---

#### Overall Bloack diagram
![png](./z0303/demo_files/demo_149_0.png)

#### missingness percentage on columns
![png](./z0303/demo_files/demo_18_1.png)

### missingness percentage on rows
![png](./z0303/demo_files/demo_26_1.png)

### sample distribution comparison of rows with low and high miggingness
__Missing Not at Random (MNAR)__

![png](./z0303/demo_files/demo_33_1.png)

![png](./z0303/demo_files/demo_33_9.png)

### Selecting number of PCA Components

![png](./z0303/demo_files/demo_83_0.png)

### Top-5 (positive) and Bottom-5 (negative) features on PCA component-1


![png](./z0303/demo_files/demo_89_0.png)

### selecting optimum number of clusters with Silhouette score

![png](./z0303/demo_files/demo_100_1.png)


### cluster proportion comparison (population vs customer)

- __Overrepresented Customers (The Core Target)__ (cluster 5 and 14, and to a lesser extent, 6 and 8)
- __Underrepresented Clusters (The "Cold" Segments)__ (Cluster 3 and 4, and 10)

![png](./z0303/demo_files/demo_131_0.png)


---
---
---

## Agentic AI
__Course Skills__<br>
- __Prompting for Effective LLM Reasoning and Planning__ :Iterative Prompt Development | Implementing Role-Based Prompting | Feedback Loop Design | Persona-Based Prompt Design | Implementing Prompt Chains | Systematic Prompt Refinement | CoT and ReAct | Agentic Reasoning Frameworks | Prompt Chain Design | Implementing Feedback Loops
- __Agentic Workflows__: Agentic Task Routing Design | Implementing Agentic Workflows | Implementing Agent Orchestration | Agentic Iterative Refinement Workflow Design | Agentic Workflow Design & Visualization | Implementing Parallel Agent Workflows | Implementing Sequential Task Prompt Chain Workflows | Agentic Task Routing | Agent Orchestration Design | Sequential Task Decomposition for Prompt Chaining | Implementing Reflective AI Workflows | Agentic Parallel Workflow Design
- __Building Agents__: Implementing API Integration for Agents | Implementing Single-agent RAG | Implementing AI Agent Evaluation | State Management for AI Agents | API Integration for Agents | Implementing Long-term Memory Management for AI Agents | Agent Tool Use | Database Interaction for AI Agents | Long-term Memory Management for AI Agents | Implementing Agent Memory | Implementing State Management for AI Agents | Agent Memory Design | Implementing Agent Tool Use | Web Search Integration & Data Retrieval for AI Agents | Evaluating AI Agents | Implementing Database Interaction for AI Agents | Implementing LLM Structured Outputs | Single-Agent Retrieval Augmented Generation | Implementing Web Search Integration and Data Retrieval for AI Agents | LLM Structured Outputs
- __Multi-Agent Systems__: Multi-Agent System Design | Multi-Agent Implementation | Multi-Agent State Management Concepts | Implementing Multi-Agent Orchestration | Multi-Agent Systems | Implementing Multi-Agent State Coordination | Multi-Agent Agent Orchestration Concepts | Implementing Multi-Agent Routing | Multi-Agent State Coordination Concepts | Implementing Multi-Agent RAG | Multi-Agent Routing Concepts | Implementing Multi-Agent State Management | Multi-Agent RAG Concepts

### Autonomous Trip Planner
We built an Autonomous Trip Planner that creates personalized itineraries for travelers based on budget, interests, and timing. Our implementation compares CoT and ReAct prompting strategies. To ensure accuracy, the agent utilizes a specialized toolkit featuring weather updates, activity search, and mathematical/validation tools. See the diagram below for a breakdown of our ReAct loop implementation.

![png](./z0401/demo_files/demo_4_0.png)

### Agentic Jira-Style Management

The goal of this project is to implement a robust multi-agent ecosystem designed to transform high-level **Product Specification Documents** into actionable project components—specifically **User Stories, Features, and Development Engineering Tasks**.

By leveraging an agentic workflow that mirrors standard Jira-based project management methodologies, the system automates the breakdown of complex requirements through action planning, routing, and validation.

#### The Agent Core

The framework utilizes a specialized set of agents, each serving a distinct role in the pipeline:

* **Prompting Tier:** Includes `DirectPromptAgent`, `AugmentedPromptAgent`, and `KnowledgeAugmentedPromptAgent`.
* **Knowledge Tier:** The `RAGKnowledgePromptAgent` handles retrieval-augmented generation to ensure context accuracy.
* **Orchestration Tier:**
* **`RoutingAgent`**: Directs tasks to the appropriate specialized agent.
* **`ActionPlanningAgent`**: Devises the step-by-step execution strategy for complex requests.
* **`EvaluationAgent`**: Validates outputs to ensure high-quality, project-ready documentation.

---

#### Key Workflow Stages

1. **Input:** Ingestion of Product Specification Documents.
2. **Orchestration:** The `ActionPlanningAgent` and `RoutingAgent` determine the necessary steps and assign agents.
3. **Decomposition:** Content is broken down into a hierarchical structure (**User Stories → Features → Engineering Tasks**).
4. **Validation:** The `EvaluationAgent` reviews the output against the original specs for consistency and technical feasibility.

---

The following block diagram show a simplified version of the this workflow

![png](./z0402/demo_files/demo_4_0.png)

---
### AI Research Agent on Gaming Industry

**Project Overview**
The objective of this project is to develop a custom AI agent from scratch using **pure Python**, intentionally avoiding existing agentic frameworks to ensure full control over the architecture.

**Core Features:**

* **State Machine Logic:** Orchestrates the agent's reasoning steps and transitions.
* **Session-Based Memory:** Implements short-term memory to maintain context across multi-turn conversations.
* **Dynamic Tool Access:** Utilizes function-calling to interface with a local **Vector Database** for domain-specific game knowledge.
* **Adaptive Retrieval:** If local data is insufficient, the agent autonomously switches to **Tavily Web Search** to fetch real-time information.
* **Streamlit Interface:** A clean, user-friendly GUI for real-time interaction.

#### Project block-diagram

![png](./z0403/demo_files/demo_3_0.png)

### Agent State Machine

![png](./z0403/demo_files/demo_4_0.png)

### GUI Local Vector DB management

![png](./z0403/demo_files/demo_5_0.png)

### Sample User Chat

![png](./z0403/demo_files/demo_6_0.png)

### Analytics on Tool Calls

![png](./z0403/demo_files/demo_7_0.png)

---

### Multi-Agent Orchestration System

### **Project Overview**

The goal of this project was to develop an intelligent **multi-agent orchestration system** designed to automate complex customer workflows. At its core, a **Central Coordinator** analyzes customer intent to route requests to specialized sub-agents. These agents collaborate to execute tasks such as:

* **Inventory Management:** Real-time checks for specific paper supplies.
* **Dynamic Quoting:** Generating strategic price estimates by retrieving historical data and market trends.
* **Order Fulfillment:** Processing multi-item orders and updating databases.

Each agent is equipped with specific tools to read/write to the database and perform external searches, ensuring a seamless end-to-end automation process.

### **Key Findings & Performance**

Testing across various inventory coverage levels revealed a direct correlation between stock availability and financial performance. Key observations include:

* **Revenue Growth:** Higher inventory coverage consistently led to increased sales and higher net profit.
* **Automated Restocking:** Although agents autonomously triggered re-orders (classified as operational costs) to maintain stock levels, the resulting sales volume significantly outweighed these expenses.
* **Scalability:** The trend confirms that maximizing "active inventory" coverage is the primary driver for profitability within this autonomous framework.

---
#### Project block-diagram

![png](./z0404/demo_files/demo_3_0.png)

#### total-assets change and order fulfillment

![png](./z0404/demo_files/demo_5_0.png)

---
---
---

##  Deep Learning with Pytorch
__Course Skills__<br>
- __Introduction to Deep Learning__:Neural networks | Gradient descent | Overfitting prevention | scikit-learn | Deep learning | Deep learning tools | Model performance metrics | Perceptron | PyTorch | Advanced probability | Training neural networks
- __Convolutional Neural Networks__: Image pre-processing | Image segmentation | Neural network initialization | Bounding boxes | Semantic image segmentation | Convolutional kernels | Training neural networks | U-net | PyTorch | Convolutional neural networks | Autoencoders | Image classification | Transfer learning | Model training | Object detection
- __RNNs and Transformers__: Recurrent neural networks | Training neural networks | Backpropagation | NLP transformers | Hyperparameter tuning | GPT | Bert | Long-short term memory networks | Neural networks | Word2vec
- __Building Generative Adversarial Networks__: Generative adversarial networks | Model evaluation | Deep learning techniques | Markov games | Hyperparameter tuning | Deep learning model optimization | Cyclegan | Image generation

### CNN from scratch for MNIST
## **Project Overview**

This is my **first deep learning project**, where I built a Convolutional Neural Network (CNN) from scratch to solve the classic **MNIST** handwritten digit classification challenge.

Despite using a relatively simple architecture—consisting of only **two convolutional layers**—I achieved a high test accuracy of **99.15%**. This performance was driven by two key optimization strategies:

* **Data Augmentation:** Expanding the training set with transformations to improve model robustness.
* **Hyperparameter Optimization:** Systematically tuning the network to find the most efficient configuration for the dataset.

### Network Diagram


![png](./z0501/demo_files/demo_3_0.png)

---

### Landmark Classification
The objective of this project is to classify landmark images using two distinct approaches:
1.  **Custom Architectures:** Building and training Convolutional Neural Networks (CNNs) from scratch.
2.  **Transfer Learning:** Leveraging a pre-trained **ResNext50** model.

#### Custom CNN Architectures
Given the dataset size—approximately **5,000 images across 50 classes**—training complex models from scratch is challenging due to the risk of overfitting. I designed and evaluated three architectural variations:

* **Model A (Simple):** Backbone uses $N$ single-Conv2d layers; Head uses a 2-layer Linear network (following a Flatten layer).
* **Model B (Complex):** Backbone uses $N$ double-Conv2d (back-to-back) blocks; Head uses a 2-layer Linear network (following Global Average Pooling).
* **Model C (Hybrid):** Backbone uses $N$ single-Conv2d layers; Head uses a 2-layer Linear network (following Global Average Pooling).


---

#### Scratch Model Performance Comparison
The models were evaluated based on training/validation loss and accuracy. The legend format (e.g., `C_L5_F64_TestAcc72`) indicates the model type, number of layers ($L$), initial filter count ($F$), and final test accuracy.

| Legend | Model | Layers ($L$) | Filters ($F$) | Test Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **A_L5_F32** | `MyModelA` | 5 | 32 | **59%** |
| **B_L5_F32** | `MyModelB` | 5 | 32 | **71%** |
| **B_L5_F64** | `MyModelB` | 5 | 64 | **67%** |
| **C_L5_F32** | `MyModelC` | 5 | 32 | **70%** |
| **C_L5_F64** | `MyModelC` | 5 | 64 | **72%** |

---

#### Transfer Learning Performance
By utilizing a pre-trained **ResNext50** model, performance significantly improved compared to the scratch models:

* **Phase 1 (Feature Extraction):** Training only the classifier head for 15 epochs yielded ~**70% accuracy**.
* **Phase 2 (Fine-Tuning):** Training the full model for an additional 10 epochs increased the final accuracy to **84%**.



The following graphs illustrate the training dynamics for these models:


#### CNN from Scratch
![png](./z0502/demo_files/demo_6_0.png)



#### Transfer learning
![png](./z0502/demo_files/demo_9_0.png)



### Sample Run
![png](./z0502/demo_files/demo_10_0.png)

---
---

### Multilingual Sentiment Analysis
This project focuses on building a **Multilingual Sentiment Analysis** pipeline by leveraging the power of pre-trained Transformer models. Instead of training new models from scratch, it utilizes a "translation-first" approach to process text in various languages.

---

#### **Core Components**

The system operates through a two-stage architectural pipeline:

1.  **Translation Engine (MarianMT):**
    * Uses the **Helsinki-NLP** (MarianMT) models to standardize input.
    * Specific models like `opus-mt-fr-en` (French to English) and `opus-mt-es-en` (Spanish to English) are used to convert non-English text into English.
    * This allows the system to support multiple languages without needing a specific sentiment model for each one.

2.  **Sentiment Classifier (DistilBERT):**
    * Uses the `distilbert-base-uncased-finetuned-sst-2-english` model via the Hugging Face `pipeline` API.
    * **DistilBERT** is a lighter, faster version of BERT that retains roughly 97% of its performance, making it ideal for efficient sentiment detection (Positive/Negative).

---

#### **Key Highlights**

* **Efficiency:** By using **pre-trained models**, the project avoids the heavy computational costs and large dataset requirements of model training.
* **Modular Design:** The translation and analysis steps are decoupled, meaning you can easily add more languages by simply loading additional MarianMT tokenizers and models.
* **Accuracy:** Using a model fine-tuned on the **SST-2** (Stanford Sentiment Treebank) dataset ensures high-quality sentiment predictions for the translated English text.

> **Note:** This approach is particularly effective because it taps into the vast amount of English-language training data available for sentiment analysis, bridging the gap for other languages through high-fidelity translation.

---


### Face Generation
The goal of this project is to generate face images using Generative Adversarial Network (GAN) based on the given 32600 (64x64 RGB) images.

---

#### 1. Core Architectures & Methodology

The project utilizes two distinct approaches to handle the adversarial training process:

* **DCGAN(Deep Convolutional GAN):** The baseline. It uses standard convolutional layers and the Binary Cross Entropy (BCE) loss (more accuratly BCEWithLogitsLoss for better computational stability). While effective, it is notoriously prone to "mode collapse" and instability.
* **WGAN-GP(Wasserstein GAN with Gradient Penalty):** A more robust alternative that replaces the traditional "Discriminator" with a "Critic." It uses the Earth Mover’s distance to measure the gap between distributions, using a **Gradient Penalty** to enforce 1-Lipschitz continuity, which prevents the exploding/vanishing gradients common in GANs.

---

#### 2. Advanced Stabilization Techniques
Beyond the basic models, we incorporated other sophisticated "tricks" to push performance:

* **TTUR (Two-Time-Scale Update Rule):** provide the Discriminator and Generator with different learning rates (faster for discriminator). This ensures the Discriminator stays "trained" enough to provide useful gradients to the Generator without overpowering it.
* **Instance Noise:** By adding Gaussian noise to both real and fake images before feeding them to the Discriminator, we soften the decision boundary. This prevents the Discriminator from becoming too perfect too quickly, which often halts Generator learning. (Note that noise only added during first 60% of training, and removed during last 40%)
* **EMA (Exponential Moving Average):** Instead of using the Generator weights from the very last iteration, we used a weighted average of weights over time. This results in much smoother, less "jittery" facial features in the final output.
* **Asymmetric Training (Heuristic Update Scheduling)** : we used $n_{critic}$ (2 for DCGAN and 5 for WGAN-GP) as number of iterations the discriminator/critic is trained for every one iteration of the generator. Logically, If the discriminator is weak, the generator receives "garbage" feedback and learns nothing. If the discriminator is near-optimal, the generator receives a clear signal on exactly how to improve

---

#### 3. Evaluation Metrics

* **FID (Fréchet Inception Distance):** This is your primary quantitative metric. It measures the distance between the feature vectors of real images and fake images. **A lower score** means the synthetic faces are statistically closer to the real dataset.
* **t-SNE (t-Distributed Stochastic Neighbor Embedding):** This is your qualitative check. By projecting high-dimensional image data into 2D space, we can see if the generated images "cluster" in the same areas as real images, or if they are stuck in a narrow "mode."
---

#### 4. Analysis of Results

##### The "Instance Noise" Advantage
Comparing **DCGAN_E50_N1** (FID 25.29) vs. **DCGAN_E50_N0** (FID 31.85) shows that Instance Noise significantly improved the model's ability to generalize. It lowered the FID by over 6 points, proving it helped stabilize the training manifold.

##### Diminishing Returns on Training
Interestingly, doubling the epochs from 50 to 100 (**DCGAN_E100_N1**) actually caused a slight *regression* in FID (26.06 vs 25.29). This suggests the model may have begun to overfit or experienced slight "oscillation" in the later stages of training.
However with 100 epoch, t-SNE seems better in term of fake cluster is shifted a little more into center of real cluster!

##### The WGAN-GP Paradox
The **WGAN-GP** performed significantly worse (FID 47.13) than the standard DCGAN. While WGAN-GP is theoretically more stable, it often requires much longer training times or specific hyperparameter tuning (like a higher $n_{critic}$ ratio) to surpass a well-tuned DCGAN on smaller 64x64 datasets.

---

**Summary Table of Results**

| Legend | Model | Epochs | Instance Noise | FID (Lower is Better) |
| :--- | :--- | :--- | :--- | :--- |
| DCGAN_E50_N1 | **DCGAN** | **50** | **Yes** | **25.29 (Best FID)** |
| DCGAN_E50_N0 | DCGAN | 50 | No | 31.85 |
| DCGAN_E100_N1 | DCGAN | 100 | Yes | **26.06 (better t-SNE)** |
| WGAN-GP_E100_N1 | WGAN-GP | 100 | Yes | 47.13 |


---

__Sample generated faces__

![png](./z0504/demo_files/demo_5_0.png)




__Sample Training Loss__

![png](./z0504/demo_files/demo_6_0.png)


__Sample T-SNE plot__

![png](./z0504/demo_files/demo_7_0.png)


## Agentic AI Engineer with LangChain and LangGraph
__Course Skills__<br>
- __LangChain Agentic AI Fundamentals__: Agentic Workflows | Implementing LLM Structured Outputs | AI Agents | Implementing State Management for AI Agents | Agent Tool Use | Implementing Agentic  Workflows | AI Agents | LLM Structured Outputs | LangChain Expression Language | Implementing Agent Tool Use | Agent Memory Design | Basic LangChain | State Management for AI Agents | Implementing Agent Memory
- __Building AI Agents with LangGraph__: Implementing Human-in-the-Loop Agents | Implementing Single-agent RAG | Single-Agent Retrieval Augmented Generation | Implementing API Integration for Agents | Implementing AI Agent Evaluation | Implementing Agent Observability | API Integration for Agents | AI Agent Observability | Implementing Database Interaction for AI Agents | Graphql | Evaluating AI Agents | Database Interaction for AI Agents
- __Advanced Agentic AI Techniques__: Multi-Agent Systems | Multi-Agent Implementation | Implementing Multi-Agent Orchestration | Multi-Agent Architecture in Python | Long-term Memory Management for AI Agents | Implementing Multi-Agent Architectures | Multi-Agent Agent Orchestration Concepts | Implementing Agent Orchestration | Multi-Agent Routing Concepts | Multi-Agent System
Design | Implementing Multi-Agent Routing | Applying Multi-Agent Architecture Design | Creating Multi-Agent System Designs | Implementing Long-term Memory Management for AI Agents | Multi-Agent State Management Concepts

### Report-Building Agent
### Project Summary: Multi-Agent AI Document Assistant

Built a sophisticated, context-aware document processing system using **LangChain** and **LangGraph** to automate complex data extraction and analysis from financial and healthcare documents.

#### Key Deliverables & Architecture

The system utilizes a **multi-agent architecture** orchestrated by LangGraph to dynamically route user requests based on intent classification. It features three specialized agents:

* **Q&A Agent:** Retrieves document context and answers specific queries with precise source citations.
* **Summarization Agent:** Extracts key insights and generates comprehensive summaries of lengthy files.
* **Calculation Agent:** Extracts numerical data from documents to perform complex mathematical operations.

#### Core Capabilities

* **Intelligent Intent Routing:** Automatically classifies user requests to deploy the optimal specialized agent.
* **State Management:** Maintains seamless conversational context across multi-turn interactions for a natural user experience.
* **NO RAG:** tested on limited structured documents, using python script for search and retrieval

__Agentic Gragh__

![png](./z0601/demo_files/demo_3_0.png)

### Energy Advisor
### Project Summary: EcoHome Energy Advisor

Designed and built EcoHome Energy Advisor, an AI-powered smart-home energy optimization agent engineered to help homeowners reduce their utility bills and carbon footprint through intelligent, data-driven recommendations.
### Key Features & Capabilities
The intelligent agent orchestrates data from multiple sources to deliver real-time, actionable insights for solar panels, electric vehicles (EVs), HVAC systems, and smart appliances:
- Multi-Source Data Integration: Synthesizes weather forecasts (to predict solar generation) and dynamic time-of-use (TOU) utility pricing.
- Retrieval-Augmented Generation (RAG): Connects to an energy-saving knowledge base to deliver context-aware tips and industry best practices.
- Historical Analysis & Forecasting: Analyzes past household energy usage patterns to personalize optimization schedules.
- Cost & ROI Calculations: Executes precise mathematical estimations to provide users with clear savings projections and payback periods.

### System Performance & Evaluation
The agent was rigorously evaluated and optimized against key performance metrics:
- Mathematical Accuracy: Ensuring error-free financial and energy calculations.
- Actionable Completeness: Delivering highly relevant, comprehensive advice explaining why and when to shift device usage.
- Precise Tool Orchestration: Demonstrating seamless tool selection between weather APIs, database querying, and RAG pipelines.

![png](./z0602/demo_files/demo_4_0.png)

![png](./z0602/demo_files/demo_5_0.png)

![png](./z0602/demo_files/demo_6_0.png)

![png](./z0602/demo_files/demo_7_0.png)

![png](./z0602/demo_files/demo_8_0.png)

### Building Agents Autonomous Knowledge Agent
Built an intelligent, tiered customer support system (for a cultural experience platform) that manages user queries via a multi-agent workflow. The system integrates external databases, a local vector store, SQLite-based long-term/short-term memory, custom logging, and robust unit testing.

### **Project Architecture Summary**

* **Database & Knowledge Base:** Integrated SQL databases with a Chroma Vector DB. Embedded 29 highly focused support articles using `text-embedding-3-small`. Kept articles as **single vectors** to maintain full semantic integrity.
* **Tiered Multi-Agent Workflow:**
* **Classifier:** Determines urgency, sentiment, and routes the ticket.
* **L1 (RAG):** Addresses FAQs using the Vector DB.
* **L2 (Diagnostic):** KB + Read-Only DB access for account/booking lookups.
* **L3 (Transactional):** KB + Read/Write DB access to execute modifications and cancellations.
* **Supervisor:** Validates responses, provides feedback, or triggers **Human Escalation**.
* **Logging & Testing:** Features a machine-readable JSONL logger with log-rotation. Includes 44 `pytest` unit tests, safely isolating real-LLM integration tests behind a `--run-llm` flag.
### Memory Configuration
* **Short-Term Memory (STM):** Implemented via LangGraph's `SqliteSaver` checkpointer. It stores graph states directly in a local SQLite file to allow for thread-by-thread offline analysis and token usage statistics.
* **Long-Term Memory (LTM):** Persists raw interaction histories (user queries, sentiment, and agent responses) in a lightweight SQLite table. On new runs, it pulls the **3 most recent interactions** as raw context, completely bypassing secondary LLM summarization to optimize API costs.

![png](./z0603/demo_files/demo_4_0.png)

![png](./z0603/demo_files/demo_5_0.png)

![png](./z0603/demo_files/demo_6_0.png)

![png](./z0603/demo_files/demo_7_0.png)


### PriceScout: Agentic Analyst
Develop an Anthropic-powered chatbot that automatically researches and compares the cost of serving various LLMs by scraping major inference-serving pricing pages (e.g. Cloudrift, DeepInfra, Fireworks AI, and Groq)


#### Core Technologies

* **AI Orchestration:** Anthropic LLM (Chatbot)
* **Integration Framework:** **Model Context Protocol (MCP)** Server to act as the bridge between the LLM and our local system.
* **Web Scraping:** **Firecrawl API** (called by the MCP server to extract clean markdown/structured data from pricing tables).
* **Data Persistence:** **SQLite Database** to store the scraped pricing records for structured query analysis.


#### System Architecture & Workflow

1. **Request:** The user asks the LLM chatbot about pricing details (e.g., *"Which provider is cheapest for Llama 3?"*).
2. **Execution (MCP):** The LLM calls the custom **MCP Server** tools to scrape the target websites.
3. **Scraping (Firecrawl):** The MCP server leverages the **Firecrawl API** to crawl the target URLs and bypass basic scraping blocks.
4. **Storage:** The scraped pricing data is parsed and stored in a **SQLite database** for historical reference and structured query retrieval.
5. **Response:** The LLM retrieves the stored data from SQLite and provides a clear cost-comparison analysis to the user.


---


## Data Engineer wirh AWS
__Course Skills__<br>
- __Data Modeling__: Cassandradb | PostgreSQL | Database normalization | Denormalized data schemas | Data modeling basics | Database fundamentals | Star schemas
- __Cloud Data Warehouses__: Data extraction | Infrastructure as code | Olap cubes | Table design | Cloud computing fluency | ETL | Database fundamentals | Data warehouse architecture | AWS storage services | Table partitioning | Online transaction processing | AWS data warehouse | Redshift | Amazon s3
- __Spark and Data Lakes__:
AWS data lakes | ELT | Big data fluency | Data wrangling | Amazon s3 | Amazon Athena | Data Lakehouse Architecture | Data transformation | Apache Spark | Data format fundamentals | AWS glue | Data lakes
- __Automate Data Pipelines__: Data pipeline dags | Data pipeline partitioning | Amazon s3 | Data pipeline maintenance | Redshift | Data pipeline creation | Apache Airflow | Data lineage

### Data Modeling with Cassandra

#### Project Overview: Query-Driven Cassandra Modeling

This project implements an ETL and data-modeling pipeline designed to process raw music app event logs and load them into **Apache Cassandra**.

Because Cassandra is a NoSQL database that does not support relational joins, the schema design is strictly **query-driven**—adhering to the "one table per query" methodology. To maximize read performance and ensure sub-millisecond latency, distinct tables were engineered for each specific query pattern by strategically structuring **Partition Keys** (to distribute data across the cluster) and **Clustering Keys** (to control on-disk sorting).



### Cloud Data Warehouses
#### Project Summary: Sparkify AWS Redshift Data Warehouse

This project successfully transitions Sparkify’s music streaming data from siloed, unstructured JSON logs stored in **Amazon S3** into a centralized, high-performance cloud data warehouse on **Amazon Redshift**. By converting raw user behavior and song metadata into a structured SQL database, the project eliminates Sparkify's analytical bottlenecks—enabling sub-second query speeds and democratic data access for business intelligence and strategic decision-making.


#### Technical Architecture & Design

##### 1. Database Schema

We implemented an **optimized Star Schema** designed to streamline analytical queries and maximize Redshift’s columnar storage performance:

* **Fact Table (`songplays`):** Records individual user song plays, acting as the central hub of business metrics.
* **Dimension Tables (`users`, `songs`, `artists`, `time`):** Store demographic, catalog, and granular temporal data.
* **Performance Enhancements:** Utilized `DISTSTYLE ALL` to broadcast small dimension tables across all compute nodes (eliminating network shuffle overhead) and configured target `SORTKEY` parameters to physically order disk data for rapid time-series queries.

##### 2. ETL Pipeline Strategy

The ETL pipeline features a secure, high-efficiency two-stage architecture:

1. **Extraction (S3 $\rightarrow$ Staging):** Uses the massively parallelized AWS **`COPY` command** to bulk-load raw S3 JSON logs into flat staging tables (`staging_events` and `staging_songs`).
2. **Transformation & Loading (Staging $\rightarrow$ Star Schema):** Cleanses data, handles duplicates (`DISTINCT`), converts raw millisecond epochs into standard SQL timestamps, and filters out non-music events (retaining only `page = 'NextSong'`) directly inside Redshift.



### STEDI Human Balance Analytics
#### 🎯 Executive Summary

The **STEDI Human Balance Analytics** project establishes a robust **Data Lakehouse** on AWS to process, clean, and prepare IoT sensor data for machine learning. By combining physical step trainer data with mobile accelerometer metrics, the platform builds a privacy-compliant dataset designed to train an AI balance-tracking model.

---

#### 🏗️ Core Architecture (The Three-Tier Pipeline)

The project processes data through a classic **Medallion (Three-Zone) Architecture** built on **Amazon S3** and orchestrated by **AWS Glue**:

* **Landing Zone:** Stores raw, unmodified JSON logs from the IoT step trainer and mobile app, alongside customer profile metadata.
* **Trusted Zone:** Uses PySpark jobs to filter out data from users who have *not* consented to research, ensuring strict privacy compliance.
* **Curated Zone:** Joins the trusted step trainer and accelerometer datasets together on matching timestamps, producing highly optimized, analytical data ready for machine learning.

---

#### 🛠️ Technology Stack

* **Data Lake Platform:** Amazon S3
* **ETL & Processing:** AWS Glue Studio (PySpark / Spark SQL)
* **Querying & Validation:** Amazon Athena & AWS Glue Data Catalog

---

#### 🔄 Execution Workflow

Data is processed sequentially through five specialized Glue ETL jobs to transition it from raw ingestion to the final analytical product:

```mermaid
graph LR
    L[Landing Zone] -->|Glue Job: Consent Filter| T[Trusted Zone]
    T -->|Glue Job: Time-Sync Joins| C[Curated Zone]

```

1. **Filter & Ingest:** Consented customer and accelerometer data are pushed to **Trusted**.
2. **Verify & Align:** Step trainer data is aligned with trusted customer profiles.
3. **Synthesize:** Time-series logs from both devices are joined to output the final **Curated** datasets for ML training.




### Data Pipelines with Airflow
#### 🎯 Sparkify Data Pipelines with Apache Airflow Overview

The Sparkify Data Pipelines project successfully automates and orchestrates an hourly ETL pipeline using Apache Airflow. The workflow ingests raw music streaming log and song data from AWS S3, stages it in AWS Redshift, transforms it into a dimensional star schema (optimized for analytics), and validates the results with rigorous data quality checks.
#### 🏗️ Architecture & Component Design
The project is built around modular, reusable components split into DAGs, custom operators, and helpers:
- __Orchestration (DAGs)__:
    - drop_create_tables_dag.py: Initializes the Redshift database schema.
    - final_project.py: Manages the main hourly production pipeline.
- __Custom Operators (Plugins)__:
    - StageToRedshiftOperator: Bulk copies raw JSON data from S3 to Redshift staging tables.
    - LoadFactOperator & LoadDimensionOperator: Executes dimensional transformations using SQL helper scripts.
    - DataQualityOperator: Performs post-load data validation to catch issues before production use.

#### 🚦 Testing & Deployment Phases
To prove pipeline resilience, the workflow was validated across two critical testing environments:
- __Historical Backfill Mode (Daily)__:
   - Stress-tested the system historically across a full month of data (November 2018) using a daily interval.
- __Production Live Mode (Hourly)__:
    - Configured for standard operations running on an hourly schedule with catchup=False.
    - Successfully processed mock real-time 2026 S3 log ingestion over a sequential multi-hour validation window.



![png](./z0704/demo_files/demo_4_0.png)


## Data Analyst
__Course Skills__<br>
- __Introduction to Data Analysis with Pandas and NumPy__: Pandas | Basic data visualizations | Exploratory data analysis | Jupyter notebooks | Data storytelling | Data analysis
process | NumPy | Data manipulation
- __Advanced Data Wrangling__: Data cleaning | Data storage | Data Tidiness Assessment | Data gathering | Data wrangling | Pandas | Data quality assessment | File i/o
- __Data Visualization with Matplotlib and Seaborn__: Latent variables | Data fluency | Exploratory data analysis | Professional presentations | Data limitations and biases |
Data storytelling | Jupyter notebooks | Quantitative data visualization | Data visualization design


### Investigate a Dataset
#### Investigating the TMDb Movie Dataset Overview

This project explores an altered version of The Movie Database (TMDb) dataset containing approximately 10,866 movies spanning several decades (1960–2015). The analysis utilizes Python,Pandas, NumPy, Matplotlib, and Seaborn to process, clean, and analyze key drivers behind film popularity, financial returns, and structural changes over time.

#### 1. Data Wrangling & Cleaning

Before diving into Exploratory Data Analysis (EDA), extensive cleaning was performed to ensure statistical integrity: Feature Dropping, Inflation Normalization, Handling Implicit Nulls, Outlier & Boundary Management, Runtime Bounds, Duplicate Elimination

#### 2. Key Insights from Exploratory Data Analysis (EDA)
Ansering 5 selected questions
- Q1: Genre Trends & Popularity Cycles
- Q2. Properties of High-Revenue Movies
- Q3. Creator Financial Efficiency (ROI)
- Q4. Movie Runtime & Popularity Dynamics
- Q5: Lucrative Release Windows

### Real World Data Wrangling with Python
### 1. Project Overview & Objective

This project focuses on the foundational steps of the data science lifecycle: **gathering, assessing, and cleaning/preparing** real-world movie datasets for analysis.

The core objective is to combine and clean **The Movie Dataset (Kaggle)** and the **Netflix Movie Titles Dataset** to compare movies available on Netflix against those that are not. By analyzing variables such as budget, revenue, and popularity, the final analysis aims to uncover whether Netflix's library leans toward high-budget blockbusters or niche, critically acclaimed films.

---

### 2. Data Gathering

Two distinct datasets were acquired using different ingestion methods:

- Dataset 1: Kaggle Movies Metadata (Programmatically downloaded using the `KaggleApi`)
- Dataset 2: Netflix Movie Titles (Manually downloaded)

### 3. Data Assessment & Identified Quality Issues

An initial visual and programmatic profile of the Kaggle dataset revealed significant structural and quality issues that must be resolved before analysis:
- Shifted/Malformed Rows
- Zeros Masking Nulls on numerical data
- Missing Structural Fields (high volume)
- Incorrect data-type (e.g string instead of  numerical  or timestamp)
- Duplicate rows
- Outliers

### 4. Proposed Data Cleaning Action Plan

To prepare this data for a reliable comparative analysis, the following cleaning pipeline is recommended:

1. **Drop Corrupted Rows:**
2. **Handle Types & Formats:**
3. **Convert Masked Zeros:** Replace `0` with `NaN` so they do not skew statistical metrics (like average budget or median revenue).
4. **Deduplicate:** Remove duplicate records.
5. **Filter Content Types:** Filter out extreme runtime outliers.

Finally remove unnecessary variables and combine datasets to answer research question

---

### Communicate Data Findings
The project investigates **when** and **where** bike-sharing demand peaks in the San Francisco Bay Area. It is divided into two phases:

1. **Exploratory Analysis:** Cleaning the data, engineering spatial/temporal features, and diving deep into variables using univariate, bivariate, and multivariate visualizations.
2. **Explanatory Presentation:** Distilling those findings into a polished slide-deck format to provide actionable, data-driven recommendations for network optimization.

---

### Data Wrangling & Engineering

The raw dataset contained **$183{,}412$ records** with $16$ features. To focus strictly on spatiotemporal behavior, the following cleaning steps were executed:

* **Demographic & Irrelevant Column Removal:** Dropped `member_birth_year`, `member_gender`, `bike_id`, `user_type`, and `bike_share_for_all_trip`.
* **Handling Missing Data:** Removed $197$ rows ($0.11\%$) with missing station IDs that could not be mapped to coordinates.
* **Feature Engineering:** * Extracted `start_hour` and `day_of_week` from timestamps.
* Converted trip lengths from seconds to minutes (`duration_min`).
* Calculated straight-line displacement using the **Haversine formula** (`distance`).


* **Outlier Mitigation:** Dropped invalid duration outliers $> 120$ minutes (retaining $99.61\%$ of the data) and removed a single $70\text{ km}$ distance anomaly.
* **Geographical Clustering:** Identified that stations naturally cluster into **three distinct geographic zones** (Clusters A, B, and C), with virtually zero inter-cluster trips ($0.0038\%$).

---

### Key Findings

### 1. Temporal Patterns: The Commuter Effect

* **Daily Peaks:** Bike usage shows a classic **bimodal (two-peaked) distribution** on weekdays, peaking sharply during rush hours at **$8\text{ : }00\text{ AM}$** and **$5\text{ : }00\text{ PM}$**.
* **Weekly Trends:** Demand drops drastically on weekends.
* **User Behavior:** Weekday trips are shorter and highly predictable (lower variance), representing rigid work commutes. Weekend trips have significantly higher durations and variances, reflecting leisurely, recreational use.

### 2. Spatial Patterns & Route Symmetry

* The top routes are highly bidirectional and symmetric. For example, the top corridor (**19th Street BART Station $\leftrightarrow$ Grand Ave at Perkins St**) splits almost evenly: $52\%$ of trips run in one direction, and $48\%$ run in the reverse direction.

### 3. The Resource Imbalance (Cluster Analysis)

The core finding of this project lies in the massive disparity in how bike resources are utilized across the three geographic clusters:

| Cluster | Station Share (%) | Trip Share (%) | Resource Utilization Status |
| --- | --- | --- | --- |
| **Cluster A** | $47.42\%$ | $72.95\%$ | **Exceptionally High:** Heavy demand, potential capacity shortages, and immediate rebalancing needs. |
| **Cluster C** | $38.60\%$ | $22.64\%$ | **Moderate to Low:** Stable but underperforming relative to its physical footprint. |
| **Cluster B** | $13.98\%$ | $4.41\%$ | **Severely Low:** Highly underutilized. Stations may be poorly placed, highly seasonal, or limited to minor local trips. |

---

### Explanatory Conclusion & Business Recommendations

The stark mismatch between station availability and actual trip demand suggests the bike-sharing network is highly inefficient in its current layout.

> **Actionable Recommendation:** To maximize network efficiency, operational costs, and rider satisfaction, the system operators should **reallocate resources**—either by downsizing physical stations in the underperforming **Cluster B** to expand capacity in the heavily strained, high-demand **Cluster A**, or by repositioning Cluster B's stations to higher-traffic commuter corridors.


---

## Statistics for Data Analysis
__Course Skills__<br>
- __Descriptive Statistics__: Basic descriptive statistics | Outlier analysis
- __Probability__: Conditional probability | Bayes' theorem | Probability distribution | Basic probability
- __Hypothesis Testing__: Normal distribution | A/B testing | Experiment design | Statistical sampling | Pandas | Inferential statistics | Interpreting test results
- __Linear and Logistic Regression__: Statistical modeling fundamentals | Logistic regression | Linear regression | Linear functions

### Describe Health and Sleep Quality Data
### Project Overview

The primary goal of this project was to perform a comprehensive descriptive analysis on a dataset tracking health and sleep quality metrics. By calculating fundamental statistical measures and visualizing key variables, the project transformed raw data into an organized, easily digestible slide deck presentation designed to inform stakeholders about general wellness trends.

1. Data Classification & Variable Identification
2. Computing Measures of Center and Spread
   - **Mean**, **Median**, and **Mode*
   -  **Standard Deviation**, **Variance**, and the **Interquartile Range (IQR)**
4. Distribution & Outlier Detection (Heart Rates)


![png](./z0804/demo_files/demo_4_0.png)


### Calculate Basketball Scoring Probabilities

### Steph Curry Basketball Scoring Probabilities
This project applies fundamental probability concepts to analyze the shooting performance of NBA player Stephen Curry. Using historical shooting dataset statistics, the project models and evaluates scoring patterns under uncertainty.

The analysis was delivered as a professional slide deck, calculating exact probabilities using **Binomial Distribution**, **Conditional Probability**, and **Bayes' Rule** to assess Curry's shooting consistency, streakiness, and game-time decision-making.

1. Binomial Distribution Modeling
2. Conditional Probability Analysis
3. Bayes’ Rule Application

### Analyze A/B Test Results

### 1. Project Overview

This project focused on analyzing the results of an A/B test run by an e-commerce website. The primary objective was to determine whether a newly developed web page (treatment group) successfully increases the user conversion rate (the rate at which users decide to pay for the company’s product) compared to the old web page (control group).

In addition to evaluating the primary page performance, the analysis explored the potential impact of confounding variables, specifically assessing whether the user's country of residence significantly influenced conversion behaviors.

---

### 2. Key Statistical Findings

The experiment yielded highly decisive statistical metrics, summarized in the table below:

| Metric | Control Group (Old Page) | Treatment Group (New Page) | Difference (Delta) |
| --- | --- | --- | --- |
| **Conversion Rate** | 10.53% | 15.53% | **+5.01%** |
| **P-value** | — | — | **0.00%** (< 0.05) |
| **Statistical Significance** | — | — | **Highly Significant** |


### Model Salary Data with Linear Regression

### 1. Project Overview & Scenario
The objective of this project was to construct a robust multiple linear regression model to investigate, quantify, and interpret how various employee profile characteristics (Age, Gender, Education Level, Job Title, and Years of Experience) relate to salaries.

### 2. Part I: Descriptive Statistics & Data Preparation

To ensure high code quality and statistical accuracy, a rigorous data cleaning and exploratory phase was conducted.

### Key Data Interventions

* **Missing Values:** Detected 12 missing values. Dropped 2 completely empty rows, leaving a clean dataset of 373 records.
* **Duplicate Rows:** Retained 49 identical duplicate profiles, as matching demographic combinations (Age, Education, Experience, Salary) are statistically expected and do not indicate data corruption.
* **Data Correction:** Identified an anomalous minimum salary entry of `$350`. Cross-referencing against matching profiles corrected this value to $35,000.
* **Multicollinearity Mitigation:** Explored correlations and found a strong positive relationship between Age and Years of Experience (YoE). To prevent multicollinearity, **Age was dropped**, and **Years of Experience** was selected as the core numerical predictor.

### Target Variable Distribution (Salary)

* **Summary Metrics:** Mean = $`100,670.24` | Median = `$95,000.00`.
* **Skewness:** `$0.416$` (moderately right-skewed).
* **Characteristics:** The distribution shows peaks around `$50K`, `$100K`, and `$150K`, reflecting distinct job tiers.

---

### 3. Part II: Bivariate Exploratory Regression Analysis

Before building the full model, we ran isolated Ordinary Least Squares (OLS) regressions to test individual relationships:

| Feature Tested | Baseline | Key Insight | Statistical Significance ($\alpha = 0.05$) | $R^2$ Variance Explained |
| --- | --- | --- | --- | --- |
| **Gender** | Male | Males averaged `$7,035` more than females. | **Not Significant** ($p = 0.158$) | $0.5\%$ |
| **Education** | Bachelor's | Master's graduates earned +`$54,890`; PhDs earned `+$82,930`. | **Highly Significant** ($p = 0.000$) | $46.3\%$ |
| **Years of Experience** | Continuous | Salary increases by `$6,826` for every year of experience. | **Highly Significant** ($p = 0.000$) | $86.7\%$ |

---

### 4. Part III: Final Model Development & Feature Selection

We engineered boolean flags for common job title keywords (`Director`, `Junior`, `Senior`, `Manager`, `Analyst`, `Engineer`) and dummy-encoded categorical variables.

### Feature Pruning

An initial full-feature model revealed that three variables had no statistically significant impact on predicting salary ($p > 0.05$): `is_junior`, `is_analyst`, and `is_engineer`.

Removing these three features yielded a streamlined, highly predictive **Final OLS Model ($R^2 = 0.916$, Adjusted $R^2 = 0.914$)**. After applying final regression, several case-study including confidence interval performed.
### Residual Analysis & Diagnostics

* **Successes:** The model explains **`91.6%`** of salary variance. **`88.74%`** of residual errors fall within a $\pm \$20,000$ band, indicating robust predictive performance for average salaries.
* **Limitations:** The error standard deviation is somewhat high ($\sigma \approx \$14K$), and the model produces some extreme outlier residuals (up to `$80K`) at upper-tier salary levels. This occurs because executive and high-end tech compensation scales non-linearly.
* **Recommended Future Work:** 1. Apply a log-transformation ($\log(y)$) to the target variable `Salary` to stabilize high-end variance.
2. Segment data into standard and executive brackets, utilizing separate linear models or a non-linear machine learning approach (e.g., Random Forests) for high-salary ranges.


![png](./z0807/demo_files/demo_4_0.png)


![png](./z0807/demo_files/demo_5_0.png)


![png](./z0807/demo_files/demo_6_0.png)


![png](./z0807/demo_files/demo_7_0.png)


![png](./z0807/demo_files/demo_8_0.png)



## Ethics in AI for AI Masters Program
__Course Skills__<br>
Accessible user experience design, Ethical AI, AI Governance Fundamentals, Model bias analysis, Explainable AI, AI Fairness, AI Transparency, Model bias mitigation, Ethical AI Awareness

### AI Ethics for Personalized Budget Prediction
The goal of this project is to check AI fairness, and mitigate possible bias. Initially a company offers personalization, with an application that using features such as gender, age, and education level, to predict users' interests and the right type of recommendations. The creators of the app, would like to identify if users with bachelor's (B.Sc.) and master's (M.Sc.) degrees are a privileged group in terms of budget. In other words, do users with higher education credentials beyond high school (HS) have a budget >= $300 compared to users of the app who graduated from high school?

The following steps performed to find the bias, and mitigate the bias:
1. clean the data, and only keep relevant features: age, gender, education level (HS/B.Sc./M.Sc.), and recommended activity, and the budget as the target
2. use binning to convert budget into two categories (<300 and >=300), and age which is right-skewed and has outliers in his distribution into 4 bins (8-24, 25-44, 45-65, 66-92).
3. With all features being categorical, we use one-hot encoding on all of them
4. Use GNB and Linear Regression to predict the budget, and find a threshold by optimizing balanced accuracy to classify the prediction into (<300 and >=300)
5. use `ClassificationMetric` from `aif360.metrics` to find fairness/bias metrics SPD,DI,AOD,EDO, and TI

| Metric | Complete Bias (Against Unprivileged) | Acceptable Fair Range | Perfect Fairness (Unbiased) | Complete Bias (Favoring Unprivileged) |
| --- | --- | --- | --- | --- |
| **Statistical Parity Difference (SPD)** | `-1.0` | `-0.10` to `+0.10` | **`0.0`** | `+1.0` |
| **Disparate Impact (DI)** | `0.0` | `0.80` to `1.25` | **`1.0`** | `> 1.25` |
| **Average Odds Difference (AOD)** | `-1.0` | `-0.10` to `+0.10` | **`0.0`** | `+1.0` |
| **Equal Opportunity Difference (EOD)** | `-1.0` | `-0.10` to `+0.10` | **`0.0`** | `+1.0` |
| **Theil Index (TI)** | `N/A (Higher implies worse inequality)` | `0.0` to `0.05` (Contextual) | **`0.0`**  (Perfect Equality)| `N/A (Always ≥0)` |

6. Both models showed high accuracy but weak fairness metrics, and Linear model with a little edge on accuracy, and built-in feature importance selected for its interpretability for bias mitigation
7. We use `Reweighing` as bias mitigation on training data before using same Liner Regression, which results in improving two of the fairness metrics (ADO and EDO) while losing a little on accuracy. We also use permutation importance, and LIME to check the interpretability of the model
The results for mitigated model

![png](./z0901/demo_files/demo_4_0.png)


![png](./z0901/demo_files/demo_5_0.png)


![png](./z0901/demo_files/demo_6_0.png)


![png](./z0901/demo_files/demo_7_0.png)


![png](./z0901/demo_files/demo_8_0.png)


![png](./z0901/demo_files/demo_9_0.png)


![png](./z0901/demo_files/demo_10_0.png)


![png](./z0901/demo_files/demo_11_0.png)

