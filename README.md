# M.Sc. in AI: Project-Portfolio (In Progtess)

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


