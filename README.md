# 🦅 CLIP Image Classifier: Connecting Text and Images

An implementation of contrastive vision-language representation learning for zero-shot and fine-grained classification, developed for **Cornell University CS 4670/5670: Computer Vision (Programming Assignment 4)**.

This repository demonstrates the power of OpenAI's **CLIP (Contrastive Language-Image Pre-training)** model, utilizing it for general and fine-grained object recognition on the **Imagenette** and **CUB-200-2011 (Birds)** datasets. We explore three classification paradigms: zero-shot classification with hand-crafted natural language prompts, learning class embeddings via optimized parameters (learnable prompt-tuning), and fine-tuning with a linear head on top of frozen vision features.

---

## 📂 Repository Structure

```directory
PA4_release/
├── mini_CUB/                          # Mini Caltech-UCSD Birds-200-2011 dataset
│   ├── train/                         # Train split (5 images per class)
│   └── test/                          # Test split (5 images per class)
├── visualizations/                    # Plots for analysis and comparisons (generated)
│   ├── overall_comparison.png         # Overall test accuracy comparison bar chart
│   ├── class_wise_comparison_all.png  # Detailed class-wise accuracy comparison
│   ├── text_confusion_matrix.png      # Confusion matrix for text prompts
│   ├── text_tsne.png                  # t-SNE representation of text prompt features
│   ├── learnable_tsne.png             # t-SNE representation of learnable embeddings
│   └── linear_tsne.png                # t-SNE representation of linear head features
├── utils.py                           # Helper dataset, training, evaluation & plotting scripts
├── p4_student_release.ipynb           # Main walkthrough Jupyter notebook
├── best_learnable_weights.pth         # Saved weights for the learnable embedding module
├── best_linear_weights.pth            # Saved weights for the linear fine-tuned classifier
├── README.md                          # Repository documentation (This file)
└── Copy of CS 4670_5670 P4 Writeup.pdf# Course writeup details and questions
```

---

## 🎯 Project Overview & Objectives

Traditional computer vision relies on supervised learning with fixed category labels. CLIP shifts this paradigm by learning visual concepts directly from natural language descriptions, allowing it to generalize across a wide range of visual tasks without explicit training on class labels. 

This project is structured into four main phases:

```mermaid
graph TD
    A[Phase 1: Zero-Shot Recognition] --> B[Phase 2: Hand-Crafted Prompt Tuning]
    B --> C[Phase 3: Learnable Text Embeddings]
    C --> D[Phase 4: Linear Classifier Fine-Tuning]
    D --> E[Comparison & Disagreement Analysis]
```

### 1. Zero-Shot Recognition
* **Mechanism:** Computes the cosine similarity between the image features (extracted by a frozen ViT-B/32 image encoder) and text embeddings of natural language descriptions of categories (extracted by the CLIP text encoder).
* **Target Datasets:**
  * **Imagenette:** A 10-class subset of ImageNet containing general categories (e.g., *French horn*, *garbage truck*, *parachute*).
  * **CUB 200 (Mini):** A fine-grained bird species dataset, presenting a much more challenging classification task.

### 2. Hand-Crafted Prompt Tuning
* **Concept:** Leverages prompt engineering to guide the pre-trained CLIP model. 
* **Methodology:** Rather than using basic class names, we design expressive text templates such as:
  * `"a photo of a {class_name}, a type of bird."`
  * `"a close-up photo of the fine-grained bird species {class_name}."`
* By capturing context specific to the domain, hand-crafted prompts significantly boost the fine-grained classification accuracy.

### 3. Learnable Text Embeddings (`CLIPWithLearnableEmbeddings`)
* **Concept:** Instead of relying on manual text prompt engineering, we freeze the CLIP image encoder and optimize a set of **learnable class embeddings** directly via backpropagation.
* **Architecture:**
  * The CLIP image encoder parameters are frozen (`requires_grad = False`).
  * Class embeddings are initialized as a learnable parameter tensor of size `(num_classes, embedding_dim)` where `embedding_dim = 512`.
  * Cosine similarity is computed between L2-normalized image features and L2-normalized learnable class embeddings to output similarity scores.
  * Optimized using **AdamW** and a **Cosine Annealing LR scheduler**.
  * Saves the best state dict to [best_learnable_weights.pth](file:///Users/Ganes/Documents/My%20Docs%20-%20Ganesh/Cornell/Semester%206/CS_4670/PA4_release/best_learnable_weights.pth).

### 4. Fine-Tuning CLIP with a Linear Classifier (`CLIPClassifierFineTuner`)
* **Concept:** Treats CLIP as a highly robust feature extractor and trains a linear classification head (`nn.Linear(embedding_dim, num_classes)`) on the frozen image features.
* **Architecture:**
  * Image features are extracted and normalized.
  * A single linear layer projects the 512-dimensional features to the 10 class logits.
  * Trained on the mini-CUB training split and evaluated on the test split.
  * Saves the best state dict to [best_linear_weights.pth](file:///Users/Ganes/Documents/My%20Docs%20-%20Ganesh/Cornell/Semester%206/CS_4670/PA4_release/best_linear_weights.pth).

---

## 📊 Dataset: `mini_CUB`

The `mini_CUB` dataset is a fine-grained, 10-class subset of the Caltech-UCSD Birds-200-2011 dataset. It contains the following bird species:

| Class ID | Folder Name | Common Name |
| :--- | :--- | :--- |
| **0** | `018.Spotted_Catbird` | Spotted Catbird |
| **1** | `075.Green_Jay` | Green Jay |
| **2** | `093.Clark_Nutcracker` | Clark's Nutcracker |
| **3** | `108.White_necked_Raven` | White-necked Raven |
| **4** | `109.American_Redstart` | American Redstart |
| **5** | `123.Henslow_Sparrow` | Henslow's Sparrow |
| **6** | `130.Tree_Sparrow` | Tree Sparrow |
| **7** | `141.Artic_Tern` | Arctic Tern |
| **8** | `162.Canada_Warbler` | Canada Warbler |
| **9** | `174.Palm_Warbler` | Palm Warbler |

> [!NOTE]
> Each species subdirectory in the dataset contains a balanced split of exactly **5 training images** and **5 test images**, highlighting the challenge of training modern classification models in a highly low-data regime (few-shot learning).

---

## 🛠️ Implementation Checklist

Below is the list of programming tasks defined in the assignment notebook:

- [ ] **TODO 1.1:** Classify Image (Zero-Shot Function)
  - Write code that takes an image and a list of text descriptions as input, and outputs the ID of the class that yields the highest similarity.
- [ ] **TODO 2.1:** Custom Prompt Tuning
  - Create a new set of customized natural language text prompts that yields the highest validation performance on bird classification.
- [ ] **TODO 3.1:** Init and Forward functions for `CLIPWithLearnableEmbeddings`
  - Freeze pre-trained CLIP weights.
  - Define `self.learnable_embeddings` as a `nn.Parameter` of size `(num_classes, 512)`.
  - Extract normalized image features and compute cosine similarity against normalized learnable embeddings.
- [ ] **TODO 3.2:** Training & Evaluation loops
  - Implement a training loop with classification loss (`nn.CrossEntropyLoss`), backpropagation, optimizer steps, and metric logging.
  - Implement an evaluation loop that computes test accuracy, predictions, true labels, and image features.
- [ ] **TODO 4.1:** Init and Forward functions for `CLIPClassifierFineTuner`
  - Freeze pre-trained CLIP weights.
  - Define a linear layer `self.fc` to map normalized image features to class logits.
  - Compute normalized image features and output class logits in the forward pass.

---

## 📉 Visualizations & Evaluation

The training pipeline generates comprehensive figures in the `./visualizations/` folder:

* **t-SNE Embeddings:** Compares how clustered the test set image representations are across the three methods.
* **Confusion Matrices:** Provides insight into species that are commonly misclassified due to visual similarity (e.g., Henslow's Sparrow vs. Tree Sparrow).
* **Overall Comparison:** A bar chart comparing final test accuracies across:
  1. *Natural Text Prompts*
  2. *Learnable Embeddings* (target performance: **>70%**)
  3. *Linear Classifier Fine-Tuning* (target performance: **>86%**)

---

## 💻 Setup and Usage

### Prerequisites
Ensure you have the required packages installed in your environment. You can install them using `pip`:

```bash
pip install torch torchvision ftfy regex tqdm matplotlib seaborn scikit-learn pillow
pip install git+https://github.com/openai/CLIP.git
```

### Running the Project
Open the Jupyter notebook and execute the cells sequentially:

```bash
jupyter notebook p4_student_release.ipynb
```

> [!TIP]
> Ensure a CUDA or MPS device is active (or Apple Silicon GPU) for accelerated training. The PyTorch code is configured to automatically fall back to CPU if no GPU is detected.

---

## 🧑‍🎓 Course Information
* **Institution:** Cornell University
* **Course:** CS 4670 / 5670 (Introduction to Computer Vision)
* **Semester:** Spring 2026
* **Instructor:** Prof. Noah Snavely / Course Staff
