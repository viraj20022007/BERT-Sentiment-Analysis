# 🤖 BERT-Based Sentiment Analysis

A Deep Learning project that uses **BERT (Bidirectional Encoder Representations from Transformers)** for sentiment classification using Python, PyTorch and Hugging Face Transformers.

## 🚀 Project Overview

This project implements a BERT-based sentiment classification system using the pretrained `bert-base-uncased` model.

It processes text reviews, performs tokenization, fine-tunes BERT for binary classification and evaluates the model using a classification report.

## ✨ Features

- BERT-based sentiment classification
- Text preprocessing and tokenization
- Custom PyTorch Dataset implementation
- Training and validation data splitting
- Fine-tuning pretrained BERT
- GPU and CPU support
- Classification report evaluation
- Saving the trained model

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Pandas
- Scikit-learn

## 🧠 Model Architecture

This project uses the following model configuration:

| Parameter | Value |
|---|---|
| Pretrained Model | `bert-base-uncased` |
| Classification Model | `BertForSequenceClassification` |
| Number of Classes | 2 |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Training Epochs | 3 |
| Maximum Token Length | 256 |

*Note: These configuration values should match the actual implementation in the source code.*

## 📂 Project Structure

```text
BERT-Sentiment-Analysis/
│
├── data_loader.py
├── evaluate.py
├── imdb_dataset.py
├── main.py
├── model.py
├── train.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset

The project uses a CSV dataset named `Test.csv`.

The dataset must contain the following columns:

| Column | Description |
|---|---|
| `text` | Text review |
| `label` | Sentiment class label (0 or 1) |

**Note:** The dataset is not included in this repository because of its file size.

### Dataset Setup

1. Obtain the dataset from its original source.
2. Ensure that the CSV file contains the required `text` and `label` columns.
3. Place the CSV file in the root project directory.
4. Name the file `Test.csv`.

Expected structure:

```text
BERT-Sentiment-Analysis/
│
├── Test.csv
├── data_loader.py
├── evaluate.py
├── imdb_dataset.py
├── main.py
├── model.py
├── train.py
│
└── requirements.txt
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/viraj20022007/BERT-Sentiment-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd BERT-Sentiment-Analysis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `Test.csv` in the root project directory.

## ▶️ Running the Project

Run the main application:

```bash
python main.py
```

The application performs the following operations:

1. Loads the dataset.
2. Splits the data into training and validation sets.
3. Tokenizes the text using BERT.
4. Creates PyTorch datasets.
5. Loads the pretrained BERT model.
6. Fine-tunes the model.
7. Evaluates the model using a classification report.
8. Saves the trained model in the `sentiment_model/` directory.

## 💾 Trained Model

The trained model is saved locally in:

```text
sentiment_model/
```

The trained model weights are not included in this repository because of their large file size.

The pretrained BERT model is obtained through Hugging Face Transformers when the project is executed.

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding BERT architecture.
- Natural Language Processing (NLP).
- Transformer-based models.
- Text tokenization.
- PyTorch Dataset and DataLoader.
- Fine-tuning pretrained language models.
- Model training and evaluation.

## 👨‍💻 Author

**Viraj Kondhalkar**

Computer Science Student | Aspiring AI/ML Developer

- GitHub: [@viraj20022007](https://github.com/viraj20022007)

---

Developed as part of my Machine Learning Internship at **GenZ Educate Wing**.
