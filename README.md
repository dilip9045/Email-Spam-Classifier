# 📧 Email Spam Classifier

A deep learning-based Email Spam Classifier built using **TensorFlow GRU**, **Streamlit**, and **Natural Language Processing (NLP)**. This application classifies an email as **Spam** or **Ham (Not Spam)** with a confidence score through an interactive web interface.

---

## 🚀 Live Demo

🔗 Add your Streamlit deployment link here

Example:
https://your-app.streamlit.app/

---

## 📌 Features

- Detects Spam and Ham emails
- GRU (Gated Recurrent Unit) Deep Learning Model
- Text preprocessing using Keras Tokenizer
- Confidence Score for every prediction
- Interactive Streamlit UI
- Fast and lightweight deployment

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Pickle

---

## 📂 Project Structure

```
Email-Spam-Classifier/
│
├── app.py
├── EmailSpam.ipynb
├── gru_model.keras
├── tokenizer.pkl
├── config.pkl
├── label_mapping.pkl
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/dilip9045/Email-Spam-Classifier.git
cd Email-Spam-Classifier
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 🧠 Model Architecture

- Text Cleaning
- Tokenization
- Sequence Padding
- Embedding Layer
- GRU Layer
- Dense Layer
- Sigmoid Activation

---

## 📊 Prediction Output

The application predicts:

- ✅ Ham (Not Spam)
- 🚨 Spam

It also displays the prediction confidence score.

---

## 📸 Screenshot

Add screenshots of your application here.

---

## 📈 Future Improvements

- Multi-language Email Classification
- Explainable AI (XAI)
- Attention Mechanism
- Transformer/BERT-based Model
- Email Attachment Analysis

---

## 👨‍💻 Author

**Dilip Thakur**

GitHub: https://github.com/dilip9045

LinkedIn: Add your LinkedIn profile here

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!
