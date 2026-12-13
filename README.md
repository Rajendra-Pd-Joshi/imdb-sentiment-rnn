# 🎬 IMDb Movie Review Sentiment Analysis (Simple RNN)

An end-to-end Natural Language Processing (NLP) web application that classifies movie reviews as **Positive** or **Negative** using a **Simple Recurrent Neural Network (Simple RNN)** built with TensorFlow/Keras and deployed on **Streamlit Community Cloud**.

🚀 **Live Demo:** [Launch Streamlit App](https://<your-streamlit-app-url>.streamlit.app)

---

## 📌 Project Overview
This project demonstrates a complete deep learning NLP workflow—from text preprocessing and word embeddings to model training and cloud deployment:

1. **Text Preprocessing & Encoding:** Raw movie reviews are lowercased, stripped of punctuation, mapped to integer indices using the IMDb `word_index` (top 10,000 words with a `+3` offset for Keras reserved tokens), and padded to a uniform length of 500 tokens.
2. **Model Architecture:**
   - **Embedding Layer:** Maps 10,000 vocabulary indices into 128-dimensional dense word vectors (`1,280,000` parameters).
   - **SimpleRNN Layer:** 128 recurrent units with `ReLU` activation to capture sequential context (`32,896` parameters).
   - **Output Layer:** Single `Dense` neuron with `Sigmoid` activation outputting a sentiment probability between `0` (Negative) and `1` (Positive).
3. **Training & Evaluation:** Trained on 25,000 IMDb reviews using the `Adam` optimizer, `binary_crossentropy` loss, and `EarlyStopping` monitoring `val_loss`, achieving **~75.5% test accuracy** on 25,000 unseen test reviews.
4. **Deployment:** Saved as `simple_rnn_imdb.h5` and integrated into an interactive Streamlit web interface.

---

## 📂 Repository Structure

```text
imdb-sentiment-rnn/
├── main.py                 # Streamlit web application & inference pipeline
├── simple_rnn_imdb.h5      # Pre-trained Keras Simple RNN model
├── requirements.txt        # Python dependencies for Streamlit Cloud
└── README.md               # Project documentation
```

---

## 🛠️ Tech Stack
- **Deep Learning:** TensorFlow, Keras (`Embedding`, `SimpleRNN`, `Dense`)
- **NLP Preprocessing:** Regex (`re`), Keras `sequence.pad_sequences`, IMDb `word_index`
- **Web Framework & Hosting:** Streamlit, Streamlit Community Cloud
- **Language:** Python 3

---

## 💻 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/imdb-sentiment-rnn.git
   cd imdb-sentiment-rnn
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run main.py
   ```

---

## 🔮 Future Improvements
- Upgrade the recurrent layer from `SimpleRNN` to **`LSTM` or `GRU`** to capture long-range dependencies and improve accuracy on sarcastic or mixed reviews.
- Add pre-loaded sample review buttons and prediction probability visualizations to the Streamlit interface.
