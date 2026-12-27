✦ NextWord — LSTM Next Word Prediction

An LSTM-powered Next Word Prediction application built using Python, TensorFlow, Keras and Streamlit.

This project uses a Long Short-Term Memory (LSTM) neural network to learn sequential patterns in text and predict the most probable next word based on the given input sequence.

🚀 Features

- Next-word prediction using LSTM.
- Top-K word predictions with probability scores.
- Iterative text generation.
- Interactive Streamlit interface.
- Custom tokenizer and sequence padding.
- Model architecture information.

🖥️ Application Screenshots

01. Home Page & Input

The interactive dashboard where users enter a sentence for next-word prediction.

"Home Page" (screenshots/01_homepage.png)

02. Prediction Results

Displays the top predicted words with their respective probability scores.

"Prediction Results" (screenshots/02_prediction_results.png)

03. Generated Continuation

Generates a text continuation by repeatedly predicting the next word.

"Generated Continuation" (screenshots/03_generated_continuation.png)

🧠 Model Architecture

The application follows this sequential learning pipeline:

Input Text → Tokenization → Padding → Embedding → LSTM → Dense → Softmax → Next Word

Model Information

Parameter| Value
Architecture| LSTM
Embedding Dimension| 50
LSTM Units| 128
Vocabulary Size| 8,978
Sequence Length| 745
Task| Next Word Prediction

🛠️ Technology Stack

- Python
- TensorFlow
- Keras
- NumPy
- Streamlit

📂 Project Structure

NextWord-Prediction-using-LSTM/
│
├── app.py
├── lstm_model.h5
├── tokenizer.pkl
├── max_len.pkl
│
├── notebooks/
│   └── LSTM_Training.ipynb
│
├── screenshots/
│   ├── 01_homepage.png
│   ├── 02_prediction_results.png
│   └── 03_generated_continuation.png
│
├── requirements.txt
├── .gitignore
└── README.md

⚙️ Installation & Usage

1. Clone the repository

git clone https://github.com/krishna-nayak56/NextWord-Prediction-using-LSTM.git

2. Navigate to the project

cd NextWord-Prediction-using-LSTM

3. Create a virtual environment

python -m venv .venv

4. Activate the environment (Windows)

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Run the application

streamlit run app.py

📚 Learning Outcomes

Through this project, I explored:

- Sequential data processing.
- Text tokenization and padding.
- Word embeddings.
- LSTM-based sequence learning.
- Probability-based next-word prediction.
- Iterative text generation.

🔮 Future Improvements

- Experiment with different decoding strategies.
- Improve text-generation quality.
- Explore attention mechanisms.
- Compare LSTM with GRU and Transformer architectures.

👨‍💻 Author

Krishna Nayak

B.Tech — Artificial Intelligence & Machine Learning

GitHub: "@krishna-nayak56" (https://github.com/krishna-nayak56)

---

Built to explore the fundamentals of Deep Learning and sequential language modeling.
