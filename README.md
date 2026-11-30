# Emotion Classifier

A small machine learning app that predicts the emotion expressed in a text sentence. It uses a Naive Bayes classifier trained on text converted into bag-of-words features.

## Try the app

[Open the Emotion Classifier](https://emotion-classifier-7tuytdn3knnhr5rqzxrxzu.streamlit.app/)

## How it works

1. Enter a sentence in the app.
2. The saved text vectorizer converts it into word-count features.
3. The trained model predicts an emotion label.
4. The app displays the predicted emotion.

## Built with

- Python
- Pandas
- scikit-learn
- Streamlit
- joblib

## Run locally

Clone this repository:

```bash
git clone https://github.com/Ayush26-03/emotion-classifier.git
cd emotion-classifier
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

## Project files

- `app.py` — Streamlit app
- `requirements.txt` — Python dependencies
- `vectorizer.joblib` — saved text vectorizer
- `emotion_model.joblib` — saved trained classifier
- `emotion_labels.joblib` — mapping between numeric IDs and emotion names

## Model

The classifier uses `CountVectorizer` to represent text as word counts and `MultinomialNB` to predict an emotion. The model and vectorizer were trained separately and saved so the app can load them for predictions.

## Limitations

This is a learning project. Predictions depend on the training data and text preprocessing, and may be inaccurate for sentences that differ from the examples the model learned from.

## Author

Ayush
