# SMS Spam & Scam Detector

A lightweight NLP-based SMS spam classifier built with **Python** and **Scikit-Learn**, using **TF-IDF vectorization** and **Multinomial Naive Bayes** to classify messages as legitimate (**Ham**) or malicious (**Spam**).

## Features

- **Text Preprocessing:** Strips punctuation and normalizes case before vectorization.
- **TF-IDF + Naive Bayes Pipeline:** Combines `TfidfVectorizer(stop_words='english')` with `MultinomialNB()` in a single `scikit-learn` pipeline.
- **Model Evaluation:** Splits data into train/test sets (`80/20`) and prints accuracy along with a full precision/recall/F1 classification report.
- **Interactive CLI:** Real-time prompt to test custom SMS messages with confidence scores.
- **Zero External Dataset Setup Required:** Ships with an embedded sample dataset so it runs out of the box (and can easily be swapped for a CSV such as the UCI SMS Spam Collection).

## Tech Stack

- **Language:** Python 3.x
- **Libraries:** `pandas`, `scikit-learn`

## Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the detector:**
   ```bash
   python "SMS Spam detector Logic.py"
   ```

3. **Test messages interactively** at the prompt (type `exit` to quit).

## How It Works

1. **Preprocessing (`clean_text`):** Removes punctuation (`string.punctuation`) and converts text to lowercase.
2. **Vectorization (`TfidfVectorizer`):** Converts cleaned messages into TF-IDF feature vectors while filtering English stop words.
3. **Classification (`MultinomialNB`):** Predicts whether each message is `spam` or `ham` and returns class probabilities via `predict_proba`.

## Example Output

```text
--------------------------------------------------
🤖 SMS SPAM DETECTOR READY
Type a message to check if it's Spam or Ham. (Type 'exit' to quit)
--------------------------------------------------

Enter SMS: Congratulations! You've won a $500 Amazon Gift Card. Click link to claim now.
🚨 RESULT: SPAM (Confidence: 91.24%)

Enter SMS: Hey, are we still on for dinner tonight?
✅ RESULT: HAM (Legitimate) (Confidence: 87.65%)
```
