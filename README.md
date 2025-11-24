# SMS-Spam-Detector-Logic
Here is a classic, high-impact, yet simple project: SMS Spam &amp; Scam Detector.  It solves a very real problem—filtering out those annoying "You won a lottery!" or "IRS Tax Alert" text messages. It uses Natural Language Processing (NLP) but relies on Scikit-Learn (Simple Machine Learning) instead of complex Deep Learning.
SMS Spam & Scam Detector

A Machine Learning project using Python, Scikit-Learn, and Natural Language Processing (NLP) to classify text messages as legitimate ("Ham") or malicious ("Spam").

📌 Overview

Unsolicited spam messages are not just annoying—they are a security risk (phishing, smishing). This project builds a binary classifier that takes raw text input and predicts whether the message is safe or spam.

It utilizes the Naive Bayes algorithm, which is highly effective for text classification tasks due to its probabilistic approach to word frequencies.

🛠 Tech Stack

Language: Python 3.x

Libraries: * pandas (Data manipulation)

scikit-learn (Machine Learning & Vectorization)

numpy (Numerical operations)

🚀 Installation

Ensure you have Python installed.

Install the required dependencies via pip:

pip install pandas scikit-learn


🏃‍♂️ How to Run

Download spam_detector.py.

Run the script in your terminal:

python spam_detector.py


The script will:

Load the dataset.

Train the model using a TF-IDF + Naive Bayes pipeline.

Output the accuracy of the model.

Enter an Interactive Mode where you can type sentences to test the detector in real-time.

🧠 How It Works

Preprocessing: The text is cleaned (punctuation removed, lowercased).

Vectorization: We use TfidfVectorizer. This converts text into numbers. It doesn't just count words; it weighs them. Rare words (that might identify spam) get higher weights than common words (like "the" or "and").

Classification: MultinomialNB (Naive Bayes) calculates the probability that a given set of words belongs to the "Spam" category versus the "Ham" category.

📂 Dataset

The script currently includes a embedded mock dataset for immediate execution and demonstration.

To use this for production or deeper research, download the UCI SMS Spam Collection Dataset (a CSV of 5,574 messages), place it in the project folder, and uncomment the loading lines in the script.

📝 Example Output

Enter SMS: You have won a $1000 gift card! Click here.
🚨 RESULT: SPAM (Confidence: 98.45%)

Enter SMS: Hey, are we still going to the movies tonight?
✅ RESULT: HAM (Legitimate) (Confidence: 99.10%)
