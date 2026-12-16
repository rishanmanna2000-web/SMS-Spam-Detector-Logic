import string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------
# 1. DATA PREPARATION
# ---------------------------------------------------------
# NOTE: In a production setup, load a larger CSV dataset here:
# df = pd.read_csv("spam.csv", encoding="latin-1")
# This standalone script includes an embedded sample dataset so it runs immediately.

SAMPLE_DATA = [
    # SPAM SAMPLES
    {"text": "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005.", "label": "spam"},
    {"text": "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!", "label": "spam"},
    {"text": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!", "label": "spam"},
    {"text": "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030", "label": "spam"},
    {"text": "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info", "label": "spam"},
    {"text": "XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. xxxmobilemovieclub.com?n=QJKGGHJJGCBL", "label": "spam"},
    {"text": "Congratulations! You've won a $500 Amazon Gift Card. Click link to claim now.", "label": "spam"},
    {"text": "IRS Alert: You have unpaid taxes. Call immediately or face legal action.", "label": "spam"},

    # HAM (LEGITIMATE) SAMPLES
    {"text": "I've been searching for the right words to thank you for this breather. I promise i wont take your help for granted and will fulfil my promise. You have been wonderful and a blessing at all times.", "label": "ham"},
    {"text": "Nah I don't think he goes to usf, he lives around here though", "label": "ham"},
    {"text": "Even my brother is not like to speak with me. They treat me like aids patent.", "label": "ham"},
    {"text": "As per your request 'Melle Melle (Oru Minnaminunginte Nurungu Vettam)' has been set as your callertune for all Callers. Press *9 to copy your friends Callertune", "label": "ham"},
    {"text": "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today.", "label": "ham"},
    {"text": "Ok lar... Joking wif u oni...", "label": "ham"},
    {"text": "Hey, are we still on for dinner tonight?", "label": "ham"},
    {"text": "Can you send me the report by 5 PM?", "label": "ham"},
    {"text": "Mom called, she wants to know if you're coming for Thanksgiving.", "label": "ham"},
    {"text": "Meeting rescheduled to tomorrow morning at 10.", "label": "ham"},
]


def clean_text(text: str) -> str:
    """Remove punctuation and lowercase text for vectorization."""
    no_punct = "".join(char for char in text if char not in string.punctuation)
    return no_punct.lower()


def build_and_train_model(df: pd.DataFrame) -> Pipeline:
    """Train and evaluate the TF-IDF + Multinomial Naive Bayes pipeline."""
    df = df.copy()
    df["cleaned_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", MultinomialNB()),
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nModel Accuracy on Test Set: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))
    return pipeline


def predict_sms(pipeline: Pipeline, message: str) -> tuple[str, float]:
    """Predict whether a single SMS is spam or ham and return confidence (%)."""
    cleaned = clean_text(message)
    prediction = pipeline.predict([cleaned])[0]
    proba = pipeline.predict_proba([cleaned])[0]
    return prediction, float(max(proba) * 100)


def main() -> None:
    df = pd.DataFrame(SAMPLE_DATA)
    print(f"Loaded dataset with {len(df)} messages.")
    print(df.head())
    print("-" * 50)

    pipeline = build_and_train_model(df)

    print("-" * 50)
    print("🤖 SMS SPAM DETECTOR READY")
    print("Type a message to check if it's Spam or Ham. (Type 'exit' to quit)")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nEnter SMS: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting SMS Spam Detector.")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            break

        label, confidence = predict_sms(pipeline, user_input)
        if label == "spam":
            print(f"🚨 RESULT: SPAM (Confidence: {confidence:.2f}%)")
        else:
            print(f"✅ RESULT: HAM (Legitimate) (Confidence: {confidence:.2f}%)")


if __name__ == "__main__":
    main()
