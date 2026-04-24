import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

class FakeNewsDetector:
    def __init__(self, true_file, fake_file):
        self.true_file = true_file
        self.fake_file = fake_file
        self.vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
        self.model = MultinomialNB()

    def load_data(self):
        true_news = pd.read_csv(self.true_file)
        fake_news = pd.read_csv(self.fake_file)
        true_news["label"] = 1   # Real
        fake_news["label"] = 0   # Fake
        df = pd.concat([true_news, fake_news], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
        return df

    def train(self):
        df = self.load_data()
        X = df["text"]
        y = df["label"]

        X_transformed = self.vectorizer.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Dataset shape: {df.shape}")
        print(f"Training data shape: {X_train.shape}")
        print(f"Testing data shape: {X_test.shape}\n")
        print(f"Accuracy: {accuracy:.3f}\n")
        print("Classification Report:\n")
        print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    def predict(self, text):
        X_input = self.vectorizer.transform([text])
        prediction = self.model.predict(X_input)[0]
        probs = self.model.predict_proba(X_input)[0]  # probability for each class
        return prediction, probs

if __name__ == "__main__":
    detector = FakeNewsDetector("True.csv", "Fake.csv")
    detector.train()

    print("\nEnter a news article (or type 'exit' to quit):")
    while True:
        user_input = input(">>> ")
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break
        pred, probs = detector.predict(user_input)
        label = "Real" if pred == 1 else "Fake"
        print("\nPrediction:", label)
        print(f"Confidence → Fake: {probs[0]*100:.2f}% | Real: {probs[1]*100:.2f}%\n")
