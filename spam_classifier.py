import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("dataset/spam.csv", encoding='latin-1')

# Keep useful columns only
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Convert labels into numbers
data['label'] = data['label'].map({
    'ham': 0,
    'spam': 1
})

# Text cleaning function
def process_text(text):

    # Remove punctuation
    no_punctuation = [
        char for char in text
        if char not in string.punctuation
    ]

    no_punctuation = ''.join(no_punctuation)

    # Remove stopwords
    cleaned_words = [
        word for word in no_punctuation.split()
        if word.lower() not in stopwords.words('english')
    ]

    return cleaned_words

# Convert text into numbers
vectorizer = CountVectorizer(analyzer=process_text)

X = vectorizer.fit_transform(data['message'])

y = data['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Test custom message
sample = ["Congratulations! You have won a free iPhone. Click here to claim now!"]

sample_data = vectorizer.transform(sample)

prediction = model.predict(sample_data)

if prediction[0] == 1:
    print("Spam Message")
else:
    print("Ham Message")
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x=data['label'])

plt.title("Spam vs Ham Messages")

plt.show()