import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report

# Load the dataset
df = pd.read_csv('jigsaw_comments.csv')

# Display the first few rows to understand the structure of the dataset
print(df.head())

# Check if there are any missing values in the necessary columns
df.dropna(subset=['comment_text', 'toxic'], inplace=True)

# Split data into features (X) and target (y)
X = df['comment_text']
y = df['toxic']  # Using 'toxic' column as the target variable

# Stratified train-test split to make sure both classes are represented in training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Create a text processing and logistic regression model pipeline
pipeline = make_pipeline(
    TfidfVectorizer(stop_words='english'),   # Convert text to tf-idf features
    LogisticRegression(max_iter=1000)         # Logistic Regression classifier
)

# Train the model
pipeline.fit(X_train, y_train)

# Evaluate the model on the test set
y_pred = pipeline.predict(X_test)
print("\nModel Evaluation Report:\n", classification_report(y_test, y_pred))

# Simulated database of users with user IDs
users = {
    'user_1': {'username': 'Alice', 'banned': False},
    'user_2': {'username': 'Bob', 'banned': False},
    'user_3': {'username': 'Charlie', 'banned': False}
}

# Function to check if the comment is offensive using prediction probability
def check_offensiveness(comment, user_id):
    # Get prediction probability (not just the hard prediction)
    prob = pipeline.predict_proba([comment])
    toxic_prob = prob[0][1]  # Probability of being toxic (class 1)

    print(f"Prediction probability of the comment being toxic: {toxic_prob:.4f}")

    # Set a custom threshold for prediction (e.g., 0.2 for more sensitivity)
    threshold = 0.2  # Lower the threshold to be more sensitive
    if toxic_prob >= threshold:
        print(f"The comment from {users[user_id]['username']} is offensive!")
        # Ban the user (update the "banned" status to True)
        users[user_id]['banned'] = True
        print(f"{users[user_id]['username']} has been banned for posting offensive content.")
    else:
        print(f"The comment from {users[user_id]['username']} is not offensive.")

# Interactive loop to take user input
while True:
    user_input = input("Enter a comment (or 'exit' to quit): ")
    
    if user_input.lower() == 'exit':
        break
    else:
        user_id = input("Enter your user ID (e.g., user_1): ")
        
        if user_id not in users:
            print("Invalid user ID. Please try again.")
        else:
            check_offensiveness(user_input, user_id)
            # Display the user's ban status
            if users[user_id]['banned']:
                print(f"Account {users[user_id]['username']} is currently banned.\n")
            else:
                print(f"Account {users[user_id]['username']} is not banned.\n")
