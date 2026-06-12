import pandas as pd
from load_data import load_conversations
from feature_extraction import extract_features

def run_pipeline():
    print("=== Conversation Analytics Pipeline Starting ===")

    # Step 1: Load
    df = load_conversations()

    # Step 2: Feature extraction
    features = extract_features(df)

    # Step 3: Map to 5 evaluation criteria
    print("\n--- Evaluation Criterion 1: Conversation Length Distribution ---")
    print(features['turn_count'].describe())

    print("\n--- Evaluation Criterion 2: Speaker Balance ---")
    balanced = ((features['person1_turn_ratio'] >= 0.4) & (features['person1_turn_ratio'] <= 0.6)).mean()
    print(f"{balanced:.1%} of conversations have balanced turn-taking (40-60% split)")

    print("\n--- Evaluation Criterion 3: Verbosity ---")
    print(features['avg_utterance_length'].describe())

    print("\n--- Evaluation Criterion 4: Topic Distribution (Top 10) ---")
    print(features['topic'].value_counts().head(10))

    print("\n--- Evaluation Criterion 5: Sentiment Distribution ---")
    print(features['sentiment_score'].describe())
    positive = (features['sentiment_score'] > 0).sum()
    negative = (features['sentiment_score'] < 0).sum()
    neutral = (features['sentiment_score'] == 0).sum()
    print(f"Positive: {positive}, Negative: {negative}, Neutral: {neutral}")

    # Step 4: Write structured output
    output_cols = ['id', 'topic', 'turn_count', 'word_count',
                    'person1_turn_ratio', 'avg_utterance_length', 'sentiment_score']
    features[output_cols].to_csv('outputs/conversation_features.csv', index=False)
    print("\n✓ Output written to outputs/conversation_features.csv")
    print("=== Pipeline Complete ===")

if __name__ == "__main__":
    run_pipeline()