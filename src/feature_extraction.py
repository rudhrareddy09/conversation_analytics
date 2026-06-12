import pandas as pd
import re
from load_data import load_conversations

def parse_dialogue(dialogue_text):
    turns = re.findall(r'(#Person[12]#): (.*?)(?=#Person[12]#:|$)', dialogue_text, re.DOTALL)
    return [(speaker, text.strip()) for speaker, text in turns]

def extract_features(df):
    features = df.copy()
    parsed = features['dialogue'].apply(parse_dialogue)

    # Feature 1: Turn count
    features['turn_count'] = parsed.apply(len)

    # Feature 2: Total word count
    features['word_count'] = features['dialogue'].apply(lambda x: len(x.split()))

    # Feature 3: Speaker balance
    def person1_ratio(turns):
        if len(turns) == 0:
            return 0.5
        p1_count = sum(1 for s, _ in turns if s == '#Person1#')
        return p1_count / len(turns)

    features['person1_turn_ratio'] = parsed.apply(person1_ratio)

    # Feature 4: Average utterance length
    def avg_utterance_length(turns):
        if len(turns) == 0:
            return 0
        return sum(len(t.split()) for _, t in turns) / len(turns)

    features['avg_utterance_length'] = parsed.apply(avg_utterance_length)

    # Feature 5: Simple sentiment score
    positive_words = {'thanks', 'thank', 'great', 'good', 'happy', 'please', 'glad', 'wonderful', 'love', 'agree'}
    negative_words = {'sorry', 'angry', 'bad', 'problem', 'wrong', 'no', 'not', 'never', 'cancel', 'complain'}

    def sentiment_score(text):
        words = re.findall(r'\w+', text.lower())
        pos = sum(1 for w in words if w in positive_words)
        neg = sum(1 for w in words if w in negative_words)
        total = pos + neg
        if total == 0:
            return 0.0
        return (pos - neg) / total

    features['sentiment_score'] = features['dialogue'].apply(sentiment_score)

    return features

if __name__ == "__main__":
    df = load_conversations()
    features = extract_features(df)
    print(features[['id','turn_count','word_count','person1_turn_ratio',
                     'avg_utterance_length','sentiment_score','topic']].head(10))