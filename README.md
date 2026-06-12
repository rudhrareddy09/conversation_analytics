# Conversation Analytics Pipeline

Feature extraction pipeline that transforms unstructured conversation transcripts into structured, ML-ready features mapped to 5 evaluation criteria — analogous to building evaluation datasets for NLP/conversational AI model training.

## Why It Matters
Conversational AI systems (chatbots, voice assistants) need structured signals to evaluate quality. This pipeline takes raw multi-turn dialogues and extracts measurable features for downstream model training and evaluation, mirroring real annotation pipelines used in NLP teams.

## Dataset
DialogSum (1,000 multi-turn conversations with topic labels), via HuggingFace.

## Evaluation Criteria Extracted
1. **Conversation Length** — turn count distribution
2. **Speaker Balance** — turn-taking ratio between participants
3. **Verbosity** — average utterance length
4. **Topic Category** — conversation subject classification
5. **Sentiment** — keyword-based polarity scoring

## Key Findings
- Average conversation: 9.6 turns (range 2-38)
- 98.1% show balanced turn-taking
- Sentiment split: 412 positive, 330 negative, 258 neutral
- Diverse topic coverage: shopping, interviews, phone calls, etc.

## Tech Stack
Python, pandas, regex, HuggingFace datasets

## Setup
\`\`\`bash
pip install -r requirements.txt
python src/pipeline.py
\`\`\`

## Output
Structured features written to `outputs/conversation_features.csv`