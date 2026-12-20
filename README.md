# Multilingual Neural Dialogue Generation (English & Arabic)

## Project Overview
This project develops a multilingual neural dialogue generation system that generates contextually relevant conversational responses in English and Arabic.

The system implements and compares three neural network approaches using the same dataset and evaluation pipeline.

## Models Implemented

1. **GRU Seq2Seq with Bahdanau Attention**  
   A recurrent encoder-decoder architecture with an attention mechanism to generate responses based on the input context.

2. **Transformer from Scratch**  
   A Transformer encoder-decoder architecture implemented using PyTorch, including multi-head attention, encoder and decoder layers, and masking mechanisms.

3. **Pretrained mT5-Small**  
   A pretrained multilingual Transformer fine-tuned on the selected dialogue dataset.

## Dataset

The project uses:
- **Bactrian-X:** English and Arabic question-answer pairs.
- **OpenAssistant (oasst1):** Multi-turn conversational data.

The preprocessing pipeline includes data cleaning, duplicate and malformed sample checks, length filtering, language tagging, and train/validation/test splitting.

## Tokenization

- A joint SentencePiece BPE vocabulary is trained for the two scratch models.
- The pretrained mT5 model uses its own multilingual SentencePiece tokenizer.

## Training and Evaluation

All three models are trained and evaluated using a shared experimental pipeline.

The project includes:
- Hyperparameter tuning.
- Multiple training seeds.
- AdamW optimization and learning-rate scheduling.
- Early stopping and checkpoint saving.
- Greedy decoding and top-k sampling.

Evaluation metrics include:
- BLEU
- chrF
- Distinct-n
- Repetition rate
- Embedding-based relevance
- Context similarity
- Language consistency

Results are summarized using comparison tables, loss curves, figures, and qualitative response examples.

## Interactive Application

As an additional feature, the project includes:
- An interactive dialogue generation application.
- Model selection and comparison.
- Conversation history.
- Text-file upload.
- A Retrieval-Augmented Generation (RAG) documentation assistant.

## Running the Project

1. Open the notebook in Google Colab.
2. Select a GPU runtime.
3. Install the required dependencies.
4. Make sure the supporting project files are available in the same working directory.
5. Set `QUICK = True` for a small test run, or `QUICK = False` for the full experiment.
6. Run the notebook cells in order.

**Note:** The full experiment may take several hours depending on the available GPU and configuration.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- SentencePiece
- Pandas
- Google Colab

## Project Type
NLP Final Project — Option 2: Neural Dialogue Generation (Multilingual)
