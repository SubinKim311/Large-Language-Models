# Large Language Models

**Subin Kim · TU Darmstadt · Coursework**

Python · PyTorch · NumPy · scikit-learn · Hugging Face Transformers

Can a model improve without further training? In a named entity recognition experiment, I kept BERT’s token scores fixed and changed how the decoder selected a sequence of labels. The four notebooks below also cover text classification, document retrieval and a character-level Transformer.

## Selected results

On **3,453 CoNLL-2003 test sentences**, the supplied Viterbi decoder eliminated **all 76 invalid label transitions** and raised entity F1 from **0.8981 to 0.9068**. Both decoders used the same scores from `bert-base-cased`.

| Experiment | Comparison | What the evaluation showed |
| --- | --- | --- |
| [Urgency classification](HW01/HW01_SubinKim.ipynb) | Predicted labels vs. 720 test labels | 696 correct (96.67% accuracy), including 350 of 360 urgent messages |
| [Document retrieval](HW02/HW02_SubinKim.ipynb) | Four methods on four queries | BM25 returned 15 relevant documents in 20 top-five slots. TF-IDF returned 13 |
| [Language modelling](HW03/HW03_SubinKim.ipynb) | Disable the value projection in one Transformer block at a time | Validation perplexity rose from 6.35 to 23.50 in the first-block experiment and to 8.59 in the second |
| [Entity recognition](HW04/HW04_SubinKim.ipynb) | Independent label selection vs. constrained decoding | Choosing a valid sequence improved entity F1 by 0.0087 without retraining |

These figures come from saved notebook outputs. The retrieval comparison uses a small query set, so the ranking may change on a larger sample.

## Project guide

### 01 · [Text classification and language structure](HW01/HW01_SubinKim.ipynb)

I grouped 18 Banking77 intents into routine and urgent requests and trained a small neural network on word counts. The classifier missed **10 urgent messages**. One asked whether the bank could locate a card, illustrating how an indirect report of a lost card can escape detection.

The notebook also tests dependency trees for structural errors and compares two Lesk algorithms for word sense disambiguation.

### 02 · [Document retrieval](HW02/HW02_SubinKim.ipynb)

I compared TF-IDF, BM25, latent semantic analysis (LSA) and averaged Word2Vec embeddings. TF-IDF and BM25 both ranked a relevant result first for every query. Precision at five exposed a difference between them, while LSA had the highest mean recall at 25 (0.400). The choice of metric depends on how many results a reader will inspect.

### 03 · [Building and testing a Transformer](HW03/HW03_SubinKim.ipynb)

I implemented multi-head attention and normalization, checked gradients against PyTorch autograd and trained a character model on Tiny Shakespeare. In one experiment, removing the causal mask produced a suspiciously low validation perplexity of **1.05**. Changing future characters also changed earlier predictions, confirming that the model could see ahead. I excluded that result from valid next-character comparisons.

### 04 · [Pretrained models and compute budgets](HW04/HW04_SubinKim.ipynb)

For entity recognition, independent decisions can label a word as being inside a person’s name immediately after a word outside any entity. Viterbi decoding rules out that transition and chooses the highest-scoring valid sequence.

The notebook also examines information flow in T5, compares **12 TinyGPT runs across three compute budgets** on TinyStories and tests how example labels affect Pythia-1.4B sentiment predictions on 400 SST-2 reviews.

## How to run

Open an individual notebook in Jupyter or Google Colab. Each notebook has its own setup and data preparation cells.

1. Start a fresh kernel and run the installation and import cells. Internet access is required for datasets and model weights.
2. Run the data preparation and training cells in order. Later experiments reuse earlier models within the same notebook.
3. Search for `RESULT_CHECKING_POINT` or `[REPORT` to compare outputs. Use the saved results for a quick review.

A GPU is recommended for HW04. In the recorded Tesla T4 run, TinyStories preparation took about six minutes and the 12 training runs took about 31 minutes.

[Detailed experiment notes in Korean](EXPERIMENTS.ko.md) include the confusion matrix, retrieval metrics, model settings and additional ablations.
