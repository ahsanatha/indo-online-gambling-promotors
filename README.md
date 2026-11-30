# Online gambling promotion in Indonesian social media posts

The study treats GPT-3.5 as a **teacher** that labels Indonesian posts on Platform X (formerly Twitter) as promoting
online gambling or not, and trains seven lightweight **student** classifiers to reproduce those labels. It asks:

- **RQ1** how faithfully the students reproduce the teacher labels (5-fold cross-validation),
- **RQ2** how much comes from the text and how much from structural features (URLs, hashtags, mentions, numbers),
- **RQ3** where the teacher fails (manual check of 349 stratified posts, out-of-fold predictions) and which tactics
  verified promotional posts use.

## Repository layout

```
data/       tweet IDs, GPT-3.5 labels, manual-check labels (no post texts; see data/README.md)
prompts/    the exact GPT-3.5 system prompt, function schema and label rule
src/        analysis code
results/    outputs of the scripts, as reported in the paper
```

| Script | Produces | Paper |
|---|---|---|
| `src/experiments.py` | `results/experiments.json`, `results/figures/` | Tables VIII-XII, XIV; Figs. 2-3 |
| `src/oof.py` | `results/oof.json`, `results/oof_predictions.csv` | Section III.D (error propagation) |
| `src/manual_check.py` | `results/manual_check.json` | Table XIII, teacher precision 0.61 |
| `src/tactics.py` | `results/tactics.csv` | Table XV |
| `src/build_dataset.py` | `data/dataset_rebuilt.csv` | Table IV (needs the original private files) |
| `src/label_gpt35.py` | – | historical labeling script; the model has been retired |

## Reproducing the results

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
# put the post texts in data/private/posts.csv (columns: tweet_id, full_text), e.g. rehydrated from the IDs
cd src
python experiments.py     # ~3 min
python oof.py             # ~1 min
python manual_check.py
python tactics.py
```

With the original texts and the package versions in `requirements.txt`, the scripts reproduce the numbers in
`results/` exactly. Rehydrated texts may differ for deleted or edited posts.

## Teacher labels

Labels were produced on 27-28 December 2023 with `gpt-3.5-turbo-0613` through the OpenAI function-calling
interface; the prompt and schema are in `prompts/gpt35_labeling.json`. A post is labeled promotional (1) when the
model returns both `is_talking_about_gambling` and `is_promotion` as true. All metrics in the paper measure
agreement with these labels (fidelity), not detection accuracy. The manual check estimates the teacher's precision
at 0.61 (95% CI 0.54-0.67); the most common error is labeling posts that discuss or criticize gambling promotion
as promotional.

## License

Code: MIT (see `LICENSE`). Labels and annotations in `data/`: CC BY 4.0. Post texts are not included.
