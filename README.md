# Promptless

Python package and command that replaces streaming prompt chains with small boolean flaggers. A flagger answers one yes-or-no question about a message, such as "is this a farewell?", by comparing its sentence embedding with example phrases. It does not call a language model.

## Installation

Requires Python 3.10 or later. From a copy of this repository:

```shell
pip install .
```

The first prediction downloads the [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence model, about 90 MB. On Linux, pip installs PyTorch with GPU support, which takes several gigabytes. If you do not need a GPU, install the smaller build first:

```shell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Usage

StopButton, a flagger for farewells, is included:

```python
from promptless import Ember

stop = Ember.load("StopButton")
stop.predict("Goodbye, see you tomorrow!")        # True
stop.predict("How do I sort a list in Python?")   # False
stop.predict_proba("Goodbye, see you tomorrow!")  # array([0.746, 0.254])
```

Make your own with phrases to look for and phrases to ignore:

```python
thanks = Ember("Thanks", pos=["thank you", "thanks a lot"], neg=["hello", "what is next?"])
thanks.save()
```

The same from the command line:

```shell
promptless add --name Thanks --target "thank you" "thanks a lot" --contrast "hello" "what is next?"
promptless view
promptless load --name StopButton --inputs "Goodbye, see you tomorrow!"
```

`LogisticHead` works like `Ember`, but fits a logistic regression on the phrases. It is the better choice when you have labelled examples.

### Saved flaggers

Flaggers are saved in your user data folder, for example `~/.local/share/promptless` on Linux or `~/Library/Application Support/promptless` on macOS. The files hold only text and numbers, so loading one cannot run code. Files in the old `.joblib` format cannot be loaded; create those flaggers again from their phrases.

## How it decides

A message is flagged when both of these are true:

- its average similarity to the target phrases is higher than to the contrast phrases;
- its average similarity to the target phrases is at least 0.2, so that unrelated text is not flagged. Change this with `Ember(..., min_similarity=0.3)`.

`predict_proba` returns scores that add up to 1. They are not calibrated probabilities.

## Limits

StopButton recognises the wording of a farewell, not whether a conversation is over. It is wrong on many hard cases, such as a goodbye followed by another question, and it can still flag friendly messages such as "Hello again, what shall we do?". On a stress test of 200 written conversation endings, it ranks endings somewhat better than chance (average precision 0.659, where chance is 0.5), but its yes-or-no answers score lower than always answering "yes" (F1 0.503 against 0.667). Give it only the latest reply; it does worse on several turns at once. See [the evaluation](https://github.com/whoamimi/promptless/blob/main/eval/README.md) and [its results](https://github.com/whoamimi/promptless/blob/main/eval/results/results.md), and the [original post](https://whoamimis.blog/2025/02/23/stop-button/) for the background.

## Development

```shell
pip install -e ".[test,eval]"
pytest                      # unit tests, no model download
python eval/test_smoke.py   # quick check of the evaluation with the real model
```

### Releasing

1. Change `version` in `pyproject.toml` and merge it.
2. Run the Publish workflow by hand to upload to TestPyPI, and check the page.
3. Publish a GitHub release tagged `v` plus the version, such as `v0.1.0`. This uploads to PyPI.

### To do

- [ ] Queue several flaggers in the command-line tool
- [ ] Use the recorded observations to adjust a flagger's predictions
- [ ] Test on real conversations

## Licence

[MIT](https://github.com/whoamimi/promptless/blob/main/LICENSE)
