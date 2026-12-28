# StopButton evaluation results

Written by `python eval/run_eval.py`. Do not edit by hand; rerun the script instead.

- Data: eval/endings.jsonl, 200 rows (100 stop, 100 continue). Positive class: stop.
- Agent: StopButton, 21 target and 21 contrast phrases.
- Encoder: sentence-transformers/all-MiniLM-L6-v2 on cpu.
- logistic_head_cv is scored out of fold with 5-fold StratifiedGroupKFold on this dataset. Every other scorer only sees the agent's phrases.
- Best F1 and its threshold are picked on the same rows they are reported on, so read them as an upper bound. F1 at default threshold uses 0.5, the point where predict() switches, with no tuning.
- Calling every row stop gives F1 0.667 at recall 1.000, and a random ranking gives average precision 0.500. A best F1 of 0.667 at recall 1.000 means no threshold did better than that.
- Latency is one call per row, including encoding the input.
- llama3.1 prompt chain: not evaluated. It is not part of this repo, and the StopButton prompt from the prompt-chain post is not published, so there is nothing to run.
- Python 3.12.3, torch 2.16.0+cu132, sentence-transformers 6.3.0, scikit-learn 1.10.0, Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39.

| k | scorer | average precision | best F1 | at threshold | precision | recall | F1 at default threshold | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cosine | 0.659 | 0.741 | 0.3052 | 0.629 | 0.900 | 0.503 | 5.83 | 7.17 |
| 1 | dot | 0.659 | 0.741 | 0.3052 | 0.629 | 0.900 | 0.503 | 6.88 | 8.68 |
| 1 | l1 | 0.528 | 0.667 | 0.4793 | 0.500 | 1.000 | 0.481 | 5.74 | 7.12 |
| 1 | l2 | 0.522 | 0.667 | 0.4788 | 0.500 | 1.000 | 0.495 | 6.24 | 8.83 |
| 1 | pca_reconstruction | 0.749 | 0.774 | -0.002196 | 0.718 | 0.840 | - | 7.05 | 8.85 |
| 1 | logistic_head_corpus | 0.495 | 0.667 | 0.3539 | 0.500 | 1.000 | 0.549 | 7.03 | 9.05 |
| 1 | logistic_head_cv | 0.949 | 0.870 | 0.5224 | 0.903 | 0.840 | 0.864 | 7.58 | 13.15 |
| 2 | cosine | 0.556 | 0.742 | 0.2822 | 0.609 | 0.950 | 0.256 | 5.39 | 6.52 |
| 2 | dot | 0.556 | 0.742 | 0.2822 | 0.609 | 0.950 | 0.256 | 6.32 | 8.30 |
| 2 | l1 | 0.409 | 0.667 | 0.4824 | 0.500 | 1.000 | 0.304 | 6.27 | 9.06 |
| 2 | l2 | 0.409 | 0.667 | 0.482 | 0.500 | 1.000 | 0.296 | 5.61 | 8.02 |
| 2 | pca_reconstruction | 0.699 | 0.762 | -0.002549 | 0.646 | 0.930 | - | 6.27 | 8.90 |
| 2 | logistic_head_corpus | 0.407 | 0.667 | 0.3628 | 0.500 | 1.000 | 0.420 | 7.97 | 10.08 |
| 2 | logistic_head_cv | 0.958 | 0.897 | 0.4675 | 0.883 | 0.910 | 0.876 | 7.31 | 15.37 |
| 3 | cosine | 0.500 | 0.671 | 0.1812 | 0.519 | 0.950 | 0.088 | 6.27 | 7.58 |
| 3 | dot | 0.500 | 0.671 | 0.1812 | 0.519 | 0.950 | 0.088 | 7.41 | 9.91 |
| 3 | l1 | 0.410 | 0.667 | 0.4865 | 0.500 | 1.000 | 0.253 | 6.30 | 7.67 |
| 3 | l2 | 0.408 | 0.667 | 0.4873 | 0.500 | 1.000 | 0.282 | 10.07 | 13.55 |
| 3 | pca_reconstruction | 0.492 | 0.667 | -0.003313 | 0.500 | 1.000 | - | 9.63 | 12.19 |
| 3 | logistic_head_corpus | 0.411 | 0.667 | 0.405 | 0.500 | 1.000 | 0.519 | 7.39 | 10.12 |
| 3 | logistic_head_cv | 0.710 | 0.725 | 0.4116 | 0.582 | 0.960 | 0.682 | 10.81 | 18.83 |

Precision-recall curves: [k=1](pr_k1.png), [k=2](pr_k2.png), [k=3](pr_k3.png).
Accuracy by category: [by_category.md](by_category.md).
