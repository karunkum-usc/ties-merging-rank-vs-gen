# H5: rank classification vs greedy generation (test split, %)

| Model | lambda | Rank-classification acc (paper's metric) | Generation exact-match acc | Generation nearest-choice acc | Valid-answer rate | Empty | Repetitive |
|---|---|---|---|---|---|---|---|
| pretrained |  | 53.1 | 0.0 | 45.7 | 0.0 | 0.1 | 5.7 |
| finetuned |  | 80.5 | 80.3 | 80.4 | 99.8 | 0.0 | 0.0 |
| average |  | 63.9 | 35.5 | 59.7 | 58.2 | 0.4 | 0.0 |
| task_arithmetic | 0.5 | 71.3 | 51.1 | 65.2 | 68.8 | 0.0 | 0.0 |
| task_arithmetic (lambda chosen by generation) | 0.3 | 69.9 | 65.9 | 69.1 | 93.4 | 0.0 | 0.0 |
| ties | 1.8 | 72.1 | 53.1 | 65.0 | 72.4 | 0.0 | 0.0 |
| ties (lambda chosen by generation) | 1.3 | 71.3 | 62.1 | 68.7 | 86.0 | 0.0 | 0.0 |

## Per task (rank / generation exact)

| Model | paws | qasc | quartz | story_cloze | wiki_qa | winogrande | wsc |
|---|---|---|---|---|---|---|---|
| pretrained | 50.0 / 0.0 | 35.8 / 0.0 | 53.1 / 0.0 | 48.1 / 0.0 | 76.2 / 0.0 | 50.3 / 0.0 | 58.3 / 0.0 |
| finetuned | 94.0 / 94.0 | 97.8 / 97.8 | 81.5 / 81.0 | 76.2 / 75.9 | 95.4 / 95.4 | 61.4 / 61.3 | 56.9 / 56.9 |
| average | 65.6 / 17.9 | 80.4 / 66.6 | 60.3 / 43.8 | 47.9 / 26.2 | 94.1 / 12.3 | 50.5 / 32.9 | 48.6 / 48.6 |
| task_arithmetic | 70.5 / 70.5 | 82.7 / 56.7 | 67.9 / 12.0 | 69.1 / 20.7 | 94.0 / 94.0 | 55.1 / 43.1 | 59.7 / 61.1 |
| task_arithmetic (lambda chosen by generation) | 71.5 / 70.8 | 91.6 / 84.6 | 68.1 / 56.4 | 65.3 / 62.8 | 94.1 / 90.1 | 51.5 / 49.3 | 47.2 / 47.2 |
| ties | 81.6 / 81.6 | 83.2 / 62.2 | 68.8 / 6.9 | 71.5 / 22.9 | 89.8 / 89.7 | 59.5 / 58.6 | 50.0 / 50.0 |
| ties (lambda chosen by generation) | 78.8 / 78.7 | 90.6 / 82.8 | 67.9 / 31.9 | 68.4 / 50.0 | 89.7 / 87.9 | 59.4 / 59.1 | 44.4 / 44.4 |
