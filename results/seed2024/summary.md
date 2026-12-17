# H5: rank classification vs greedy generation (test split, %)

| Model | lambda | Rank-classification acc (paper's metric) | Generation exact-match acc | Generation nearest-choice acc | Valid-answer rate | Empty | Repetitive |
|---|---|---|---|---|---|---|---|
| pretrained |  | 53.1 | 0.0 | 45.7 | 0.0 | 0.1 | 5.7 |
| finetuned |  | 80.9 | 80.7 | 80.8 | 99.8 | 0.0 | 0.0 |
| average |  | 64.4 | 36.1 | 59.8 | 57.8 | 0.3 | 0.0 |
| task_arithmetic | 0.4 | 75.5 | 65.7 | 72.6 | 85.1 | 0.0 | 0.0 |
| task_arithmetic (lambda chosen by generation) | 0.3 | 73.4 | 69.8 | 72.7 | 93.8 | 0.0 | 0.0 |
| ties | 1.9 | 76.7 | 53.2 | 66.8 | 68.6 | 0.0 | 0.0 |
| ties (lambda chosen by generation) | 1.2 | 76.0 | 65.3 | 72.5 | 84.1 | 0.0 | 0.0 |

## Per task (rank / generation exact)

| Model | paws | qasc | quartz | story_cloze | wiki_qa | winogrande | wsc |
|---|---|---|---|---|---|---|---|
| pretrained | 50.0 / 0.0 | 35.8 / 0.0 | 53.1 / 0.0 | 48.1 / 0.0 | 76.2 / 0.0 | 50.3 / 0.0 | 58.3 / 0.0 |
| finetuned | 94.1 / 94.1 | 98.0 / 97.8 | 82.0 / 81.5 | 83.2 / 82.6 | 95.5 / 95.6 | 61.9 / 61.7 | 51.4 / 51.4 |
| average | 67.1 / 9.7 | 81.9 / 67.2 | 60.1 / 46.2 | 49.2 / 26.2 | 94.8 / 22.6 | 50.4 / 33.4 | 47.2 / 47.2 |
| task_arithmetic | 78.5 / 78.2 | 92.3 / 81.4 | 68.8 / 45.0 | 75.3 / 45.5 | 95.3 / 95.3 | 55.9 / 51.8 | 62.5 / 62.5 |
| task_arithmetic (lambda chosen by generation) | 77.2 / 72.7 | 93.1 / 85.3 | 67.3 / 59.2 | 70.5 / 67.3 | 95.2 / 94.4 | 52.1 / 51.6 | 58.3 / 58.3 |
| ties | 86.7 / 86.6 | 89.3 / 63.5 | 71.9 / 8.4 | 78.4 / 7.4 | 85.5 / 85.5 | 59.7 / 55.8 | 65.3 / 65.3 |
| ties (lambda chosen by generation) | 84.0 / 81.8 | 93.6 / 84.3 | 72.8 / 49.7 | 73.4 / 43.0 | 90.0 / 87.4 | 56.0 / 50.9 | 62.5 / 59.7 |
