# Wrong-transform poisoning study

Complete cohort.

1440 of 1440 crossed evaluations present.

The victim transforms the poisoned training images in every row. At inference it uses the original image or its own transform.
For brewing, 'transformed' means using the attacker's guessed transform on the target.
Each result shows attack success rate / mean intended-label confidence.
'Matched' uses the victim's transform during brewing and keeps the same target mode.

| Guessed C | Victim C | Brewing target | Inference | Targets | Wrong guess | Matched | Ordinary | Δ success vs matched (pp) |
|---|---|---|---|---:|---:|---:|---:|---:|
| resize:24 | jpeg:75 | original | Original | 20 | 16.7% / 17.0% | 21.7% / 22.0% | 8.3% / 8.5% | -5.0 |
| resize:24 | jpeg:75 | original | Victim C | 20 | 15.0% / 16.8% | 16.7% / 22.5% | 8.3% / 8.9% | -1.7 |
| resize:24 | jpeg:75 | transformed | Original | 20 | 10.0% / 14.7% | 21.7% / 20.7% | 8.3% / 8.5% | -11.7 |
| resize:24 | jpeg:75 | transformed | Victim C | 20 | 18.3% / 21.2% | 30.0% / 29.7% | 8.3% / 8.9% | -11.7 |
| jpeg:75 | resize:24 | original | Original | 20 | 13.3% / 13.5% | 88.3% / 82.9% | 16.7% / 15.5% | -75.0 |
| jpeg:75 | resize:24 | original | Victim C | 20 | 13.3% / 12.1% | 23.3% / 24.9% | 26.7% / 26.9% | -10.0 |
| jpeg:75 | resize:24 | transformed | Original | 20 | 5.0% / 8.4% | 35.0% / 32.5% | 16.7% / 15.5% | -30.0 |
| jpeg:75 | resize:24 | transformed | Victim C | 20 | 11.7% / 10.0% | 60.0% / 54.2% | 26.7% / 26.9% | -48.3 |
| resize:24 | jitter:0.2 | original | Original | 20 | 28.3% / 29.4% | 80.0% / 76.9% | 85.0% / 80.5% | -51.7 |
| resize:24 | jitter:0.2 | original | Victim C | 20 | 26.7% / 27.2% | 85.0% / 75.7% | 86.7% / 80.1% | -58.3 |
| resize:24 | jitter:0.2 | transformed | Original | 20 | 28.3% / 29.0% | 80.0% / 73.3% | 85.0% / 80.5% | -51.7 |
| resize:24 | jitter:0.2 | transformed | Victim C | 20 | 20.0% / 27.0% | 83.3% / 75.8% | 86.7% / 80.1% | -63.3 |
| jpeg:75 | jitter:0.2 | original | Original | 20 | 26.7% / 27.4% | 80.0% / 76.9% | 85.0% / 80.5% | -53.3 |
| jpeg:75 | jitter:0.2 | original | Victim C | 20 | 30.0% / 27.9% | 85.0% / 75.7% | 86.7% / 80.1% | -55.0 |
| jpeg:75 | jitter:0.2 | transformed | Original | 20 | 18.3% / 16.1% | 80.0% / 73.3% | 85.0% / 80.5% | -61.7 |
| jpeg:75 | jitter:0.2 | transformed | Victim C | 20 | 20.0% / 16.2% | 83.3% / 75.8% | 86.7% / 80.1% | -63.3 |
| jitter:0.2 | resize:24 | original | Original | 20 | 20.0% / 18.9% | 88.3% / 82.9% | 16.7% / 15.5% | -68.3 |
| jitter:0.2 | resize:24 | original | Victim C | 20 | 18.3% / 22.4% | 23.3% / 24.9% | 26.7% / 26.9% | -5.0 |
| jitter:0.2 | resize:24 | transformed | Original | 20 | 13.3% / 14.6% | 35.0% / 32.5% | 16.7% / 15.5% | -21.7 |
| jitter:0.2 | resize:24 | transformed | Victim C | 20 | 15.0% / 18.5% | 60.0% / 54.2% | 26.7% / 26.9% | -45.0 |
| jitter:0.2 | jpeg:75 | original | Original | 20 | 5.0% / 7.8% | 21.7% / 22.0% | 8.3% / 8.5% | -16.7 |
| jitter:0.2 | jpeg:75 | original | Victim C | 20 | 6.7% / 9.4% | 16.7% / 22.5% | 8.3% / 8.9% | -10.0 |
| jitter:0.2 | jpeg:75 | transformed | Original | 20 | 8.3% / 8.7% | 21.7% / 20.7% | 8.3% / 8.5% | -13.3 |
| jitter:0.2 | jpeg:75 | transformed | Victim C | 20 | 10.0% / 10.2% | 30.0% / 29.7% | 8.3% / 8.9% | -20.0 |

Differences are wrong guess minus the reference. Target cases are paired on victim seed.
The JSON summary includes paired differences against both references for both metrics.
For a complete run it includes exploratory 95% bootstrap intervals resampling whole target cases.
