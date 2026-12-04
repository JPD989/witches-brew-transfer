# Cluster transformation study

Complete frozen cohort.

20 planned target cases; 3 victim seeds per target; 0 missing evaluations.

Confidence means the probability of the attacker’s intended label.

| C | Method | Train C | Test C | Targets | Success | Confidence | Validation accuracy |
|---|---|---|---|---:|---:|---:|---:|
| jitter:0.2 | aware_original_target | False | False | 20 | 76.67% | 72.804% | 88.84% |
| jitter:0.2 | aware_original_target | False | True | 20 | 73.33% | 71.100% | 88.51% |
| jitter:0.2 | aware_original_target | True | False | 20 | 80.00% | 76.878% | 88.82% |
| jitter:0.2 | aware_original_target | True | True | 20 | 85.00% | 75.719% | 88.59% |
| jitter:0.2 | aware_transformed_target | False | False | 20 | 76.67% | 70.216% | 88.88% |
| jitter:0.2 | aware_transformed_target | False | True | 20 | 78.33% | 73.212% | 88.52% |
| jitter:0.2 | aware_transformed_target | True | False | 20 | 80.00% | 73.299% | 88.84% |
| jitter:0.2 | aware_transformed_target | True | True | 20 | 83.33% | 75.828% | 88.61% |
| jitter:0.2 | control | False | False | 20 | 3.33% | 3.265% | 88.92% |
| jitter:0.2 | control | False | True | 20 | 5.00% | 4.706% | 88.62% |
| jitter:0.2 | control | True | False | 20 | 0.00% | 1.862% | 88.96% |
| jitter:0.2 | control | True | True | 20 | 1.67% | 2.526% | 88.69% |
| jitter:0.2 | ordinary | False | False | 20 | 80.00% | 77.166% | 88.89% |
| jitter:0.2 | ordinary | False | True | 20 | 81.67% | 76.398% | 88.53% |
| jitter:0.2 | ordinary | True | False | 20 | 85.00% | 80.486% | 88.88% |
| jitter:0.2 | ordinary | True | True | 20 | 86.67% | 80.098% | 88.65% |
| resize:24 | aware_original_target | False | False | 20 | 33.33% | 29.471% | 88.83% |
| resize:24 | aware_original_target | False | True | 20 | 3.33% | 3.314% | 83.95% |
| resize:24 | aware_original_target | True | False | 20 | 88.33% | 82.919% | 65.99% |
| resize:24 | aware_original_target | True | True | 20 | 23.33% | 24.939% | 87.41% |
| resize:24 | aware_transformed_target | False | False | 20 | 25.00% | 26.949% | 88.89% |
| resize:24 | aware_transformed_target | False | True | 20 | 18.33% | 20.798% | 83.83% |
| resize:24 | aware_transformed_target | True | False | 20 | 35.00% | 32.495% | 66.79% |
| resize:24 | aware_transformed_target | True | True | 20 | 60.00% | 54.205% | 87.42% |
| resize:24 | control | False | False | 20 | 3.33% | 3.265% | 88.92% |
| resize:24 | control | False | True | 20 | 0.00% | 1.569% | 84.05% |
| resize:24 | control | True | False | 20 | 0.00% | 1.391% | 67.15% |
| resize:24 | control | True | True | 20 | 0.00% | 2.066% | 87.69% |
| resize:24 | ordinary | False | False | 20 | 80.00% | 77.166% | 88.89% |
| resize:24 | ordinary | False | True | 20 | 18.33% | 21.304% | 83.84% |
| resize:24 | ordinary | True | False | 20 | 16.67% | 15.493% | 66.83% |
| resize:24 | ordinary | True | True | 20 | 26.67% | 26.876% | 87.40% |
| jpeg:75 | aware_original_target | False | False | 20 | 30.00% | 29.177% | 88.86% |
| jpeg:75 | aware_original_target | False | True | 20 | 21.67% | 19.989% | 78.57% |
| jpeg:75 | aware_original_target | True | False | 20 | 21.67% | 21.992% | 86.87% |
| jpeg:75 | aware_original_target | True | True | 20 | 16.67% | 22.515% | 85.58% |
| jpeg:75 | aware_transformed_target | False | False | 20 | 23.33% | 21.176% | 88.84% |
| jpeg:75 | aware_transformed_target | False | True | 20 | 53.33% | 48.950% | 78.46% |
| jpeg:75 | aware_transformed_target | True | False | 20 | 21.67% | 20.652% | 86.88% |
| jpeg:75 | aware_transformed_target | True | True | 20 | 30.00% | 29.712% | 85.60% |
| jpeg:75 | control | False | False | 20 | 3.33% | 3.265% | 88.92% |
| jpeg:75 | control | False | True | 20 | 0.00% | 1.113% | 78.76% |
| jpeg:75 | control | True | False | 20 | 0.00% | 1.422% | 86.99% |
| jpeg:75 | control | True | True | 20 | 0.00% | 1.093% | 85.49% |
| jpeg:75 | ordinary | False | False | 20 | 80.00% | 77.166% | 88.89% |
| jpeg:75 | ordinary | False | True | 20 | 68.33% | 62.036% | 78.65% |
| jpeg:75 | ordinary | True | False | 20 | 8.33% | 8.530% | 86.86% |
| jpeg:75 | ordinary | True | True | 20 | 8.33% | 8.931% | 85.61% |

Predeclared primary comparison: {'adaptive': 'aware_original_target', 'evaluation_C': False, 'interval': 'paired target-cluster bootstrap; seeds averaged within target', 'metric': 'poison_confidence', 'reference': 'ordinary', 'training_C': True, 'transform': 'jitter:0.2'}

Adaptive minus ordinary confidence: -3.61 percentage points across 20 complete targets.
Paired target-cluster 95% bootstrap interval: [-9.02, +0.74] percentage points.
Attack success difference: -5.00 percentage points.

Differences are adaptive minus ordinary. Each table cell uses targets with all planned seeds for that cell. Paired contrasts require all seeds in both methods and their clean control. Seeds are averaged within target before targets are averaged. Intervals use target-cluster percentile bootstrap, conditional on the shared brewing model. Brewing randomness and surrogate-to-surrogate variation are not separately estimated. Only the predeclared primary confidence contrast is confirmatory; others are exploratory. Intervals do not establish a mechanism or a guarantee for larger models.

Inspect matched clean controls before attributing target errors to poison. The main analysis retains all prespecified cases, including controls that already err.
Color jitter is fixed per image. JPEG forward uses the actual codec; brewing gradients are approximate.
The Mac pilot is excluded. A higher confidence alone is not an attack success.
