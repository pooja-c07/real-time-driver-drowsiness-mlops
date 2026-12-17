\# ANOVA Feature Analysis



\## Objective

To evaluate whether EAR, MAR, Pitch and Score differ significantly across Alert, Mild Fatigue and Severe Fatigue classes.



\## Methodology

\- Dataset: 5,000 sequences.

\- Each sequence contains 30 frames and 4 features.

\- The mean of each feature across the 30 frames was calculated.

\- One-way ANOVA was performed across the three fatigue classes.

\- Eta-squared was calculated to estimate effect size.

\- Significance threshold: 0.05.



\## Results



| Feature | F-statistic | Eta-squared | Result |

|---|---:|---:|---|

| EAR | 208831.92 | 0.9882 | Significant |

| MAR | 242231.24 | 0.9898 | Significant |

| Pitch | 135772.04 | 0.9819 | Significant |

| Score | 446078.65 | 0.9944 | Significant |



\## Observations

All four features showed statistically significant differences between the three fatigue classes in the available dataset.



Score had the largest observed effect size, followed by MAR, EAR and Pitch.



\## Limitation

The original sequence-generation process is unavailable. Since sequences may be related or overlapping, the results should be interpreted cautiously. Statistical significance does not establish independent predictive importance or generalization to unseen drivers.



\## Output

Results are saved in `docs/anova\_results.csv`.

