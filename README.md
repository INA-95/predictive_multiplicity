# Predictive Multiplicity in Classification

**The Roles of Model Class, Feature Availability, and Label Noise**

Sowmya Mambakkam and In A Park · [Read the manuscript](paper/main.pdf)

Predictive multiplicity occurs when classifiers with similar accuracy make different predictions for the same cases. This study enumerates distinct prediction patterns in synthetic experiments and a preprocessed COMPAS rearrest sample. For each setting, it compares patterns within a specified accuracy tolerance of a highest-accuracy reference. **Ambiguity** is the share of cases where any candidate differs from the reference. **Discrepancy** is the largest share on which a single candidate differs from it.

## Main findings

- **Model class.** On XOR, switching from linear classifiers to decision trees of depth at most two reduced the number of optimal prediction patterns from four to one.
- **Feature availability.** Withholding the label-determining feature in a synthetic experiment produced two optimal patterns that disagreed on 40% of cases.
- **Label noise.** Random label flips broke accuracy ties and reduced ambiguity among exactly optimal synthetic patterns. In COMPAS, replacing each feature group's labels with its majority label and then flipping 45% of all labels yielded 5.53% mean ambiguity at a 0.5 percentage-point tolerance with the prior-offense indicator included.
- **COMPAS feature masking.** With recorded labels, adding the prior-offense indicator increased best in-sample accuracy from 58.07% to 59.95%. At a tolerance of 0.5 percentage points from each condition's optimum, ambiguity rose from 1.04% to 53.09%. A group of 3,213 cases with identical inputs and nearly balanced labels accounted for most of the disagreement.
- **Model selection.** With the prior-offense indicator included, false positive rate caps of 10%, 20%, and 30% all selected the same pattern. Relative to the unconstrained optimum, accuracy fell by 0.47 percentage points, the false positive rate fell from 55.75% to 8.42%, and the false negative rate rose from 21.25% to 78.96%.

## Reproduce the experiments

From the repository root, install the Python dependencies.

```sh
python -m pip install notebook numpy pandas matplotlib
```

| Manuscript sections | Entry point |
| --- | --- |
| 4.1–4.2 · Synthetic model class and feature withholding | [Experiment notebook](notebook/inspect_data.ipynb) |
| 4.3 · Synthetic label noise | [Label-noise script](label_noise_code/label_noise_exact.py) |
| 5.1 and 5.4 · COMPAS feature masking and false positive rate caps | [Experiment notebook](notebook/inspect_data.ipynb) |
| 5.2–5.3 · COMPAS group margins and label-noise experiments | [Label-noise script](label_noise_code/label_noise_exact.py) |

Start Jupyter with `jupyter notebook`, open `notebook/inspect_data.ipynb`, and restart the kernel and run all cells. The notebook includes saved outputs from Python 3.8.3 and pandas 1.4.0.

Run the label-noise experiments using the five seeds specified in the manuscript.

```sh
python label_noise_code/label_noise_exact.py --seeds 5 --out results
```

Both entry points use the included [preprocessed COMPAS data](data/compas_arrest_processed.csv). The script writes the following files to `results/`.

| Experiment | Outputs |
| --- | --- |
| Synthetic label flips | `synthetic_noise.csv`, `fig_synthetic_noise.png` |
| COMPAS group margins and label flips | `compas_groups.csv`, `compas_effective_noise.csv`, `compas_reinject.csv`, `fig_compas_reinject.png` |
