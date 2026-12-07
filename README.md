# Predictive Multiplicity

The [experiment notebook](notebook/inspect_data.ipynb) reproduces the synthetic and COMPAS analyses in the [manuscript](paper/main.pdf). The preprocessed COMPAS input is included at `data/compas_arrest_processed.csv`.

## Reproduce the results

Install Jupyter Notebook and pandas in a Python environment:

```sh
python -m pip install notebook pandas
jupyter notebook
```

Open `notebook/inspect_data.ipynb` and choose **Restart Kernel and Run All Cells**. The submitted notebook includes the saved outputs from a complete run with Python 3.8.3 and pandas 1.4.0.

| Manuscript section | Notebook results |
| --- | --- |
| 4.1 Changing the Model Class | Optimal XOR prediction patterns and disagreement by model class |
| 4.2 Withholding a Relevant Feature | Accuracy and disagreement with and without the label-determining feature |
| 5.2 Experimental Results | COMPAS accuracy, pattern counts, and disagreement by accuracy tolerance |
| 5.3 Model Selection Under False Positive Rate Caps | Accuracy, error rates, and prediction changes for each FPR cap |
