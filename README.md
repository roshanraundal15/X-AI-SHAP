# XAI Exploiter: SHAP component

A Python package that explains what a machine learning model based its predictions on, using SHAP. It works from Python, the command line or a Streamlit dashboard.

This is my part of a four-person final-year project at the University of Mumbai. The team's combined library is published on PyPI as [expliRL](https://pypi.org/project/explirl/).

| One prediction | Whole model |
| --- | --- |
| ![Waterfall plot](example_waterfall.png) | ![Summary plot](example_summary.png) |

## What it does

- Explains a single prediction, or feature importance across a dataset.
- Picks the SHAP explainer to suit the model: a fast one for tree models, a general one for the rest.
- Draws waterfall, summary, importance, dependence and decision plots.
- Compares explanations from several models.
- Writes an HTML report.

## Install

```bash
git clone https://github.com/roshanraundal15/X-AI-SHAP.git
cd X-AI-SHAP
pip install -r requirements.txt
pip install -e .
```

## Use it in Python

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from xai_exploiter import SHAPExplainer, SHAPVisualizer

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
model = RandomForestClassifier(random_state=42).fit(X, y)

explainer = SHAPExplainer(model, X)
explanation = explainer.explain_instance(X[0:1])

SHAPVisualizer().waterfall_plot(explanation)
```

`examples/example_usage.py` has a longer example.

## Use it from the command line

```bash
shap-xai explain-instance -m model.pkl -d data.csv -i 5
shap-xai analyze-global   -m model.pkl -d data.csv --generate-report
shap-xai dependence       -m model.pkl -d data.csv -f 2
shap-xai dashboard        -m model.pkl -d data.csv
```

Run `shap-xai --help` for every option. Only load model files you trust, because pickle files can run code.

## Project structure

```text
xai_exploiter/shap_explainer.py   Explanations
xai_exploiter/visualizations.py   Plots and HTML report
xai_exploiter/cli.py              Command line tool
dashboard/streamlit_app.py        Dashboard
examples/                         Example script and sample model
```

## Known gaps

- `tests/test_shap.py` is empty, so there are no automated tests yet.
- For models that are not tree-based, use a small background sample, because the general explainer is slow.

## Team

Roshan Raundal (SHAP component), Karan Panchal, Faizal Shaikh and Soham Parag Pethkar. Guide: Prof. D. S. Khachane.
