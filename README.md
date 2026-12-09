# Canonical Correlation Analysis — Educational Web App

Flask application to learn and apply **Canonical Correlation Analysis (CCA)**: data upload or synthetic data generation,
canonical correlations, significance tests and interactive charts, with step-by-step theory.

## Structure
| Path | Description |
|---|---|
| `app.py` | Flask app and routes |
| `utils/canonical_analysis.py` | CCA (scikit-learn) and statistical tests (SciPy) |
| `utils/data_generator.py` | Synthetic example data |
| `utils/visualizations.py` | Plotly / Matplotlib charts |
| `utils/educational_content.py` | Step-by-step theory |
| `templates/` | Bootstrap 5 HTML views |

## Run
```bash
pip install -r requirements.txt
export SECRET_KEY="a-long-random-key"   # optional locally
python app.py
```

## Stack
Python · Flask · scikit-learn · SciPy · Plotly · Bootstrap

---
*Code comments, notebooks and reports are in Spanish. Spanish documentation: [README.es.md](README.es.md).*
