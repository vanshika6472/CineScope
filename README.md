# CineScope — Movie Analytics & Revenue Prediction

An interactive Streamlit portfolio app built from the supplied CineScope cleaned movie dataset, cleaning log, evaluation results, and saved Random Forest regression pipeline.

## Features
- Sidebar filters for release year, primary genre, rating, and title search
- Analytics charts for genre, release year, budget/revenue, and ratings
- Movie explorer with sorting and details
- Revenue estimation using the saved model
- Model evaluation dashboard and cleaning log
- CSV export of the filtered records

## Run locally

Use Python 3.10–3.12 (recommended) in a virtual environment. The saved model was serialized with scikit-learn 1.6.1, so the matching version is pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\\Scripts\\activate   # Windows
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep all four supplied data/model files in the same folder as `app.py`:
- `CineScope_cleaned.csv`
- `CineScope_cleaning_log.csv`
- `CineScope_model_evaluation.csv`
- `CineScope_revenue_model.joblib`

## Important model note
The model is a regression pipeline that estimates revenue. The supplied evaluation file reports R², MAE, and RMSE; these are regression metrics, not classification accuracy. Treat estimates as exploratory, especially for future release years.

## Deploy to Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Deploy. Keep the dataset and model file in the repository, or update the app to load them from an appropriate storage location.
