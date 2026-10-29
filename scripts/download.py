"""To use this script accept competition rules and use the Kaggle API.
See:
https://www.kaggle.com/docs/api#auth
and:
https://www.kaggle.com/c/prostate-cancer-grade-assessment/

Use this command to set the path.
KAGGLEHUB_CACHE=path uv run python scripts/download.py
"""
import kagglehub

path = kagglehub.competition_download('prostate-cancer-grade-assessment')

print("Path to competition files:", path)