# Alloy tensile strength estimator
Educational Streamlit app (synthetic data, not a validated material law). Valid for 150-350 C, 1-8 h, 1-5 %.

## Run locally
    python -m venv venv
    venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Upload all files in this folder to a public GitHub repository (top level).
2. At share.streamlit.io choose Create app, select the repo, branch main, file app.py.
3. In Advanced settings choose Python 3.12, then Deploy.
