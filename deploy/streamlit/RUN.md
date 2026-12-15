# FlyMind Clinical (Streamlit)

Run from the repo root so `src/` is importable:

    pip install -r deploy/streamlit/requirements.txt
    cp -r src deploy/streamlit/src
    FLYMIND_REPO=Pras13/flymind-clinical streamlit run deploy/streamlit/app.py

Weights are pulled from the Hugging Face model repo `Pras13/flymind-clinical`.
Set `FLYMIND_LOCAL=/path/to/weights` to use local files instead.
