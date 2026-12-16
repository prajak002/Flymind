# FlyBrain NLP Playground

Try FlyFormer (fly-connectome LM) and its transformer control on sentiment, summarisation, clinical specialty,
ICD-10 coding, similar-note search (FAISS) and a brain-activity view. Batch runs over a CSV.

    pip install -r deploy/playground/requirements.txt
    python deploy/playground/build_index.py            # once: assets/mts_index.npz (already built)
    FLYMIND_ACCESS_TOKEN=<token> streamlit run deploy/playground/app.py --server.port 8501

Weights come from the Hugging Face repo `Pras13/flymind-clinical` (`FLYMIND_LOCAL` for an offline folder).
Keep `FLYMIND_ACCESS_TOKEN` set whenever the port is reachable from outside (ngrok, a public port).
