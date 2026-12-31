# Upstox Professional Options Research Dashboard

A responsive Streamlit research prototype for NIFTY/BANKNIFTY. Includes technical indicators, rule-based Ask AI explanations, Upstox option-chain snapshots, exchange status/holidays, and **manual** simulated paper trades. No real orders are submitted.

## Deploy on Streamlit Community Cloud

1. Create a **private** GitHub repository, e.g. `santy2026-coder/upstox-ai-dashboard`.
2. Upload `app.py`, `requirements.txt`, `.gitignore` and this README to repository root.
3. Visit https://share.streamlit.io/ and select **Create app** > **Deploy from GitHub**. Select the repository, branch `main`, and main file `app.py`.
4. In **Advanced settings / Secrets**, set the following (replace the example password with your own strong password):

```toml
APP_USERNAME = "santosh"
APP_PASSWORD = "REPLACE_WITH_A_LONG_UNIQUE_PASSWORD"
```

5. Deploy. Streamlit Cloud will provide a public HTTPS URL that works on desktop and mobile browsers. The login gate is app-level; use private repository and a strong password. For stronger authentication use a managed identity provider.
6. After deployment, **do not** put Upstox API keys, tokens or passwords in GitHub or chat. The Upstox access token can be entered in the app for a read-only snapshot during that session. Avoid using a shared app for sensitive trading tokens.

## Run locally

```bash
pip install -r requirements.txt
mkdir -p .streamlit
```

Create `.streamlit/secrets.toml` with the same two secrets above. Then:

```bash
streamlit run app.py
```

## Limitations

- Market outlook is rules-based, not a trained self-learning AI model; indicators do not guarantee profit.
- The index candle source is synthetic demo data or user-uploaded CSV. Upstox option-chain snapshots are **not** automatically connected to index candle signals or paper execution.
- Paper trades require manually entered premiums, have no automatic SL/target execution, and session data may be lost on restart.
- Market status/holiday data refreshes only when the user presses the button.
- ADR requires multiple complete trading days of data; a single day of candles cannot yield a valid ADR(14).
- No real-money broker order endpoint is used. Production-grade auth, persistent storage, streaming, testing and regulatory checks are future work.
