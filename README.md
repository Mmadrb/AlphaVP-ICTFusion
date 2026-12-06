# Alpha VP-ICT Fusion

Streamlit dashboard combining volume profile, order-flow proxies, and ICT/SMC-inspired filters for educational market analysis.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app creates `alpha_vp_ict_v32.db` next to `app.py` on first run. Set `ALPHA_VP_DB` to use another SQLite path. Database files are intentionally ignored by Git because they contain local journal data.

## Test

```bash
python -m unittest discover -s tests -v
```

Market data is fetched from the selected CCXT exchange, with Yahoo Finance fallback. Order-flow metrics are OHLCV-derived proxies and are not a substitute for tick-level footprint data. This software is for educational use only and is not financial advice.
