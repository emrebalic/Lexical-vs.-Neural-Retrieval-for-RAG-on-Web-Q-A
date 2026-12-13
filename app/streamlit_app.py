"""GUI entry point.

    .venv\\Scripts\\python -m streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Lexical vs. Neural Retrieval", layout="wide")

pages = [
    st.Page(str(ROOT / "app" / "page_dataset.py"), title="Dataset Manager", icon=":material/table_view:"),
    st.Page(str(ROOT / "app" / "page_workflow.py"), title="Workflow Runner & Agent Monitor",
            icon=":material/smart_toy:", default=True),
    st.Page(str(ROOT / "app" / "page_results.py"), title="Results & Analysis", icon=":material/bar_chart:"),
]
st.navigation(pages).run()
