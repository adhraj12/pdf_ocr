import streamlit as st
import os
import tempfile
import re
from fpdf import FPDF
from dotenv import load_dotenv
from ocr_engine import process_pdf
from rag_engine import process_and_store, query_database, reset_database, search_ocr_text
from generation import generate_answer_ai, generate_answer_non_ai, unload_llm
import time

load_dotenv() # Load variables from .env if it exists

st.set_page_config(page_title="Gen AI Study Assistant", page_icon="📚", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.source-box {
    background: #111827;
    border-left: 4px solid #6366f1;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.85em;
    margin-top: 10px;
    color: #d1d5db;
}
.confidence-high  { color: #22c55e; font-weight: 700; }
.confidence-medium{ color: #f59e0b; font-weight: 700; }
.confidence-low   { color: #ef4444; font-weight: 700; }

/* Paper page */
.paper-page {
    background: #ffffff;
    border-radius: 6px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.22), 0 0 0 1px rgba(0,0,0,0.07);
    padding: 28px 30px;
    margin-bottom: 22px;
    font-family: 'Georgia', serif;
    font-size: 0.82em;
    color: #1a1a1a;
    line-height: 1.8;
    white-space: pre-wrap;
    word-break: break-word;
    min-height: 100px;
    transition: box-shadow 0.2s;
}
.paper-page.highlighted {
    box-shadow: 0 0 0 3px #6366f1, 0 4px 20px rgba(99,102,241,0.3);
}
.paper-page mark {
    background: #fef08a;
    color: #1a1a1a;
    border-radius: 2px;
    padding: 0 2px;
}
.page-label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #6366f1;
    color: white;
    font-size: 0.7em;
    font-weight: 700;
    font-family: 'Inter', sans-serif;
    padding: 3px 12px;
    border-radius: 20px;
    margin-bottom: 8px;
    letter-spacing: 0.5px;
}
.page-label.jump-active {
    background: #f59e0b;
}
.no-text-warn { color: #9ca3af; font-style: italic; }

/* Taller scrollable page panel */
.scrollable-pages {
    height: calc(100vh - 200px);
    overflow-y: auto;
    overflow-x: hidden;
    padding-right: 4px;
    scroll-behavior: smooth;
}

/* Search results window — 4 items (~240px) then scroll */
.search-results-window {
    max-height: 252px;
    overflow-y: auto;
    overflow-x: hidden;
    border-radius: 8px;
    border: 1px solid #374151;
    background: #0f172a;
    padding: 4px 0;
    margin-bottom: 12px;
}
.search-hit {
    padding: 8px 12px;
    border-bottom: 1px solid #1e293b;
    font-size: 0.78em;
    color: #d1d5db;
    cursor: pointer;
    transition: background 0.15s;
}
.search-hit:last-child { border-bottom: none; }
.search-hit:hover { background: #1e293b; }
.search-hit a { color: inherit; text-decoration: none; display: block; }

/* RAG info table */
.rag-info {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 0.76em;
    color: #94a3b8;
    margin-bottom: 12px;
}
.rag-info b { color: #c7d2fe; }

.stat-row { display: flex; gap: 8px; margin-bottom: 12px; }
.stat-card {
    flex: 1; background: #1e293b; border-radius: 10px;
    padding: 10px 6px; text-align: center; border: 1px solid #334155;
}
.stat-num   { font-size: 1.3em; font-weight: 700; color: #a5b4fc; }
.stat-label { font-size: 0.62em; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
.panel-hdr  {
    font-size: 0.72em; font-weight: 600; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 1px;
    margin: 10px 0 6px; border-bottom: 1px solid #1e293b; padding-bottom: 5px;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────
for k, v in {
    "messages": [], "pdf_processed": False, "ocr_pages": {},
    "num_chunks": 0, "ocr_time": 0, "panel_open": False,
    "jump_page": None
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── LEFT SIDEBAR ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    ocr_model = st.radio("Select OCR Model", [
        "Surya OCR (Local)", "Qwen2-VL (Local, Slow)",
        "Google Cloud Vision (Fast ☁️)", "Mistral OCR (Best for Diagrams ☁️)"
    ])
    google_api_key = mistral_api_key = None
    if ocr_model == "Google Cloud Vision (Fast ☁️)":
        google_api_key = st.text_input("Google Vision API Key",
            value=os.environ.get("GOOGLE_VISION_API_KEY", ""), type="password")
    elif ocr_model == "Mistral OCR (Best for Diagrams ☁️)":
        mistral_api_key = st.text_input("Mistral API Key",
            value=os.environ.get("MISTRAL_API_KEY", ""), type="password")

    ocr_key = {"Surya OCR (Local)": "surya", "Qwen2-VL (Local, Slow)": "qwen",
               "Google Cloud Vision (Fast ☁️)": "google",
               "Mistral OCR (Best for Diagrams ☁️)": "mistral"}.get(ocr_model, "surya")

    answer_mode = st.radio("Answer Mode", [
        "AI (Qwen2.5-0.5B)", 
        "AI (Ollama: gemma)", 
        "Non-AI (Raw Context)"
    ])

    st.divider()
    st.header("📄 Upload Notes")
    uploaded_file = st.file_uploader("Upload Handwritten PDF Notes", type=["pdf"])

    if uploaded_file and not st.session_state.pdf_processed:
        if st.button("⚡ Process Document"):
            with st.spinner(f"Running OCR ({ocr_model})…"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                t0 = time.time()
                pages_dict = process_pdf(tmp_path, ocr_method=ocr_key,
                                         google_api_key=google_api_key,
                                         mistral_api_key=mistral_api_key)
                ocr_time = time.time() - t0
            with st.spinner("Building Vector Database…"):
                num_chunks = process_and_store(pages_dict)
            os.remove(tmp_path)
            st.session_state.update({
                "pdf_processed": True, "ocr_pages": pages_dict,
                "num_chunks": num_chunks, "ocr_time": ocr_time, "panel_open": True
            })
            st.success(f"✅ {num_chunks} chunks indexed.")

    if st.session_state.pdf_processed:
        if st.button("🔄 Reset & Upload New PDF"):
            reset_database()
            st.session_state.update({
                "pdf_processed": False, "ocr_pages": {}, "num_chunks": 0,
                "ocr_time": 0, "messages": [], "panel_open": False, "jump_page": None
            })
            unload_llm(); st.rerun()

    st.divider()
    if st.session_state.messages:
        def create_pdf_report():
            pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", size=12)
            pdf.cell(200, 10, txt="Study Session Report", ln=True, align='C'); pdf.ln(10)
            for msg in st.session_state.messages:
                role = "You: " if msg["role"] == "user" else "Assistant: "
                text = (role + msg["content"]).encode('latin-1','replace').decode('latin-1')
                pdf.multi_cell(0, 10, txt=text); pdf.ln(2)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                pdf.output(tmp.name)
                with open(tmp.name, "rb") as f: b = f.read()
            return b
        st.download_button("📥 Download Session (PDF)", data=create_pdf_report(),
                           file_name="study_session.pdf", mime="application/pdf")

# ── MAIN AREA ─────────────────────────────────────────────────
st.title("📚 Personal Study Assistant")
st.caption("Read → Search → Answer — strictly from your notes.")

if not st.session_state.pdf_processed:
    st.info("👈 Upload and process a PDF in the sidebar to begin.")
else:
    total_pages = len(st.session_state.ocr_pages)
    total_words = sum(len(t.split()) for t in st.session_state.ocr_pages.values())

    hcol, tcol = st.columns([5, 1])
    with hcol:
        st.caption(
            f"📄 **{total_pages}** pages · 🔤 **{total_words:,}** words · "
            f"⏱️ **{st.session_state.ocr_time:.1f}s** · "
            f"🗃️ **{st.session_state.num_chunks}** chunks"
        )
    with tcol:
        lbl = "📄 Hide" if st.session_state.panel_open else "📄 Notes"
        if st.button(lbl, use_container_width=True):
            st.session_state.panel_open = not st.session_state.panel_open
            st.rerun()

    # ── Column layout ─────────────────────────────────────────
    if st.session_state.panel_open:
        chat_col, panel_col = st.columns([3, 2], gap="large")
    else:
        chat_col = st.container()
        panel_col = None

    # ── RIGHT PANEL ───────────────────────────────────────────
    if panel_col:
        with panel_col:
            # Stats
            st.markdown('<div class="panel-hdr">📊 Document Stats</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="stat-row">
              <div class="stat-card"><div class="stat-num">{total_pages}</div><div class="stat-label">Pages</div></div>
              <div class="stat-card"><div class="stat-num">{total_words:,}</div><div class="stat-label">Words</div></div>
              <div class="stat-card"><div class="stat-num">{st.session_state.ocr_time:.1f}s</div><div class="stat-label">OCR Time</div></div>
            </div>""", unsafe_allow_html=True)

            # RAG workflow info
            st.markdown('<div class="panel-hdr">🗃️ RAG Workflow</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="rag-info">
              <b>Chunks:</b> {st.session_state.num_chunks} (200 chars, 60 overlap)<br>
              <b>Embedding:</b> all-MiniLM-L6-v2<br>
              <b>DB:</b> ChromaDB (local, cosine)<br>
              <b>Retrieval:</b> Top-4 semantic matches<br>
              <b>Answer Model:</b> {answer_mode}
            </div>""", unsafe_allow_html=True)

            # Search
            st.markdown('<div class="panel-hdr">🔍 Search in Notes</div>', unsafe_allow_html=True)
            search_query = st.text_input("", placeholder="Type keyword to search…",
                                         label_visibility="collapsed", key="ocr_search")

            jump_page = st.session_state.jump_page

            if search_query.strip():
                hits = search_ocr_text(st.session_state.ocr_pages, search_query.strip(), max_results=20)
                if hits:
                    # Scrollable window: shows ~4 results (~63px each), rest scroll
                    results_html = '<div class="search-results-window">'
                    for hit in hits:
                        snippet_safe = hit["snippet"].replace("<", "&lt;").replace(">", "&gt;")
                        # Restore the **bold** markdown as <b> tags
                        snippet_safe = re.sub(r'\*\*(.+?)\*\*', r'<b style="color:#f59e0b">\1</b>', snippet_safe)
                        results_html += (
                            f'<div class="search-hit">'
                            f'<span style="color:#a5b4fc;font-weight:700">Page {hit["page"]}</span> · '
                            f'{snippet_safe}'
                            f'</div>'
                        )
                    results_html += '</div>'
                    st.markdown(results_html, unsafe_allow_html=True)

                    # Clickable jump buttons (one per unique page)
                    seen = set()
                    jump_buttons = [h for h in hits if h["page"] not in seen and not seen.add(h["page"])]
                    if jump_buttons:
                        st.caption("Jump to page:")
                        btn_cols = st.columns(min(len(jump_buttons), 5))
                        for i, hit in enumerate(jump_buttons[:5]):
                            with btn_cols[i]:
                                if st.button(f"p.{hit['page']}", key=f"jump_{hit['page']}",
                                             use_container_width=True):
                                    st.session_state.jump_page = hit["page"]
                                    jump_page = hit["page"]
                                    st.rerun()
                else:
                    st.caption("No matches found.")

            # Page viewer
            st.markdown('<div class="panel-hdr">📄 Page Viewer</div>', unsafe_allow_html=True)

            def _highlight(text, query):
                if not query:
                    return text
                return re.sub(f"({re.escape(query)})", r"<mark>\1</mark>", text, flags=re.IGNORECASE)

            pages_html = ""
            for page_num, text in sorted(st.session_state.ocr_pages.items()):
                content = text.strip() if text.strip() else None
                body = _highlight(content, search_query.strip() if search_query else "") if content else \
                       '<span class="no-text-warn">⚠️ No text detected.</span>'
                is_jump = (jump_page == page_num)
                label_class = "page-label jump-active" if is_jump else "page-label"
                page_class = "paper-page highlighted" if is_jump else "paper-page"
                pages_html += (
                    f'<div id="page-anchor-{page_num}">'
                    f'<div class="{label_class}">{"👉 " if is_jump else ""}📄 Page {page_num}</div>'
                    f'<div class="{page_class}">{body}</div>'
                    f'</div>'
                )

            st.markdown(
                f'<div class="scrollable-pages" id="page-scroll-container">{pages_html}</div>',
                unsafe_allow_html=True
            )

            # JS scroll to the jump target
            if jump_page is not None:
                st.components.v1.html(f"""
                <script>
                  (function() {{
                    var el = window.parent.document.getElementById('page-anchor-{jump_page}');
                    if (el) el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                  }})();
                </script>
                """, height=0)

    # ── CHAT MESSAGES ─────────────────────────────────────────
    with chat_col:
        st.subheader("💬 Ask Questions About Your Notes")
        st.caption("💡 Answers come strictly from your notes — nothing is made up.")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message:
                    st.markdown(message["sources"], unsafe_allow_html=True)

        # ── CHAT INPUT — inside chat_col so it doesn't cross into the right panel ──
        if st.session_state.pdf_processed:
            st.markdown("<br><br><br>", unsafe_allow_html=True) # spacer for input
            prompt = st.chat_input("Ask a question about your notes…")
            if prompt:
                st.session_state.messages.append({"role": "user", "content": prompt})

                # STEP 1: SEARCH
                context = query_database(prompt, n_results=4)

                # STEP 2: GENERATE ANSWER
                if answer_mode.startswith("AI"):
                    response_text = generate_answer_ai(prompt, st.session_state.messages, context, model_choice=answer_mode)
                else:
                    response_text = generate_answer_non_ai(prompt, context)

                # STEP 3: FORMAT SOURCES
                sources_html = ""
                if context:
                    sources_html = "<div class='source-box'><strong>📚 Found in your notes:</strong>"
                    for res in context:
                        conf = res['confidence']
                        cls = "confidence-high" if conf >= 70 else ("confidence-medium" if conf >= 40 else "confidence-low")
                        snippet = res['text'][:150].replace('\n', ' ').strip()
                        if len(res['text']) > 150: snippet += "…"
                        sources_html += (
                            f"<br><br>📌 <b>Page {res['page']}</b> "
                            f"<span class='{cls}'>(Match: {conf}%)</span><br>"
                            f"<i style='color:#9ca3af'>&ldquo;{snippet}&rdquo;</i>"
                        )
                    sources_html += "</div>"

                msg = {"role": "assistant", "content": response_text}
                if sources_html: msg["sources"] = sources_html
                st.session_state.messages.append(msg)
                st.rerun()
