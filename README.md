# Gen AI Hackathon 2026 - Document Intelligence Track
## Personal Study Assistant

A completely offline, local RAG application that reads handwritten PDF notes and answers questions using AI!

### Features
* **OCR Integration**: Choose between Surya OCR or Qwen2-VL for accurate handwriting extraction.
* **Vector Database**: Uses a local, persistent ChromaDB instance with `sentence-transformers/all-MiniLM-L6-v2` embeddings for lightning-fast semantic search.
* **VRAM Management**: Aggressively unloads Vision models (`torch.cuda.empty_cache()` and `del` references) before loading the chat LLM to prevent VRAM explosion on 8GB cards!
* **Answer Generation**: Uses `Qwen/Qwen2.5-0.5B-Instruct` for AI answers and provides a fallback Non-AI mode.
* **Confidence Scores**: Calculates confidence percentage based on ChromaDB cosine distance space.
* **PDF Reports**: Export your chat session via the download button!

### Setup Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

3. **Usage**:
   - The first time it runs, it will download the models from Hugging Face into your cache (might take a few minutes depending on your internet). Subsequent runs are 100% offline.
   - Configure your preferred OCR and Answer mode in the left sidebar.
   - Upload your handwritten PDF.
   - Click **Process Document**. Wait for the OCR to finish. The app will notify you when it has unloaded the vision model and spun up the DB.
   - Start chatting!

### Project Structure
- `app.py`: Streamlit frontend, chat loop, session memory, and PDF export.
- `ocr_engine.py`: PyMuPDF image extraction, Surya/Qwen Vision integration, and VRAM cleanup logic.
- `rag_engine.py`: Chunking, LangChain splitting, embeddings, and ChromaDB persistence.
- `generation.py`: Qwen2.5 initialization, chat history injection, and fallback strict-context generation.
