import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import requests
import json

# Keep model and tokenizer in memory during chat sessions to avoid reloading on every message
_model = None
_tokenizer = None
_current_model_id = None

def get_llm(model_choice="AI (Qwen2.5-0.5B)"):
    global _model, _tokenizer, _current_model_id
    
    # We only load HuggingFace models if NOT using Ollama
    if "Ollama" in model_choice:
        # For Ollama we don't load anything into VRAM via transformers
        if _model is not None:
            unload_llm()
        return None, None
        
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        
    # If the user switched models, unload the old one first to save VRAM
    if _model is not None and _current_model_id != model_id:
        unload_llm()
        
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _tokenizer = AutoTokenizer.from_pretrained(model_id)
        _model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype="auto", 
            device_map="auto"
        )
        _current_model_id = model_id
        
    return _model, _tokenizer

def unload_llm():
    """Unloads the LLM to free VRAM for OCR if needed later."""
    global _model, _tokenizer, _current_model_id
    if _model is not None:
        del _model
        del _tokenizer
        _model = None
        _tokenizer = None
        _current_model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def generate_answer_ai(query, chat_history, context_results, model_choice="AI (Qwen2.5-0.5B)"):
    """
    Generates an answer using the local LLM model based strictly on context.
    chat_history: list of dicts [{'role': 'user', 'content': '...'}, {'role': 'assistant', 'content': '...'}]
    context_results: list of dicts from rag_engine
    """
    if not context_results:
        return "I don't have enough information in the notes to answer this."

    model, tokenizer = get_llm(model_choice)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Format context clearly labeled as the ONLY source of truth
    context_text = "\n\n".join([
        f"[Page {res['page']}]: {res['text']}"
        for res in context_results
    ])

    if "Gemma" in model_choice or "Ollama" in model_choice:
        # Gemma specifically needs a very rigid constraint but without negative phrasing 
        # that confuses it into truncating answers.
        system_prompt = (
            "provide answer on the content provided below. Use this text to write answers, do not write outside this text.\n\n"
            "=== PROVIDED TEXT ===\n"
            f"{context_text}\n"
            "=== END OF PROVIDED TEXT ===\n\n"
            "If the answer is not contained in the text above, output exactly: 'The notes do not mention this.'"
        )
    else:
        # Strict system prompt: context is embedded directly so model can't ignore it
        system_prompt = (
            "You are a helpful study assistant. Your job is to answer the user's question "
            "using ONLY the information provided in the NOTES below.\n\n"
            "=== NOTES ===\n"
            f"{context_text}\n"
            "=== END OF NOTES ===\n\n"
            "Instructions:\n"
            "1. Write a clear, comprehensive answer based purely on the details found in the NOTES.\n"
            "2. Do NOT mention the phrase 'the notes say' or 'according to the notes'. Just give the answer directly.\n"
            "3. If the NOTES do not contain the answer, say EXACTLY: 'The notes do not mention this.'"
        )

    messages = [{"role": "system", "content": system_prompt}]

    # Add recent chat history (last 2 turns only)
    recent_history = chat_history[-4:] if len(chat_history) > 4 else chat_history
    for msg in recent_history:
        if msg["role"] in ["user", "assistant"]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": query})

    if "Ollama" in model_choice:
        # Ollama API request
        try:
            response = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": "gemma3:1b", # Using the exact tag installed locally
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.1
                    }
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except Exception as e:
            return f"❌ **Ollama Connection Error:** Ensure Ollama is running and the model is installed (`ollama run gemma`).\n\nDetails: {str(e)}"

    else:
        # Local HuggingFace Transformers logic
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=300,
            temperature=0.1,   # Very low — factual, not creative
            do_sample=True,
            repetition_penalty=1.1,
        )

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response


def generate_answer_non_ai(query, context_results):
    """
    Returns a well-structured answer grounded strictly in the retrieved note chunks.
    Shows which page each answer comes from. Never adds information outside the notes.
    """
    if not context_results:
        return (
            "❌ **I don't have enough information.**\n\n"
            "The notes I have access to don't appear to contain a relevant answer "
            "to your question. Try rephrasing, or check that the correct PDF was processed."
        )

    # Deduplicate by page — keep highest-confidence chunk per page
    seen_pages = {}
    for res in context_results:
        page = res['page']
        if page not in seen_pages or res['confidence'] > seen_pages[page]['confidence']:
            seen_pages[page] = res

    # Sort by confidence descending
    sorted_results = sorted(seen_pages.values(), key=lambda x: x['confidence'], reverse=True)

    lines = [f"**Based on your notes, here is what I found about:** *{query}*\n"]

    for i, res in enumerate(sorted_results, 1):
        page    = res['page']
        text    = res['text'].strip()
        conf    = res['confidence']

        if conf >= 70:
            badge = "🟢"
        elif conf >= 40:
            badge = "🟡"
        else:
            badge = "🔴"

        lines.append(f"---\n{badge} **Page {page}** *(relevance: {conf:.0f}%)*\n")
        lines.append(f"> {text}\n")

    lines.append(
        "\n---\n"
        "*📌 All information above comes directly from your uploaded notes. "
        "Nothing has been added or inferred beyond what is written.*"
    )

    return "\n".join(lines)

