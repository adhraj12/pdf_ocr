import fitz  # PyMuPDF
from PIL import Image
import torch
import gc
import io
import base64
import requests

def pdf_to_images(pdf_path):
    """Convert PDF pages to PIL Images, returning {page_num: Image}."""
    doc = fitz.open(pdf_path)
    images = {}
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=200) # Good balance for OCR
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images[page_num + 1] = img
    return images

def extract_text_surya(images_dict):
    """Extract text from a dict of images using Surya OCR."""
    from surya.common.surya.schema import TaskNames
    from surya.detection import DetectionPredictor
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor

    foundation_predictor = FoundationPredictor()
    det_predictor = DetectionPredictor()
    rec_predictor = RecognitionPredictor(foundation_predictor)

    extracted_text = {}
    page_nums = list(images_dict.keys())
    imgs = list(images_dict.values())
    task_names = [TaskNames.ocr_with_boxes] * len(imgs)

    predictions = rec_predictor(
        imgs,
        task_names=task_names,
        det_predictor=det_predictor
    )

    for i, pred in enumerate(predictions):
        page_text = "\n".join([line.text for line in pred.text_lines])
        extracted_text[page_nums[i]] = page_text

    # CRITICAL: VRAM CLEARING
    del foundation_predictor, det_predictor, rec_predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return extracted_text


def extract_text_google_vision(images_dict, api_key):
    """
    Extract text using Google Cloud Vision API (DOCUMENT_TEXT_DETECTION).
    Optimized for dense text and handwriting. Fast, cloud-based.
    No extra pip packages needed — uses REST API via requests + base64.
    """
    url = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"
    extracted_text = {}

    for page_num, img in images_dict.items():
        # Convert PIL image to PNG bytes → base64
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        payload = {
            "requests": [
                {
                    "image": {"content": img_base64},
                    "features": [{"type": "DOCUMENT_TEXT_DETECTION"}]
                }
            ]
        }

        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        text = ""
        responses = result.get("responses", [])
        if responses:
            full_text_annotation = responses[0].get("fullTextAnnotation", {})
            text = full_text_annotation.get("text", "")
            if not text:
                # Fallback: use plain text annotations
                text_annotations = responses[0].get("textAnnotations", [])
                if len(text_annotations) > 1:
                    text = " ".join([t["description"] for t in text_annotations[1:]])
                elif text_annotations:
                    text = text_annotations[0].get("description", "")

        extracted_text[page_num] = text

    return extracted_text


def extract_text_mistral(images_dict, api_key):
    """
    Extract text (and diagrams/charts as markdown) using Mistral OCR API.
    Uses mistral-ocr-latest which outputs rich markdown, including descriptions
    of diagrams, tables, and drawings — superior to plain Vision APIs for complex notes.
    """
    url = "https://api.mistral.ai/v1/ocr"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    extracted_text = {}

    for page_num, img in images_dict.items():
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        payload = {
            "model": "mistral-ocr-latest",
            "document": {
                "type": "image_url",
                "image_url": f"data:image/png;base64,{img_base64}"
            }
        }

        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        # Mistral OCR returns markdown text in result["pages"][0]["markdown"]
        # or directly in result["text"] depending on version
        text = ""
        pages = result.get("pages", [])
        if pages:
            text = "\n\n".join(p.get("markdown", "") for p in pages)
        else:
            text = result.get("text", result.get("content", ""))

        extracted_text[page_num] = text

    return extracted_text


def extract_text_qwen(images_dict):
    """Extract text from a dict of images using Qwen2-VL-2B-Instruct."""
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_id)

    extracted_text = {}

    for page_num, img in images_dict.items():
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "Extract all the handwritten text, diagrams, and tables from this image perfectly as markdown. Do not add any conversational filler. Only output the text that is in the image."},
                ],
            }
        ]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=1024)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        extracted_text[page_num] = output_text

    # CRITICAL: VRAM CLEARING
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return extracted_text


def process_pdf(pdf_path, ocr_method="surya", google_api_key=None, mistral_api_key=None):
    """
    Main OCR entry point.
    ocr_method: "surya", "qwen", "google", or "mistral"
    """
    images_dict = pdf_to_images(pdf_path)

    if ocr_method == "surya":
        return extract_text_surya(images_dict)
    elif ocr_method == "qwen":
        return extract_text_qwen(images_dict)
    elif ocr_method == "google":
        if not google_api_key:
            raise ValueError("Google API key is required for Google Cloud Vision OCR.")
        return extract_text_google_vision(images_dict, google_api_key)
    elif ocr_method == "mistral":
        if not mistral_api_key:
            raise ValueError("Mistral API key is required for Mistral OCR.")
        return extract_text_mistral(images_dict, mistral_api_key)
    else:
        raise ValueError("Invalid OCR method. Choose 'surya', 'qwen', 'google', or 'mistral'.")
