import fitz  # PyMuPDF
import pandas as pd
import json
import logging
from typing import List, Dict, Any
import requests
import time
import os
import re
import base64
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
# REMOVED hardcoded PDF_PATH - It is now passed as an argument dynamically
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3")
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME", "llava")
OUTPUT_JSON = "c:/Users/ASUS/pfe2026/agents/c1_agent/output/qa_pairs.json"
OUTPUT_CHUNKS = "c:/Users/ASUS/pfe2026/agents/c1_agent/output/chunks.txt"

def wait_for_ollama():
    """Waits for the Ollama API to become available."""
    logger.info(f"Waiting for Ollama at {OLLAMA_URL}")
    max_retries = 30
    retry_delay = 5
    for attempt in range(max_retries):
        try:
            health_url = OLLAMA_URL.replace("/api/generate", "/api/tags")       
            response = requests.get(health_url, timeout=2)
            if response.status_code == 200:
                logger.info("Ollama is ready!")
                return True
        except requests.exceptions.RequestException:
            pass
        logger.info(f"Ollama not ready yet. Retrying in {retry_delay}s... ({attempt + 1}/{max_retries})")
        time.sleep(retry_delay)
    logger.error("Could not connect to Ollama. Is it running?")
    return False

def clean_text(text: str) -> str:
    """Cleans extracted text and prevents PII/GDPR leaks using an LLM for semantic redaction."""
    text = text.replace('\n', ' ')
    
    prompt = f"""You are a strict data privacy expert (GDPR compliance).
Your task is to REDACT all Personally Identifiable Information (PII) and sensitive data from the following text.
Replace sensitive entities (like Names of real people, Emails, Phone numbers, Physical Addresses, Passwords) with generic tags like [PERSON], [EMAIL], [PHONE], [LOCATION], [SECRET].

CRITICAL RULES:
1. ONLY return the redacted text, with no markdown formatting.
2. DO NOT add any conversational fillers, introductions, or explanations (e.g., do not say "Here is the redacted text").
3. Keep the original meaning and structure of the text intact.
4. If there is no sensitive info, just return the exact original text.

Text to redact:
{text}"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0 # Strict and deterministic prediction
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        redacted_text = result.get('response', '').strip()
        
        # Fallback safeguard in case LLM returns empty string by mistake
        if len(redacted_text) >= 5:
            return redacted_text
    except Exception as e:
        logger.warning(f"LLM semantic redaction failed: {e}. Falling back to basic formatting.")
        
    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def analyze_image_with_llm(image_bytes: bytes) -> str:
    """Uses LLava via Ollama to describe an image extracted from the PDF."""
    try:
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        
        prompt = """You are a world-class Subject Matter Expert analyzing a figure from a professional document. 
        Your sole objective is to extract the PURE CONCEPTUAL AND FACTUAL KNOWLEDGE contained within it.
        
        CRITICAL RULES:
        1. DO NOT mention the visual medium itself. NEVER use words like "image", "diagram", "chart", "box", "arrow", "line", "graph", "picture", or "illustration".
        2. Translate the visual relationships (hierarchies, workflows, cycles, data comparisons) into clear, structured, and logical text.
        3. Incorporate all visible text, labels, steps, and numbers naturally into your explanation.
        4. Explain the concepts presented as if you were writing a comprehensive textbook chapter on the subject, focusing on "what it is", "how it works", and the logical flow."""
        
        payload = {
            "model": VISION_MODEL_NAME,
            "prompt": prompt,
            "images": [base64_image],
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        }

        logger.info(f"Sending image to Vision Model ({VISION_MODEL_NAME})...")
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()

        description = result.get('response', '').strip()
        return f" [VISUAL_START] {description} [VISUAL_END] "
    except Exception as e:
        logger.error(f"Failed to analyze image with vision model: {e}")
        return ""

# FIXED 2: Validation rules updated
def is_valid_qa(pair: Dict[str, str]) -> bool:
    """Validates QA pairs based on strict filtering rules."""
    question = pair.get('question', '').strip()
    answer = pair.get('answer', '').strip()

    if not question or not answer:
        return False
        
    answer_lower = answer.lower()
    question_lower = question.lower()
    
    # 1. Answer has fewer than 8 words
    if len(answer.split()) < 8:
        return False
        
    # 2. Answer contains exclusion strings
    exclusion_strings = [
        "not explicitly defined", "not provided", "none mentioned", 
        "not given", "not mentioned"
    ]
    if any(ex in answer_lower for ex in exclusion_strings):
        return False
        
    # 3. Block answers that START with yes or no
    if re.match(r'^(yes|no)[,\.\s]', answer_lower):
        return False
        
    # 4. First 30 characters match closely
    if question[:30].lower() == answer[:30].lower():
        return False

    # 5. Tautology detection
    stopwords = {"the", "a", "is", "are", "was", "what", "how", "why", "of", "in", "to", "for", "and", "or"}
    q_words = set(re.findall(r'\b\w+\b', question_lower)) - stopwords
    a_words = set(re.findall(r'\b\w+\b', answer_lower)) - stopwords
    common_words = q_words.intersection(a_words)
    
    if len(common_words) > 5 and len(answer.split()) < 12:
        return False

    return True

def save_as_jsonl(all_qa_data: List[Dict], output_path: str):
    """Saves valid QA pairs in Alpaca JSONL format."""
    logger.info("Filtering and saving data to JSONL format...")
    valid_count = 0
    duplicate_count = 0
    seen_questions = set()
    
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for entry in all_qa_data:
                context = entry['metadata']['context']
                chunk_content = entry['chunk_content']
                
                for pair in entry.get('qa_pairs', []):
                    # Validate QA pair
                    if not is_valid_qa(pair):
                        continue
                        
                    question = pair['question']
                    answer = pair['answer']
                    
                    # Deduplicate based on first 100 chars of question
                    q_key = question[:100].lower()
                    if q_key in seen_questions:
                        duplicate_count += 1
                        continue
                        
                    seen_questions.add(q_key)
                    
                    # Write to JSONL in Alpaca format
                    alpaca_obj = {
                        "instruction": f"Based on the following context from '{context}', answer the question precisely.\n\nContext:\n{chunk_content}",
                        "input": question,
                        "output": answer
                    }
                    f.write(json.dumps(alpaca_obj) + "\n")
                    valid_count += 1
                    
        return valid_count, duplicate_count
    except Exception as e:
        logger.error(f"Failed to write JSONL file: {e}")
        return 0, 0

def extract_and_chunk_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text AND IMAGES from PDF. Uses multimodal LLM for images.
    Filters noise, manages headers, and returns contextual chunks.
    """
    logger.info(f"Extracting headers, images, and chunks from {pdf_path}")
    doc = fitz.open(pdf_path)
    chunks = []

    current_header = "Document Start"
    current_chunk_text = []
    
    # Store headers by size to create a true hierarchical map like (H1 > H2 > H3)
    # List of tuples: [(font_size, "Header Text"), ...]
    header_stack = []

    # First pass: Determine average font size
    font_sizes = []
    for page in doc:
        blocks = page.get_text("dict")["blocks"]
        for b in blocks:
            if b['type'] == 0: # Text block
                for l in b["lines"]:
                    for s in l["spans"]:
                        if s['text'].strip():
                            font_sizes.append(s['size'])
    
    if not font_sizes:
         logger.warning("No text found in PDF.")
         return []

    font_sizes.sort()
    median_size = font_sizes[len(font_sizes) // 2]
    header_threshold = median_size + 1.5

    for page_num, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        
        # Sort blocks top-to-bottom based on their Y-coordinate to maintain natural reading order (Text -> Image -> Text)
        blocks.sort(key=lambda b: b['bbox'][1])
        
        for b in blocks:
            if b['type'] == 1:
                # 1. Process Image block
                width = b.get("width", 0)
                height = b.get("height", 0)
                
                # Skip tiny images/artifacts to prevent hallucinations
                if width < 100 or height < 100:
                    continue
                
                image_bytes = b.get("image")
                if image_bytes:
                    # Analyze image using Multimodal Model
                    img_description = analyze_image_with_llm(image_bytes)
                    if img_description:
                        current_chunk_text.append(img_description)
                        
            elif b['type'] == 0:

                for l in b["lines"]:
                    for s in l["spans"]:
                        text = s['text'].strip()
                        if not text:
                            continue

                        # FIXED 4: Noise Filter pour masquer/ignorer les numéros de page ("12", "Page 15")
                        if bool(re.match(r'^(page\s*-?)?\d+$', text.lower())):
                            continue

                        # Noise Filter Regex (ignore pure timelines/dates posing as headers)
                        is_timeline_artifact = bool(re.match(r'^[\d\s\-]+(?:present)?$', text.lower()))
                        if is_timeline_artifact:
                            current_chunk_text.append(text)
                            continue

                        size = s['size']
                        is_bold = s['flags'] & 2**4 

                        is_header = False
                        if size > header_threshold or (size > median_size and is_bold):
                             if len(text) > 3:
                                 is_header = True

                        # FIX: Page 1 noise filter (ignore cover page headers)
                        if page_num == 0:
                            is_header = False

                        if is_header:
                            if current_chunk_text:
                                combined_text = clean_text(" ".join(current_chunk_text))
                                # Noise Filter: Only save chunks with > 25 words
                                if len(combined_text.split()) > 25:
                                    chunks.append({
                                        "content": combined_text,
                                        "metadata": {
                                            "context": current_header,
                                            "page": page_num + 1
                                        }
                                    })
                            
                            # True Hierarchical Stack Map based on precise font size
                            # Remove strictly smaller or same-size headers from the stack
                            header_stack = [h for h in header_stack if h[0] > size]
                            header_stack.append((size, text))
                            
                            # Rebuild the current hierarchical path string
                            current_header = " > ".join([h[1] for h in header_stack])
                                
                            current_chunk_text = [] 
                        else:
                            current_chunk_text.append(text)

    # Add final chunk
    if current_chunk_text:
        combined_text = clean_text(" ".join(current_chunk_text))
        if len(combined_text.split()) > 25:
             chunks.append({
                 "content": combined_text,
                 "metadata": {
                     "context": current_header,
                     "page": len(doc)
                 }
             })

    return chunks

def generate_qa_pairs(chunk_content: str, context_header: str) -> List[Dict[str, str]]:
    """Calls Ollama to dynamically generate semantic Q/A pairs based on chunk size."""      
    
    # FIXED 1: Update prompt and dynamically calculate num_sentences
    sentences = [s.strip() for s in chunk_content.split('.') if len(s.strip()) > 20]
    num_sentences = max(len(sentences), 5)
    
    prompt = f"""
    You are an expert AI Data Curator. Look at the following text chunk titled '{context_header}'.
    Read the text SENTENCE BY SENTENCE and generate absolutely at minimum {num_sentences} Question/Answer pairs.
    
    Vary your question types across these categories:
    - Definition
    - Cause/Reason
    - Example
    - Comparison
    - List/Steps
    - Person
    - Date/Timeline
    - Purpose
    - Consequence
    
    RULES:
    - Answer length MUST be at least 8 words.
    - NO tautologies (reusing all the words from the question to form the answer).
    - NEVER return answers like "Not provided", "Yes", "No", or "Not mentioned".
    - Return the output STRICTLY in valid JSON format as a list of objects with 'question' and 'answer' keys.
    - No conversational text. No markdown wrap.

    Text:
    {chunk_content}
    """

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.35
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()
        response_text = result.get('response', '')
        
        # Robust valid JSON verification
        qa_pairs = json.loads(response_text)

        if not isinstance(qa_pairs, list):
             if isinstance(qa_pairs, dict):
                 for val in qa_pairs.values():
                     if isinstance(val, list):
                         qa_pairs = val
                         break
                 else:
                     return []

        if not isinstance(qa_pairs, list):
            return []

        return qa_pairs
    except Exception as e:
        logger.error(f"Error generating Q/A for chunk (Header: {context_header}): {e}")
        return []

def main(pdf_path: str):
    if not os.path.exists(pdf_path):
        logger.error(f"PDF file not found at {pdf_path}.")
        return

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

    if not wait_for_ollama():
        return

    # 1. Ingest
    chunks = extract_and_chunk_pdf(pdf_path)
    logger.info(f"Generated {len(chunks)} contextual chunks + visual descriptions.")

    # Save chunks summary/metadata
    with open(OUTPUT_CHUNKS, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(f"Chunk {i+1}:\n")
            f.write(f"Metadata: {json.dumps(c['metadata'])}\n")
            f.write(f"Content:\n{c['content']}\n")
            f.write("-" * 40 + "\n")
    logger.info(f"Saved chunks with visual content to {OUTPUT_CHUNKS}")

    # 2. Extract Q/A 
    all_qa_data = []
    total_raw_qa = 0
    chunks_processed = 0
    total_valid_answers_length = 0
    
    for i, row in enumerate(chunks):
        content = row['content']
        context_header = row['metadata']['context']

        # Filter TOC and References
        if "....." in content or "table of contents" in context_header.lower() or "references" in context_header.lower():
            logger.info(f"Skipping chunk {i+1} due to TOC/References filter.")
            continue
            
        # FIXED 3: Added "document start" filter
        if "document start" in context_header.lower():
            logger.info(f"Skipping chunk {i+1} due to 'document start' filter.")
            continue

        # Strip Visual Content Description blocks properly (using robust markers)
        # We also attempt to catch the old format if any, up to a likely boundary, but the new markers are foolproof
        cleaned_content = re.sub(r'\[VISUAL_START\].*?\[VISUAL_END\]', '', content, flags=re.DOTALL)
        cleaned_content = re.sub(r'\[Visual Content Description\]:.*?(\[VISUAL_END\]|$)', '', cleaned_content, flags=re.DOTALL).strip()
        
        # Check remaining word count
        if len(cleaned_content.split()) < 25:
            logger.info(f"Skipping chunk {i+1} after stripping visual content (fewer than 25 words).")
            continue

        logger.info(f"Processing chunk {i+1}/{len(chunks)}...")
        qa_pairs = generate_qa_pairs(cleaned_content, context_header)

        if qa_pairs:
            chunks_processed += 1
            total_raw_qa += len(qa_pairs)
            # Pre-filter before tracking to ensure qa_pairs is clean
            valid_pairs = [pair for pair in qa_pairs if is_valid_qa(pair)]
            
            if valid_pairs:
                # Track metrics for the QA quality report
                for pair in valid_pairs:
                    total_valid_answers_length += len(pair['answer'].split())
                    
                chunk_qa_entry = {
                    "chunk_id": i+1,
                    "metadata": row['metadata'],
                    "chunk_content": cleaned_content,
                    "qa_pairs": valid_pairs
                }
                all_qa_data.append(chunk_qa_entry)

    # Save to standard Output JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_qa_data, f, indent=4)
    logger.info(f"Exported RAW structured data to {OUTPUT_JSON}")

    # Generate JSONL output
    jsonl_output_path = "output/train.jsonl"
    valid_count, duplicate_count = save_as_jsonl(all_qa_data, jsonl_output_path)

    # FIXED 3: Added QA Quality Report
    avg_qa_per_chunk = valid_count / max(chunks_processed, 1)
    avg_answer_length = total_valid_answers_length / max(valid_count, 1)

    # Print Validation Summary
    print("\n" + "="*40)
    print("      PIPELINE VALIDATION SUMMARY")
    print("="*40)
    print(f"Total Chunks Extracted: {len(chunks)}")
    print(f"Chunks Processed for QA: {chunks_processed}")
    print(f"Total Raw QA Pairs Generated: {total_raw_qa}")
    print(f"Total Valid QA Pairs Saved: {valid_count}")
    print(f"Total Duplicates Removed: {duplicate_count}")
    print(f"JSONL Output Saved To: {jsonl_output_path}")
    print("\n      QA QUALITY REPORT")
    print("-" * 40)
    print(f"Average QA Pairs per Chunk: {avg_qa_per_chunk:.1f}")
    print(f"Average Answer Length (words): {avg_answer_length:.1f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDF Ingestion and QA Generation Pipeline.")
    parser.add_argument("pdf_path", help="Path to the PDF file to process.")
    args = parser.parse_args()
    
    main(args.pdf_path)
