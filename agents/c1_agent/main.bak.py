import fitz  # PyMuPDF
import pandas as pd
import json
import logging
from typing import List, Dict, Any
import requests
import time
import os
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
PDF_PATH ="c:/Users/ASUS/AI-POWERED-MODEL-TRAINER/backend/app/agents/c1_ingestion/test_files/rapport.pdf"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3")
OUTPUT_JSON = "output/qa_pairs.json"
OUTPUT_CHUNKS = "output/chunks.txt"

def wait_for_ollama():
    """Waits for the Ollama API to become available."""
    logger.info(f"Waiting for Ollama at {OLLAMA_URL}")
    max_retries = 30
    retry_delay = 5
    for attempt in range(max_retries):
        try:
            # Simple health check endpoint is /api/tags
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
    """Cleans extracted text."""
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_and_chunk_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text from PDF, tracking headers based on font size and weight.
    Returns a list of chunks with metadata.
    """
    logger.info(f"Extracting headers and chunks from {pdf_path}")
    doc = fitz.open(pdf_path)
    chunks = []
    
    current_header = "Document Start"
    current_chunk_text = []

    # First pass to find the average font size to determine what is normal text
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

    # Simple heuristic: median font size is body text. Anything significantly larger or bold is a header.
    font_sizes.sort()
    median_size = font_sizes[len(font_sizes) // 2]
    header_threshold = median_size + 1.5

    for page_num, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        for b in blocks:
            if b['type'] == 0:
                for l in b["lines"]:
                    for s in l["spans"]:
                        text = s['text'].strip()
                        if not text:
                            continue
                        
                        size = s['size']
                        is_bold = s['flags'] & 2**4 # Bold flag in PyMuPDF
                        
                        # Decide if this span is a header
                        is_header = False
                        if size > header_threshold or (size > median_size and is_bold):
                             # To avoid picking up single tall letters as headers, ensure some length
                             if len(text) > 3:
                                 is_header = True

                        if is_header:
                            # Save the previous chunk if it has content
                            if current_chunk_text:
                                combined_text = clean_text(" ".join(current_chunk_text))
                                if len(combined_text) > 20: # skip empty/tiny chunks
                                    chunks.append({
                                        "content": combined_text,
                                        "metadata": {
                                            "context": current_header,
                                            "page": page_num + 1
                                        }
                                    })
                            current_header = text
                            current_chunk_text = [] # Start fresh for new header
                        else:
                            current_chunk_text.append(text)

    # Add the final chunk
    if current_chunk_text:
        combined_text = clean_text(" ".join(current_chunk_text))
        if len(combined_text) > 20:
             chunks.append({
                 "content": combined_text,
                 "metadata": {
                     "context": current_header,
                     "page": len(doc)
                 }
             })

    return chunks

def generate_qa_pairs(chunk_content: str, context_header: str) -> List[Dict[str, str]]:
    """Calls Ollama to generate 3 Q/A pairs based on the chunk content."""
    prompt = f"""
    You are an expert AI assistant tasked with creating training data.
    Given the following text from a section titled '{context_header}', generate exactly 3 Question/Answer pairs.
    The questions must be answerable solely based on the provided text.
    Return the output strictly in valid JSON format as a list of dictionaries with 'question' and 'answer' keys.
    Do not output any markdown formatting, only raw valid JSON.

    Text:
    {chunk_content}
    """
    
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.3
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        response_text = result.get('response', '')
        # Try to parse the model's json output
        qa_pairs = json.loads(response_text)
        
        # Ensure it's a list
        if not isinstance(qa_pairs, list):
             logger.warning(f"Model did not return a list. Returned type: {type(qa_pairs)}")
             if isinstance(qa_pairs, dict):
                 # Try to extract the list from dict values
                 for val in qa_pairs.values():
                     if isinstance(val, list):
                         qa_pairs = val
                         break
                 else:
                     logger.error(f"Could not extract list from dict: {qa_pairs}")
                     return []
                     
        if not isinstance(qa_pairs, list):
            return []
            
        return qa_pairs[:3] # Ensure max 3 pairs

    except Exception as e:
        logger.error(f"Error generating Q/A for chunk (Header: {context_header}): {e}")
        # Print the response text to help debug if it wasn't valid JSON
        if 'response_text' in locals():
            logger.error(f"Raw response: {response_text}")
        elif 'response' in locals() and response.status_code == 200:
            logger.error(f"Raw response: {response.text}")
        return []

def main():
    if not os.path.exists(PDF_PATH):
        logger.error(f"PDF file not found at {PDF_PATH}. Please mount the data directory correctly.")
        return

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

    if not wait_for_ollama():
        return

    # 1. Ingest, Clean, Chunk, and attach Metadata (Header tracking)
    chunks = extract_and_chunk_pdf(PDF_PATH)
    logger.info(f"Generated {len(chunks)} chunks from the PDF.")

    # Save chunks summary/metadata
    with open(OUTPUT_CHUNKS, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(f"Chunk {i+1}:\n")
            f.write(f"Metadata: {json.dumps(c['metadata'])}\n")
            f.write(f"Content length: {len(c['content'])} chars\n")
            f.write("-" * 40 + "\n")
    logger.info(f"Saved chunks metadata to {OUTPUT_CHUNKS}")

    # Create DataFrame (as requested)
    df = pd.DataFrame(chunks)
    logger.info("Created DataFrame with columns: " + ", ".join(df.columns))

    # 2. Generate 3 Q/A pairs per chunk
    all_qa_data = []
    
    # Optional limit for testing to not wait hours. Remove constraint in production.
    # chunks_to_process = chunks[:5]  
    chunks_to_process = chunks

    for i, row in df.iterrows():
        logger.info(f"Processing chunk {i+1}/{len(df)}...")
        
        # small delay to not overwhelm local ollama
        time.sleep(1) 
        
        qa_pairs = generate_qa_pairs(row['content'], row['metadata']['context'])
        
        if qa_pairs:
            chunk_qa_entry = {
                "chunk_id": i+1,
                "metadata": row['metadata'],
                "qa_pairs": qa_pairs
            }
            all_qa_data.append(chunk_qa_entry)
            
            # Save progressively
            with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump(all_qa_data, f, indent=4, ensure_ascii=False)

    # Final log
    logger.info(f"Process complete. Saved {len(all_qa_data)} chunks with QA pairs to {OUTPUT_JSON}")
        
    logger.info(f"Process complete. Saved {len(all_qa_data)} chunks with QA pairs to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()


