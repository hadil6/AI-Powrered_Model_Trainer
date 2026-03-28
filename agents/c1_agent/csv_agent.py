import csv
import json
import requests
import re
import os
import logging
from typing import List, Dict, Generator, Optional

# Basic logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Configuration
CSV_FILE_PATH = 'devops_logs.csv'
OUTPUT_FILE_PATH = 'csv_qa_pairs.json'
OLLAMA_URL = 'http://localhost:11434/api/generate'
OLLAMA_EMBED_URL = 'http://localhost:11434/api/embeddings'
MODEL_NAME = 'llama3'  # Replace with your preferred local model
EMBEDDING_MODEL_NAME = 'nomic-embed-text'

def ingest_and_clean_csv(file_path: str) -> Generator[str, None, None]:
    """
    Reads a CSV file, looks for a 'text_content' column (or falls back to the first column),
    cleans the text, and filters out lines with fewer than 15 words.
    """
    if not os.path.exists(file_path):
        logging.error(f"CSV file not found: {file_path}")
        return

    with open(file_path, mode='r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        
        if not headers:
            return
            
        # Determine the target column index
        try:
            target_col_idx = headers.index('text_content')
        except ValueError:
            logging.warning("'text_content' header not found. Falling back to the first column.")
            target_col_idx = 0

        for row in reader:
            if not row or len(row) <= target_col_idx:
                continue
                
            raw_text = row[target_col_idx]
            
            # Cleaning: remove empty lines and strip extra whitespace
            clean_text = re.sub(r'\s+', ' ', raw_text).strip()
            
            if not clean_text:
                continue
                
            # Filter: ignore lines that are too short (less than 15 words)
            word_count = len(clean_text.split())
            if word_count < 15:
                continue
                
            yield clean_text

def group_into_chunks(lines: Generator[str, None, None], min_words: int = 50, max_words: int = 150) -> List[str]:
    """
    Groups clean text lines into larger context chunks ranging from ~50 to 100+ words.
    """
    chunks = []
    current_chunk = []
    current_word_count = 0

    for line in lines:
        word_count = len(line.split())
        current_chunk.append(line)
        current_word_count += word_count

        # Once we breach the minimum word threshold, finalize this chunk
        if current_word_count >= min_words:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_word_count = 0

    # Catch any remaining text handling the end of the file
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def get_text_embedding(text: str) -> Optional[List[float]]:
    """
    Sends the textual chunk to Ollama to generate a vector embedding.
    """
    payload = {
        "model": EMBEDDING_MODEL_NAME,
        "prompt": text
    }
    
    try:
        response = requests.post(OLLAMA_EMBED_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result.get("embedding")
    except requests.RequestException as e:
        logging.error(f"API request failed for embeddings: {e}")
        return None

def request_qa_pairs_from_llm(text_content: str) -> Optional[List[Dict[str, str]]]:
    """
    Sends the textual content to an LLM via API to generate 3 to 5 QA pairs.
    Forces JSON output dynamically.
    """
    prompt = f"""You are an expert DevOps engineer and AI Data Curator preparing fine-tuning data.
Your task is to generate between 3 to 5 highly relevant Question and Answer pairs based strictly on the provided text string.

RULES:
1. Provide the output in strictly valid JSON format.
2. The JSON must be an array of objects, with each object containing exactly two keys: "question" and "answer".
3. Do not include any conversational filler, markdown formatting blocks (like ```json), or prefixes. Just the raw JSON array.

TEXT CONTENT:
{text_content}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3 # Low temperature for more deterministic/factual output
        },
        "format": "json" # Forces Ollama to conform to valid JSON structures
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        raw_output = result.get("response", "").strip()

        # Some models might still wrap with markdown despite the system prompt
        # We'll use regex to isolate the JSON array
        json_match = re.search(r'\[.*\]', raw_output, re.DOTALL)
        if json_match:
            raw_output = json_match.group(0)

        qa_pairs = json.loads(raw_output)
        
        # Ensure it resolves to a list of dicts
        if isinstance(qa_pairs, list):
            return qa_pairs
        elif isinstance(qa_pairs, dict) and "qa_pairs" in qa_pairs: # Handle occasional nested dictionary cases
            return qa_pairs["qa_pairs"]
            
        return None
    except json.JSONDecodeError as e:
        logging.error(f"LLM returned invalid JSON for chunk. Error: {e}")
        return None
    except requests.RequestException as e:
        logging.error(f"API request failed: {e}")
        return None

def append_to_json_file(file_path: str, new_data: List[Dict]):
    """
    Safely appends new QA objects to an existing JSON file array.
    """
    try:
        # Load existing data if file exists
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            with open(file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        else:
            existing_data = []

        existing_data.extend(new_data)

        # Write merged data back
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, indent=4, ensure_ascii=False)
            
    except Exception as e:
        logging.error(f"Failed to append to JSON file: {e}")

def main():
    # 1. & 2. Data Ingestion and Cleaning
    logging.info(f"Starting ingestion process for {CSV_FILE_PATH}...")
    valid_lines = list(ingest_and_clean_csv(CSV_FILE_PATH))
    
    logging.info(f"Found {len(valid_lines)} valid lines ready for processing.")

    # 3. & 4. Embeddings & LLM QA Generation per line
    for idx, line in enumerate(valid_lines, 1):
        logging.info(f"Processing line {idx}/{len(valid_lines)}...")
        
        # Generating embeddings first to capture the semantic context
        embedding = get_text_embedding(line)
        
        # Generating QA pairs from the line
        qa_data = request_qa_pairs_from_llm(line)

        if qa_data and len(qa_data) > 0:
            # Wrap the raw QA pairs in metadata mapping it back to the original line
            line_result = [{
                "line_id": idx,
                "text_context": line,
                "embedding": embedding,
                "qa_pairs": qa_data
            }]
            
            append_to_json_file(OUTPUT_FILE_PATH, line_result)
            logging.info(f"--> Successfully appended {len(qa_data)} Q/A pairs to {OUTPUT_FILE_PATH}.")
        else:
            logging.warning(f"--> Failed to generate valid QA pairs for line {idx}.")

    logging.info("Data processing complete!")

if __name__ == "__main__":
    main()