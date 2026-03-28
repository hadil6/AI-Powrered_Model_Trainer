import os
import sys
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def process_pdf(file_path):
    logger.info(f"Detected PDF file. Routing to PDF pipeline: {file_path}")
    import main as pdf_agent
    
    # Run the PDF pipeline with the dynamically detected file path
    pdf_agent.main(file_path)

def process_csv(file_path):
    logger.info(f"Detected CSV file. Routing to CSV pipeline: {file_path}")
    import csv_agent
    
    original_path = csv_agent.CSV_FILE_PATH
    csv_agent.CSV_FILE_PATH = file_path
    
    try:
        csv_agent.main()
    finally:
        csv_agent.CSV_FILE_PATH = original_path

def process_image_folder(folder_path):
    logger.info(f"Detected Folder/Images. Routing to Image pipeline: {folder_path}")
    import image_agent
    
    original_path = image_agent.DATASET_PATH
    image_agent.DATASET_PATH = folder_path
    
    try:
        image_agent.main()
    finally:
        image_agent.DATASET_PATH = original_path

def route_input(input_path):
    if not os.path.exists(input_path):
        logger.error(f"Error: The input path does not exist - {input_path}")
        return

    # If it's a directory, assume it's for image dataset processing
    if os.path.isdir(input_path):
        process_image_folder(input_path)
        return

    # Otherwise, route based on file extension
    ext = os.path.splitext(input_path)[1].lower()

    if ext == '.pdf':
        process_pdf(input_path)
    elif ext == '.csv':
        process_csv(input_path)
    elif ext in ['.png', '.jpg', '.jpeg']:
        # If it's a single image, we can either point the image_agent directly to its parent dir
        # or handle it gracefully depending on how image_agent expects it.
        # Assuming the image agent prefers folders:
        logger.warning("Single image provided. Pointing image agent to its parent directory.")
        parent_dir = os.path.dirname(input_path)
        process_image_folder(parent_dir)
    else:
        logger.error(f"Unsupported file format '{ext}'. Supported formats: .pdf, .csv, and image directories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingestion Agent (C1): Auto-routes input data to the correct processing pipeline.")
    parser.add_argument("input_path", help="The path to the file (PDF/CSV) or directory (Images) you want to ingest.")
    
    args = parser.parse_args()
    
    route_input(args.input_path)
