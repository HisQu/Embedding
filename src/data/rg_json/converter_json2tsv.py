import json
import csv
import os

def process_all_json_into_single_tsv(output_tsv):
    with open(output_tsv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(["ID", "Header Text"])  # Spaltenüberschriften
        
        for filename in os.listdir():
            if filename.endswith(".json"):
                with open(filename, 'r', encoding='utf-8') as json_file:
                    data = json.load(json_file)
                    for key, value in data.items():
                        header_text = value.get("header", {}).get("text", "")
                        writer.writerow([key, header_text])
                print(f"Processed {filename}")

def process_all_sublemmas_into_tsv(output_tsv):
    with open(output_tsv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(["ID", "Sublemma Number", "Sublemma Text"])  # Spaltenüberschriften
        
        for filename in os.listdir():
            if filename.endswith(".json"):
                with open(filename, 'r', encoding='utf-8') as json_file:
                    data = json.load(json_file)
                    for key, value in data.items():
                        sublemmas = value.get("sublemmas", {})
                        for sub_key, sub_value in sublemmas.items():
                            sublemma_text = sub_value.get("text", "")
                            writer.writerow([key, sub_key, sublemma_text])
                print(f"Processed sublemmas from {filename}")

# Beispielaufruf
process_all_json_into_single_tsv("all_headers.tsv")
process_all_sublemmas_into_tsv("all_sublemmas.tsv")
