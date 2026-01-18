print("Importing pandas...")
import pandas as pd
print("Importing numpy...")
import numpy as np
print("Importing logging...")
import logging
print("Importing argparse...")
import argparse
print("Importing src modules...")
from src.data_loader import load_and_preprocess_data, SupplyChainDataset, create_dataloaders
from src.models import TemporalFusionTransformer
from src.train_evaluate import train_tft, evaluate_models, tune_threshold
import torch
from torch.utils.data import DataLoader
print("Imports done.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    print("Inside main func")
    parser = argparse.ArgumentParser(description="Supply Chain Attack Detection")
    parser.add_argument("--data_path", type=str, default="supply_chain_cloud_attacks_dataset.csv")
    args = parser.parse_args()
    print("Args parsed")

    print("Starting execution...")
    logging.info("Loading data...")
    try:
        # sequence_length=0 for Tabular Anomaly Detection/Classification
        # New robust loader returns splits directly: (X_train, y_train), (X_val, y_val), ...
        train_data, val_data, test_data, meta_info = load_and_preprocess_data(args.data_path, sequence_length=0)
        print("Data loaded.")
    except Exception as e:
        print(f"Error loading data: {e}")
        logging.error(f"Error loading data: {e}", exc_info=True)
        return

    logging.info("Data loaded successfully.")
    
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(train_data, val_data, test_data)
    print("Dataloaders created.")
    
    # Unpack for raw access
    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data

    # 1. Anomaly Detection (Unsupervised)
    logging.info("Training Anomaly Detection Models...")
    print("Training Anomaly Detection Models...")
    
    # We use X_train to learn the distribution. 
    # Ideally, we might want to filter X_train to be 'normal only' for semi-supervised anomaly detection,
    # but Isolation Forest is robust to contamination (unsupervised).
    # We verify against X_test (labels y_test).
    
    from src.anomaly_detection import train_evaluate_anomaly_detection
    
    # For a fair comparison, we can combine train+val for training the IF, and test on test.
    # Or just use the existing splits.
    
    anomaly_results = train_evaluate_anomaly_detection(X_train, y_train, X_test, y_test)
    logging.info("Anomaly Results:\n" + str(anomaly_results))
    
    print("\nFinal Comparison (Anomaly Detection):")
    print(anomaly_results)
    
    anomaly_results.to_csv("model_comparison_results.csv", index=False)
    logging.info("Results saved to model_comparison_results.csv")
    print("Done.")


if __name__ == "__main__":
    print("Calling main...")
    main()
