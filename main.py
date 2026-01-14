print("Importing pandas...")
import pandas as pd
print("Importing numpy...")
import numpy as np
print("Importing logging...")
import logging
print("Importing argparse...")
import argparse
print("Importing src modules...")
from src.data_loader import load_and_preprocess_data, SupplyChainDataset
from src.models import TemporalFusionTransformer
from src.train_evaluate import train_tft, evaluate_models
import torch
print("Imports done.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_dataloaders(X, y, batch_size=32, split_ratios=(0.7, 0.15, 0.15)):
    # Re-declare here if needed or import. It is in src.data_loader but not imported in my import block above?
    # Ah, I see I imported load_and_preprocess_data and SupplyChainDataset, but NOT create_dataloaders.
    # WAIT! create_dataloaders was in src/data_loader.py but I missed importing it in main.py?
    # Let's check my previous main.py content.
    # checking...
    # In Step 49 I created main.py with basic imports.
    # In Step 56 I created train_evaluate.py.
    # In Step 55 I created data_loader.py which HAS create_dataloaders.
    # In Step 67 I modified main.py to USE create_dataloaders.
    # BUT DID I IMPORT IT?
    # In Step 67 diff: 
    # -    from src.data_loader import load_and_preprocess_data, SupplyChainDataset
    # +    from src.data_loader import load_and_preprocess_data, SupplyChainDataset
    # logic added: train_loader, val_loader, test_loader = create_dataloaders(X, y)
    # BUT I DID NOT CHANGE THE IMPORT LINE to include create_dataloaders.
    # SO IT WAS A NAME ERROR! "NameError: name 'create_dataloaders' is not defined".
    # And since I caught Exception and printed it? No, the NameError happened AFTER the try-catch block for loading data.
    # "Loading data..." -> Success.
    # "Data loaded successfully." -> Success.
    # Then `create_dataloaders(X, y)` called. CRASH.
    # The output log should have shown the traceback.
    # Why was output log empty?
    # Maybe because the crash happened and stderr wasn't flushed?
    pass

# Correcting the import
from torch.utils.data import DataLoader

def main():
    print("Inside main func")
    parser = argparse.ArgumentParser(description="Supply Chain Attack Detection")
    parser.add_argument("--data_path", type=str, default="supply_chain_cloud_attacks_dataset.csv")
    args = parser.parse_args()
    print("Args parsed")

    print("Starting execution...")
    logging.info("Loading data...")
    try:
        X, y, label_encoders, scaler, meta_info = load_and_preprocess_data(args.data_path)
        print("Data loaded.")
    except Exception as e:
        print(f"Error loading data: {e}")
        logging.error(f"Error loading data: {e}", exc_info=True)
        return

    logging.info("Data loaded successfully.")
    
    # We need to import create_dataloaders properly or define it.
    from src.data_loader import create_dataloaders

    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(X, y)
    print("Dataloaders created.")
    
    # Split raw arrays for baselines
    split_ratios = (0.7, 0.15, 0.15)
    train_size = int(len(X) * split_ratios[0])
    val_size = int(len(X) * split_ratios[1])
    X_train = X[:train_size+val_size] 
    y_train = y[:train_size+val_size]
    
    X_train_base = X[:train_size]
    y_train_base = y[:train_size]
    X_test_base = X[train_size+val_size:]
    y_test_base = y[train_size+val_size:]

    # 1. Baselines
    logging.info("Training Baseline Models...")
    print("Training Baseline Models...")
    from src.baselines import train_evaluate_baselines
    baseline_results = train_evaluate_baselines(X_train_base, y_train_base, X_test_base, y_test_base)
    logging.info("Baseline Results:\n" + str(baseline_results))
    print("Baseline Results Done.")

    # 2. TFT
    logging.info("Training TFT Model...")
    print("Training TFT Model...")
    # num_static etc. are simplified here. We treat all as 1 combined input size per step
    input_size = meta_info['num_features']
    model = TemporalFusionTransformer(num_static=0, num_known_time=0, num_observed_time=input_size, hidden_size=64, output_size=1)
    
    model = train_tft(model, train_loader, val_loader, epochs=1) 
    
    tft_metrics = evaluate_models(model, test_loader)
    tft_metrics['Model'] = 'TFT'
    
    # Combine results
    tft_df = pd.DataFrame([tft_metrics])
    final_results = pd.concat([baseline_results, tft_df], ignore_index=True)
    
    print("\nFinal Comparison:")
    print(final_results)
    
    final_results.to_csv("model_comparison_results.csv", index=False)
    logging.info("Results saved to model_comparison_results.csv")
    print("Done.")


if __name__ == "__main__":
    print("Calling main...")
    main()
