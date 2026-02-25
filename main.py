import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train import train_model
from training.robustness_test import run_tests

def main():
    parser = argparse.ArgumentParser(description="Multimodal ECG Classification Pipeline")
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'explain'], 
                        help='Mode to run: train (default), test (robustness), explain')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("Starting Training Pipeline...")
        train_model()
        
    elif args.mode == 'test':
        print("Starting Robustness Testing...")
        run_tests()
        
    elif args.mode == 'explain':
        print("Explainability mode requires explicit implementation or specific sample selection.")
        print("Please import from 'explainability.explain' or extend main.py.")

if __name__ == "__main__":
    main()
