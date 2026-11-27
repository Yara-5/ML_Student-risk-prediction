"""Run once:  python train_model.py"""
import model_pipeline as mp

if __name__ == "__main__":
    print("Test metrics:", mp.train_initial())
    print("Saved to", mp.MODEL_PATH)
