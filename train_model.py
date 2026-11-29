"""Run once:  python train_model.py"""
import model_pipeline as mp

if __name__ == "__main__":
    m = mp.train_initial()
    print("Test-set metrics (Fail = positive class):")
    for k, v in m.items():
        print(f"  {k:15s} {v:.4f}")
    print("Saved to", mp.MODEL_PATH)
