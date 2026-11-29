"""Run once:  python train_model.py"""
import model_pipeline as mp

if __name__ == "__main__":
    m = mp.train_initial()
    print("Test-set metrics (Fail = positive class):")
    for k, v in m.items():
        print(f"  {k:15s} {v:.4f}")
    print("Saved to", mp.MODEL_PATH)
    df = mp.load_data()
    print(f"\nRows used: {len(df)}")
    print("Observed min/max in the data vs. allowed input range:")
    for f in mp.NUMERIC:
        lo, hi = mp.range_of(f)
        mn, mx = df[f].min(), df[f].max()
        flag = "" if lo <= mn and mx <= hi else "   <-- outside allowed range: update RANGES"
        print(f"  {f:24s} data [{mn:7.2f}, {mx:7.2f}]   allowed [{lo}, {hi}]{flag}")
