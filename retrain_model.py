"""Manual retrain:  python retrain_model.py   (the app also does this weekly)"""
import database as db
import model_pipeline as mp

if __name__ == "__main__":
    db.init()
    print(mp.retrain(db.all_feedback()))
