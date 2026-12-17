# Heart Disease Predictor (ANN + Flask)
Predicts presence of heart disease with a small neural network (32-16-1) trained on the
[UCI Heart Disease, Cleveland data](https://archive.ics.uci.edu/dataset/45/heart+disease) (CC BY 4.0).

## Run
    python train.py      # creates model.keras, scaler.pkl, columns.pkl, requirements.txt
    pip install -r requirements.txt
    python app.py        # open http://localhost:7860

## Use
Fill in all 13 fields and press Predict.

## Deploy
Push to GitHub, then create a Docker web service on Render from the repository.

Educational use only, not medical advice.
