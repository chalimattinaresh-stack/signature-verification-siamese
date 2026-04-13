# Signature Verification Using Siamese CNN

This standalone project trains a Siamese CNN using your real signature dataset format.

## Expected dataset layout

The dataset root must contain:

```text
sign_data/
  train/
    068/
      01_068.png
      02_068.png
    068_forg/
      01_0133435.png
      02_0133432.png
    069/
    069_forg/
  test/
    068/
    068_forg/
    069/
    069_forg/
  train_data.csv
  test_data.csv
```

## CSV label meaning

- `0` = genuine match
- `1` = forged or non-match

The training code converts that into:

- `1.0` = genuine pair
- `0.0` = forged pair

so the Flask app can report higher percentages as stronger genuine matches.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train with your dataset in Downloads

```powershell
python train.py --dataset-root "C:\Users\chali\Downloads\sign dataset\sign_data" --output models/siamese_signature_model.pt --epochs 10
```

## Train if you copy the dataset into this project

Copy `sign_data` into the project `data/` folder, then run:

```powershell
python train.py --dataset-root data/sign_data --output models/siamese_signature_model.pt --epochs 10
```

## Run the Flask app

```powershell
python app.py
```

Open `http://127.0.0.1:5000`

## Notes

- The model is saved to `models/siamese_signature_model.pt`
- Training history is saved to `models/siamese_signature_model.json`
- The app is meaningful only after training finishes successfully
