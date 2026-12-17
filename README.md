Note that train and test result might vary depend on seed. If you train and test, make sure to save the seed. Nonetheless, the results should affect the report.

## Install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r project/requirements.txt
```

## Inspect recordings

```powershell
.\.venv\Scripts\python.exe project/train.py --inspect
```

## Train CNN

```powershell
.\.venv\Scripts\python.exe project/train.py --model cnn --learning-rate 0.001 --epochs 30 --split project/result/split.json --output-dir project/runs/training
```

## Train CoAtNet

```powershell
.\.venv\Scripts\python.exe project/train.py --model coatnet --learning-rate 0.0001 --epochs 100 --split project/result/split.json --output-dir project/runs/training
```

## Train GRU

```powershell
.\.venv\Scripts\python.exe project/train.py --model gru --learning-rate 0.0003 --epochs 30 --split project/result/split.json --output-dir project/runs/training
```

## Train SVM

```powershell
.\.venv\Scripts\python.exe project/train.py --model svm --C 10 --gamma-multiplier 1 --split project/result/split.json --output-dir project/runs/training
```

## Final CNN training and test evaluation

```powershell
.\.venv\Scripts\python.exe project/train.py --model cnn --learning-rate 0.001 --epochs 30 --split project/result/split.json --final --output-dir project/runs/final
```

## Final CoAtNet training and test evaluation

```powershell
.\.venv\Scripts\python.exe project/train.py --model coatnet --learning-rate 0.0001 --epochs 100 --split project/result/split.json --final --output-dir project/runs/final
```

## Final GRU training and test evaluation

```powershell
.\.venv\Scripts\python.exe project/train.py --model gru --learning-rate 0.0003 --epochs 30 --split project/result/split.json --final --output-dir project/runs/final
```

## Final SVM training and test evaluation

```powershell
.\.venv\Scripts\python.exe project/train.py --model svm --C 10 --gamma-multiplier 1 --split project/result/split.json --final --output-dir project/runs/final
```

## Predict with CNN

```powershell
.\.venv\Scripts\python.exe project/predict.py --checkpoint project/runs/final/cnn/model.pt recording.wav
```

## Predict with CoAtNet

```powershell
.\.venv\Scripts\python.exe project/predict.py --checkpoint project/runs/final/coatnet/model.pt recording.wav
```

## Predict with GRU

```powershell
.\.venv\Scripts\python.exe project/predict.py --checkpoint project/runs/final/gru/model.pt recording.wav
```

## Predict with SVM

```powershell
.\.venv\Scripts\python.exe project/predict.py --checkpoint project/runs/final/svm/model.joblib recording.wav
```

## Generate figures

```powershell
.\.venv\Scripts\python.exe project/visualization/generate.py
```
