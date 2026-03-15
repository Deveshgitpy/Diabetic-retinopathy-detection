# Dataset Download Instructions

## APTOS 2019 Blindness Detection

### Option A — Kaggle CLI (Recommended)

```bash
# 1. Install Kaggle CLI
pip install kaggle

# 2. Place your kaggle.json in ~/.kaggle/
#    (Download from https://www.kaggle.com/settings → API → Create New Token)
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 3. Download APTOS 2019
kaggle competitions download -c aptos2019-blindness-detection -p data/
cd data && unzip aptos2019-blindness-detection.zip -d aptos2019/
```

### Option B — Manual Download

1. Go to https://www.kaggle.com/c/aptos2019-blindness-detection/data
2. Download all files
3. Extract into `data/aptos2019/`

### Expected Directory Structure

```
data/
└── aptos2019/
    ├── train.csv
    ├── test.csv
    ├── train_images/
    │   ├── 000c1434d8d7.png
    │   ├── 001639a390f0.png
    │   └── ...  (3,662 images)
    └── test_images/
        ├── 0005cef7a779.png
        └── ...  (1,928 images)
```

### train.csv Format

```
id_code,diagnosis
000c1434d8d7,2
001639a390f0,4
...
```

---

## Kaggle DR 2015 (Optional — for pretraining / data augmentation)

```bash
kaggle competitions download -c diabetic-retinopathy-detection -p data/
cd data && unzip diabetic-retinopathy-detection.zip -d kaggle_dr/
```

> ⚠️ The 2015 dataset is ~35 GB. Downloading and preprocessing may take several hours.

---

## Verify Dataset

```bash
python -c "
import pandas as pd, os

df = pd.read_csv('data/aptos2019/train.csv')
print('Train samples:', len(df))
print('Class distribution:')
print(df['diagnosis'].value_counts().sort_index())

img_dir = 'data/aptos2019/train_images'
files = os.listdir(img_dir)
print(f'\\nImages found: {len(files)}')
"
```

Expected output:
```
Train samples: 3662
Class distribution:
0    1805
1     370
2     999
3     193
4     295
dtype: int64

Images found: 3662
```
