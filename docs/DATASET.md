# Dataset

BlackboxMD is trained and evaluated on the Kaggle **Chest CT-Scan images Dataset**.

| Field | Value |
|---|---|
| Source | Kaggle, "Chest CT-Scan images Dataset" |
| URL | https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images — TODO(confirm): Shraddha to confirm on the Kaggle page |
| Licence | TODO(confirm): copy the licence shown on the Kaggle page |
| Classes (4) | adenocarcinoma, large cell carcinoma, squamous cell carcinoma, normal |
| Files in the original download | 1,000 images (train 613, valid 72, test 315) |
| Unique images (by MD5 of file bytes) | 847, so 153 files are byte-identical copies |

The dataset is **not** stored in this repository. See [scripts/download_data.md](../scripts/download_data.md)
for how to download it into `Data/`.

## Folder layout expected by the code

```
Data/
├── train/
│   ├── adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib/
│   ├── large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa/
│   ├── normal/
│   └── squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa/
├── valid/   (same 4 folder names as train/)
└── test/
    ├── adenocarcinoma/
    ├── large.cell.carcinoma/
    ├── normal/
    └── squamous.cell.carcinoma/
```

The code maps folder names to classes by keyword (`adeno`, `large`, `normal`, `squamous`),
so the long TNM-stage suffixes on the train/valid folders are fine.

## Duplicates

The original train/valid/test folders contain byte-identical files, and 46 of the 315 test
images also appear in train or valid. That is why evaluation is being moved to a
hash-deduplicated split (Phase 2 of the revamp).

## Demo samples

`samples/` holds 2 test images per class (8 files, under 1 MB) so the app and its demo work
without the full dataset. The server uses `Data/test/` when it exists, otherwise `samples/`.
