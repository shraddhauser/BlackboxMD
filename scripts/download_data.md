# Downloading the dataset (manual)

The dataset is not committed to this repository. To train or evaluate, download it from Kaggle:

1. Sign in to Kaggle and open the dataset page listed in [docs/DATASET.md](../docs/DATASET.md).
2. Accept the dataset's terms if Kaggle asks, then click **Download** (a zip file).
3. Unzip it. Inside you will find a folder (usually `Data/`) containing `train/`, `valid/` and `test/`.
4. Move that folder to the repository root so that you have `Data/train`, `Data/valid` and `Data/test`.
5. Check the layout:

   ```bash
   # Linux/macOS
   find Data -type f | wc -l      # expect 1000
   ```

   ```powershell
   # Windows PowerShell
   (Get-ChildItem Data -Recurse -File).Count   # expect 1000
   ```

Optional, with the Kaggle CLI (needs `~/.kaggle/kaggle.json` with your own API token; never commit it):

```bash
pip install kaggle
kaggle datasets download -d mohamedhanyyy/chest-ctscan-images -p . --unzip
```

`Data/` is in `.gitignore`, so it will not be committed by accident.
