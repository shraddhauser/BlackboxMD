# Troubleshooting

**The UI or API says the model weights are not available (503).**
No usable checkpoint is in `models/`. Run `python scripts/download_weights.py densenet121_v2.pth` and restart the
server.

**The weights download fails with HTTP 404.**
The release asset does not exist (yet). The v1 weights can be used instead:
`python scripts/download_weights.py best_densenet121.pth`. The server then runs v1 without temperature scaling.
The metrics in this repository do not describe v1.

**The weights file fails the SHA256 check.**
The download was cut off or the file is a different one. Run the same command with `--force`.

**`ModuleNotFoundError: No module named 'xai'` or `'server'`.**
Run commands from the repository root.

**`Form data requires "python-multipart" to be installed`.**
Run `pip install -r requirements.txt` in the active virtual environment.

**PowerShell refuses to run `Activate.ps1`.**
Run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window, or use `.venv\Scripts\activate.bat` in `cmd`.

**The page is empty or old after changing files in `frontend/src`.**
FastAPI serves the built files. Run `npm ci` and `npm run build` in `frontend/`, or use `npm run dev`, which forwards
`/api` to port 8000.

**413, 415 or 400 on upload.**
413: over 5 MB or 16 megapixels. 415: not a PNG or JPEG (renaming a DICOM file does not convert it). 400: damaged image.

**An explanation takes very long.**
Integrated Gradients and SHAP are slow on a CPU. Use Grad-CAM only (the default in the UI).

**A test module is skipped or 13 tests are deselected.**
Those tests need a checkpoint. See [TESTING.md](TESTING.md).

**`python evaluate.py --cv 5` cannot find fold checkpoints.**
They are not published. Create them with `python train.py --cv 5` (a GPU is recommended).

**Docker build stops at the weights step.**
Same cause as the 404 above. To build with the v1 weights: `docker build --build-arg WEIGHTS=best_densenet121.pth -t blackboxmd .`
