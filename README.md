# xie2020-eeg
This repository was created to reproduce experiments in</br>
[Visual Imagery and Perception Share Neural Representations in the Alpha Frequency Band](https://www.sciencedirect.com/science/article/pii/S096098222030590X)

## Environment Setting
1. Create the environment and install libraries
```
chmod +x setup.sh
./setup.sh
```

Before running `setup.sh`, check the [PyTorch Previous Versions](https://pytorch.org/get-started/previous-versions/)
page and select a PyTorch version and CUDA build compatible with the CUDA version supported by your PC.
Update the PyTorch version numbers and the `--index-url` in the PyTorch installation block in `setup.sh`
with the command shown on that page. If your PC does not support CUDA, use the CPU installation command
instead by setting the index URL to `https://download.pytorch.org/whl/cpu`.

2. Jupyter notebook kernel connection
```
conda activate neuro-decode
python -m ipykernel install --user --name neuro --display-name neuro
```
`ipykernel` is installed by `setup.sh` through `requirements.txt`, so it does not need to be installed separately.

## Data available

### Download
Data is provided at [https://osf.io/ykp9w/](https://osf.io/ykp9w/overview).
To download, run the command below.
```
chmod +x data_download.sh
./data_download.sh
```

### Directory
```
data
├── 📁 PreprocData
│   ├── 📁 subj01
│   │   ├── 📈 img.mat            # Imagery EEG
│   │   ├── 📄 info_channel.mat   # EEG Channel Information
│   │   └── 📉 per.mat            # Perception EEG
│   ├── 📁 subj02
│   ├── ...
│   ├── 📁 subj38
│   └── 📄 channel_labels.mat
├── 📁 RawData
│   ├── 📁 subj01
│   │   ├── 📁 img   # Imagery
│   │   │   ├── 📈 xxx.eeg   # binary data file, containing the voltage values of the EEG
│   │   │   ├── 📄 xxx.vhdr  # text header file, containing the meta data
│   │   │   └── 📄 xxx.vmrk  # text marker file, containing information about events
│   │   └── 📁 per   # Perception
│   │       ├── 📉 xxx.eeg
│   │       ├── 📄 xxx.vhdr
│   │       └── 📄 xxx.vmrk
│   ├── 📁 subj02
│   ├── ...
│   └── 📁 subj38
└── 📄 readme.txt   # Data Description
```

### PreprocData Issue

| Subject | Perception | Imagery |
|---|---|---|
| `subj06` | 80 | 78 |
| `subj11` | 80 | 79 |
| `subj20` | 80 | 57 |
| `subj32` | 80 | 78 |
| `subj33` | 80 | 79 |

- **Add up** the number of trials in 2 sessions
- It is unclear **how many trials came from which sessions**.
- This can be found only by **analyzing** `RawData`.

> ⚠️ **Missing Data**
> - Remove subj12, subj37


## Data preprocessing
Run the script below for preprocessing. This step operates on `PreprocData` (already filtered/ICA-cleaned),</br>
not raw EEG. `preprocess_data.py` applies Morlet wavelet time-frequency analysis and</br>
baseline dB normalization to the data, then crops and downsamples the result before saving it as a `.npy` file.
```
python preprocess_xie2020_tfr.py \
  --input-dir data/Danier_2020/PreprocData \
  --output-dir data/Danier_2020/PreprocTFR
```
If overwrite is necessary, add `--overwrite` to the command:
```
python preprocess_xie2020_tfr.py \
  --input-dir data/Danier_2020/PreprocData \
  --output-dir data/Danier_2020/PreprocTFR \
  --overwrite
```


## MVPA Cross Decoding
Cross decoding experiments are possible in `binary_classification_mvpa.ipynb`.</br>
It supports experiments on three bands by changing the `band (theta, alpha, beta)`.

## Result
- Theta (5-7 Hz)
![Theta](assets/result_theta.png)

- **Alpha (8-13 Hz)**
![Alpha](assets/result_alpha.png)

- Beta (14-31 Hz)
![Beta](assets/result_beta.png)

The shared neural representation between Perception and Imagery is observed only in the **alpha band (8-13 Hz)**, consistent with the paper.
> ⚠️ However, because the implementation code is different, the time interval in which the shared expression appears may differ from the paper.

## Reference
```
Xie, Siying, Daniel Kaiser, and Radoslaw M. Cichy.
"Visual imagery and perception share neural representations in the alpha frequency band."
Current Biology 30.13 (2020): 2621-2627.
```