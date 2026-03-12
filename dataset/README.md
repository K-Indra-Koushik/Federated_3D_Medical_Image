# Dataset Directory

Place your 3D medical imaging files here.

## Supported Formats

- NIfTI (.nii)
- NIfTI Compressed (.nii.gz)

## Public Datasets

You can use public datasets such as:

1. **BraTS (Brain Tumor Segmentation)**
   - URL: https://www.med.upenn.edu/cbica/brats2020/data.html
   - Contains 3D MRI brain scans

2. **Medical Segmentation Decathlon**
   - URL: http://medicaldecathlon.com/
   - Multiple organ datasets

3. **ADNI (Alzheimer's Disease Neuroimaging Initiative)**
   - URL: http://adni.loni.usc.edu/
   - Brain MRI scans

## Usage

```bash
# If you don't have real data, the system will use synthetic data
python train_federated.py

# To use real data from this directory
python train_federated.py --data_dir dataset
```

## Note

If this directory is empty, the system automatically generates synthetic 3D brain-like volumes for training and testing.
