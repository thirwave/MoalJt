# Jittor Implementation of MoAL(CVPR25)




> Haowei Lin

> [**Knowledge Memorization and Rumination for Pre-trained Model-based Class-Incremental Learning**](https://github.com/Zi-Jian-Gao/Moal)<br>
## Installation
* Setup conda environment .
```bash
conda create -y -n moal python=3.12
conda activate moal
```
* Install Jittor .
```bash
python3.12 -m pip install jittor
python3.12 -m jittor.test.test_example
python3.12 -m jittor.test.test_cudnn_op
```
* Install requirements .
```bash
cd Moal-jt
pip install -r requirements.txt
```

## Dataset
  [![CIFAR100](https://img.shields.io/badge/dataset-CIFAR100-%3CCOLOR%3E.svg)](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) 
* The dataset will be automatically downloaded by the code.
* When training , you should specify the folder of your dataset in `utils/data.py`.

```python
  def download_data(self):
     assert 0,"You should specify the folder of your dataset"
     train_dir = '[DATA-PATH]/train/'
     test_dir = '[DATA-PATH]/val/'
```
## Pretrained Weight
  [![PTM](https://img.shields.io/badge/PTM-vit_base_patch16_224-orange)](https://github.com/google-research/vision_transformer)
* Will be automatically downloaded by the code.
## Train
```bash
python main.py --config=exps/Moal_cifar224.json
```
You can change the config in json file.
## Logs
Once the above trainings and evaluations are completed, the logs will be at `/logs/adapt_ac_com_sdc_ema_auto/cifar224/5000/0/10`

* I also provide trained logs of both `Jittor` and original `Pytorch` version at `/MyLog/jittor` and `/MyLog/pytorch` which are implemented on an NVIDIA 4090 with above settings.
  ### Results
     #### Average Accuracy
    | Task ID     | Classes     | Jittor      | PyTorch      | 
    |------------|:------------:|:------------:|:------------:|
    | 0 |   0-10   |   97.60   |   98.90   |
    | 1 |   0-20   |   95.93   |   98.10   |
    | 2 |   0-30   |   94.89   |   97.51   |
    | 3 |   0-40   |   94.08   |   96.96   |
    | 4 |   0-50   |   93.33   |   96.41   |
    | 5 |   0-60   |   92.55   |   95.88   |
    | 6 |   0-70   |   91.91   |   95.45   |
    | 7 |   0-80   |   91.20   |   94.91   |
    | 8 |   0-90   |   90.56   |   94.43   |
    | 9 |   0-100   |   89.97   |   94.00   |
     #### New Classes Accuracy
    | Task ID | New Classes | Jittor | PyTorch |
    |---------|:-------------:|:------------:|:-------------:|
    | 0 | 00-09 | 97.6 | 98.9 |
    | 1 | 10-19 | 93.5 | 96.8 |
    | 2 | 20-29 | 95.8 | 97.4 |
    | 3 | 30-39 | 91.6 | 95.3 |
    | 4 | 40-49 | 91.5 | 95.4 |
    | 5 | 50-59 | 87.6 | 94.1 |
    | 6 | 60-69 | 91.0 | 95.6 |
    | 7 | 70-79 | 81.4 | 87.4 |
    | 8 | 80-89 | 86.6 | 94.5 |
    | 9 | 90-99 | 86.4 | 93.3 |
     #### Old Classes Accuracy
    | Task ID | Jittor | PyTorch |
    |---------|:----------------:|:-----------------:|
    | 1 | 95.00 | 97.80 |
    | 2 | 91.35 | 95.80 |
    | 3 | 91.63 | 95.30 |
    | 4 | 90.08 | 93.95 |
    | 5 | 88.84 | 93.00 |
    | 6 | 87.63 | 92.45 |
    | 7 | 86.87 | 91.63 |
    | 8 | 85.29 | 90.18 |
    | 9 | 84.48 | 89.69 |
     #### Figures
     <img src="Moal-jt/figs/Output.jpg" width="100%">
     
  ### Others
  * It takes around 6 hours 38 mins for Jittor while it is 6 hours 5 mins for Pytorch