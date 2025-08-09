# Coffee project

## Project structure
- In [data folder](data/) for each types of data
    - raw_edf <- Electrochemical edf data
    - datasets_classification <- Preprocessed datasets for classification tasks
    - clear_data <- Processed data
    
- In [reports folder](reports/) need to put figures, ML models evaluation etc.

- In [src folder](src/) all fuctions and classes for pipeline building
- In [train folder](src/train) all scripts for train model for taste prediction tasks and quality prediction

## Installation

1. Clone the repo:
```bash
git clone git@github.com:RodionGolovinsky/coffee.git
```

2. Install virtual environment with make:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. Download data from s3 bucket:
    - Put s3 keys into DVC:
    ```
    dvc remote modify --local origin access_key_id YOUR_KEY_ID
    dvc remote modify --local origin secret_access_key YOUR_SECRET_KEY
    ```
    - Pull data:
    ```
    dvc pull
    ```
