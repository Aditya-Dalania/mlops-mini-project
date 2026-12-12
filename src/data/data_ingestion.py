# Data Ingestion module 

import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
from src.logger import get_logger

logger = get_logger(os.path.basename(__file__))

def load_params(params_path: str) -> dict:
    logger.info("Loading parameters from: %s", params_path)

    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)

        logger.info("Parameters loaded successfully")
        return params

    except FileNotFoundError:
        logger.exception("Parameter file not found: %s", params_path)
        raise

    except yaml.YAMLError:
        logger.exception("Invalid YAML configuration in: %s", params_path)
        raise


def load_data(data_url: str) -> pd.DataFrame:
    logger.info("Loading dataset from: %s", data_url)

    try:
        df = pd.read_csv(data_url)

        logger.info(
            "Dataset loaded successfully. Rows: %d, Columns: %d",
            df.shape[0],
            df.shape[1]
        )

        return df

    except pd.errors.ParserError:
        logger.exception("CSV parsing failed")
        raise

    except Exception:
        logger.exception("Unexpected error while loading dataset")
        raise



def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting data preprocessing")

    try:
        initial_rows = len(df)

        df = df.drop(columns=['tweet_id'])

        final_df = df[df['sentiment'].isin(['happiness', 'sadness'])].copy()

        final_df['sentiment'] = final_df['sentiment'].replace({
            'happiness': 1,
            'sadness': 0
        })

        removed_rows = initial_rows - len(final_df)

        logger.info("Initial rows: %d", initial_rows)
        logger.info("Rows removed during filtering: %d", removed_rows)
        logger.info("Final rows after preprocessing: %d", len(final_df))
        logger.info("Final columns: %s", list(final_df.columns))

        return final_df

    except KeyError:
        logger.exception("Required column missing during preprocessing")
        raise

    except Exception:
        logger.exception("Unexpected error during preprocessing")
        raise

def save_data(train_data, test_data, data_path):

    logger.info("Starting data saving process")

    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)

        train_path = os.path.join(raw_data_path, "train.csv")
        test_path = os.path.join(raw_data_path, "test.csv")

        train_data.to_csv(train_path, index=False)
        logger.info(
            "Training data saved. Rows: %d, Path: %s",
            len(train_data),
            train_path
        )

        test_data.to_csv(test_path, index=False)
        logger.info(
            "Testing data saved. Rows: %d, Path: %s",
            len(test_data),
            test_path
        )

    except Exception:
        logger.exception("Failed to save training or testing data")
        raise

def main():
    logger.info("========== Data Ingestion Started ==========")

    try:
        params = load_params(params_path='params.yaml')
        test_size = params['data_ingestion']['test_size']

        logger.info("Train-test split ratio: %s", test_size)

        df = load_data(
            data_url='https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv'
        )

        final_df = preprocess_data(df)

        train_data, test_data = train_test_split(
            final_df,
            test_size=test_size,
            random_state=42
        )

        logger.info(
            "Data split completed. Training rows: %d, Testing rows: %d",
            len(train_data),
            len(test_data)
        )

        save_data(train_data, test_data, data_path='./data')

        logger.info("========== Data Ingestion Completed Successfully ==========")

    except Exception:
        logger.exception("Data ingestion pipeline failed")
        raise

if __name__ == '__main__':
    main()