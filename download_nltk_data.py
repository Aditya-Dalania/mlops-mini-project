import nltk
from pathlib import Path

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Create the NLTK data directory
NLTK_DATA_DIR = PROJECT_ROOT / "nltk_data"
NLTK_DATA_DIR.mkdir(exist_ok=True)

# Download required NLTK resources
nltk.download("wordnet", download_dir=str(NLTK_DATA_DIR))
nltk.download("stopwords", download_dir=str(NLTK_DATA_DIR))

print("NLTK resources downloaded successfully.")