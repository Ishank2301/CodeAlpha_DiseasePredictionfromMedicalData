import unittest
from unittest.mock import patch
from pathlib import Path
from src.predict import get_model


class MissingModel(unittest.TestCase):
    def test_missing_checkpoint(self):
        get_model.cache_clear()
        with patch("src.predict.MODEL_PATH", Path("missing.pkl")):
            with self.assertRaises(FileNotFoundError):
                get_model()
