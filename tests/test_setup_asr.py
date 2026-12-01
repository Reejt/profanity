import builtins
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from setup_asr import provision_model


class SetupASRTests(unittest.TestCase):
    def test_provision_model_downloads_to_the_resolved_output(self):
        with tempfile.TemporaryDirectory() as output_directory:
            output = Path(output_directory) / "model"
            with patch(
                "faster_whisper.utils.download_model", return_value=str(output.resolve())
            ) as download_model:
                downloaded = provision_model("small", output)

        self.assertEqual(downloaded, output.resolve())
        download_model.assert_called_once_with("small", output_dir=str(output.resolve()))

    def test_provision_model_explains_the_missing_runtime(self):
        real_import = builtins.__import__

        def imported(name, *args, **kwargs):
            if name == "faster_whisper.utils":
                raise ImportError("missing")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=imported):
            with self.assertRaisesRegex(SystemExit, "pip install -r requirements.txt"):
                provision_model("small", Path("model"))


if __name__ == "__main__":
    unittest.main()
