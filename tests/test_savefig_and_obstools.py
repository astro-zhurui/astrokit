import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import astrokit as ak
from astrokit.observation.iraf_partner import IRAFPartner
from astrokit.observation.obstools import XinglongObservation
from astrokit.toolbox.plot import savefig


class SavefigAndObstoolsTests(unittest.TestCase):
    def test_savefig_uses_config_dir_download_or_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            with patch.object(ak, "CONFIG", {"DIR_DOWNLOAD": str(tmp_path)}):
                savefig("from_config.png")
            self.assertTrue((tmp_path / "from_config.png").is_file())

            old_cwd = Path.cwd()
            try:
                os.chdir(tmp_path)
                with patch.object(ak, "CONFIG", {}):
                    savefig("from_cwd.pdf", both=True)
            finally:
                os.chdir(old_cwd)
            plt.close(fig)

            self.assertTrue((tmp_path / "from_cwd.png").is_file())
            self.assertTrue((tmp_path / "from_cwd.pdf").is_file())

    def test_xinglong_cal_dsid_bound_reads_packaged_boundary(self):
        lower, upper = XinglongObservation().cal_dSID_bound(dec=40.0, show=False)
        self.assertLess(lower, 0.0)
        self.assertGreater(upper, 0.0)

    def test_iraf_partner_ut2bj_uses_stdlib_utc8(self):
        with tempfile.TemporaryDirectory() as tmp:
            partner = IRAFPartner(tmp, tmp)
            self.assertEqual(partner.ut2bj("2026-12-18T02:00:00"), "2026-12-18 10:00:00")

    def test_version_matches_pyproject(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        self.assertEqual(ak.__version__, data["project"]["version"])


if __name__ == "__main__":
    unittest.main()
