"""check_bundle.py only rewrites the committed models/bundle_check.txt when asked (--save).

Without this, every member's set-up check would leave a modified tracked file in git.
The slow checks are replaced by a fixed list here: these tests are about the flag, not the numbers.
"""
import pytest

from ms1_export import check_bundle

FAKE_RESULTS = [("threshold (cell 81)", "0.171", "0.171", True)]


def fake_setup(monkeypatch, tmp_path):
    report = tmp_path / "bundle_check.txt"
    monkeypatch.setattr(check_bundle, "REPORT_PATH", str(report))
    monkeypatch.setattr(check_bundle, "checks", lambda: FAKE_RESULTS)
    monkeypatch.setattr(check_bundle, "load_bundle", lambda: {"versions": {"scikit-learn": "1.7.2"}})
    return report


def test_does_not_write_the_report_by_default(monkeypatch, tmp_path):
    report = fake_setup(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as stop:
        check_bundle.main([])
    assert stop.value.code == 0 and not report.exists()


def test_writes_the_report_with_save(monkeypatch, tmp_path):
    report = fake_setup(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as stop:
        check_bundle.main(["--save"])
    assert stop.value.code == 0 and "ALL CHECKS PASSED" in report.read_text(encoding="utf-8")
