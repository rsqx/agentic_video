import importlib.util
from pathlib import Path

import pytest
from packaging.requirements import Requirement

spec = importlib.util.spec_from_file_location("environment_check", Path(__file__).parents[1] / "scripts/maintenance/check_environment.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_nested_requirements_and_cycle(tmp_path):
    (tmp_path / "sub").mkdir()
    root = tmp_path / "requirements.txt"
    root.write_text("-r sub/runtime.txt\nmissing-test; python_version < '2'\n")
    nested = tmp_path / "sub/runtime.txt"
    nested.write_text("numpy>=1 # comment\n")
    assert [r.name for r in checker.read_requirements(root)] == ["numpy"]
    nested.write_text("-r ../requirements.txt\n")
    with pytest.raises(ValueError, match="Cyclic"):
        list(checker.read_requirements(root))


def test_version_checks_report_missing_and_conflicting_packages():
    errors = checker.check_versions([Requirement("torch==2.4.1"), Requirement("peft<1")], {"torch": "2.13.0"})
    assert len(errors) == 2
    assert "does not satisfy" in errors[0]
    assert "Missing peft" in errors[1]
    assert not checker.check_versions([Requirement("torch==2.4.1")], {"torch": "2.4.1+cu121"})


def test_inherited_venv_is_rejected(tmp_path):
    (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
    assert not checker.isolated_environment(tmp_path)
    (tmp_path / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    assert checker.isolated_environment(tmp_path)
