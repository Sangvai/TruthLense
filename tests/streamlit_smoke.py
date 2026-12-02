import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def button(app, label):
    return next(item for item in app.button if item.label == label)


def smoke_test():
    with TemporaryDirectory() as directory:
        database = Path(directory) / "smoke.sqlite3"
        with patch.dict(os.environ, {
            "GEMINI_API_KEY": "",
            "TRUTHLENS_DB_PATH": str(database),
        }):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
            assert not app.exception
            assert [item.label for item in app.checkbox] == ["Save this case locally"]
            assert any(item.label == "Public source URLs" for item in app.text_area)
            button(app, "Run investigation").click().run()
            assert any("Paste a message" in warning.value for warning in app.warning)

            app.text_area[0].input("A recruiter says the fee is INR 499.")
            button(app, "Run investigation").click().run()
            assert any("GEMINI_API_KEY" in error.value for error in app.error)

            button(app, "Run sample case").click().run()
            assert not app.exception
            assert any("Sample evidence" in item.value for item in app.info)
            assert [(item.label, item.value) for item in app.metric] == [
                ("Supported", "2"), ("Contradicted", "1"),
                ("Conflicting evidence", "1"), ("Insufficient evidence", "1"),
            ]
            assert list(app.dataframe[0].value["Claim"]) == ["C1", "C2", "C3", "C4", "C5"]
            assert set(app.dataframe[1].value["Date type"]) == {"Event", "Publication"}
            assert any("Unknown" == value for value in app.dataframe[1].value["Date"])
            assert not database.exists()

            save = next(item for item in app.checkbox if item.label == "Save this case locally")
            save.check()
            button(app, "Run sample case").click().run()
            assert not app.exception and database.is_file()

            new_session = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
            button(new_session, "Open case").click().run()
            assert not new_session.exception
            assert len(new_session.metric) == 4
            assert len(new_session.dataframe[0].value) == 5
    print("Streamlit smoke passed: sample, report, opt-in persistence, reopen, and input errors.")


if __name__ == "__main__":
    smoke_test()
