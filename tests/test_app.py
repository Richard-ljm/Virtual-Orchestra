"""Streamlit integration test using only the checked-in listening examples."""
import unittest
from streamlit.testing.v1 import AppTest
from orchestra.data import ROOT


class AppTests(unittest.TestCase):
    def test_controls_and_inference(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("16-bit" in c.value for c in app.caption))
        app.selectbox[0].set_value("brahms-rest-return").run()
        app.radio[0].set_value("gated").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)
        app.segmented_control[0].set_value("Compare").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 5)
        app.radio[0].set_value("test").run()
        self.assertFalse(app.exception)
        app.segmented_control[0].set_value("Training").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "1,622")
