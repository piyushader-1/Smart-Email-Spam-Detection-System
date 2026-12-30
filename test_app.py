import os
import tempfile
import unittest
import app as spam_app


class SmartSpamAppTests(unittest.TestCase):
    def setUp(self):
        self.db_fd, self.temp_db_path = tempfile.mkstemp(suffix=".db")
        self.orig_db_path = spam_app.DB_PATH
        spam_app.DB_PATH = self.temp_db_path
        spam_app.init_db()
        spam_app.app.config["TESTING"] = True
        self.client = spam_app.app.test_client()

    def tearDown(self):
        spam_app.DB_PATH = self.orig_db_path
        os.close(self.db_fd)
        if os.path.exists(self.temp_db_path):
            os.remove(self.temp_db_path)

    def test_home_page_and_static_assets(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Smart Spam Detector", resp.data)
        self.assertNotIn(b"Model not found", resp.data)

        css_resp = self.client.get("/static/css/style.css")
        self.assertEqual(css_resp.status_code, 200)
        css_resp.close()

        js_resp = self.client.get("/static/js/script.js")
        self.assertEqual(js_resp.status_code, 200)
        js_resp.close()

    def test_about_page(self):
        resp = self.client.get("/about")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"About Smart Spam Detector", resp.data)

    def test_predict_empty_input(self):
        resp = self.client.post("/predict", data={"email_content": "   "})
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Please enter or paste an email message", resp.data)

    def test_predict_spam_and_ham_and_history_crud(self):
        # Predict spam (should be SPAM and not saturate at flat 100%)
        label, conf, spam_prob = spam_app.analyze_email(
            "Congratulations! You have won a free cash prize reward. Click here to claim your exclusive gift card offer today!"
        )
        self.assertEqual(label, "SPAM")
        self.assertGreater(spam_prob, 80.0)
        self.assertLess(spam_prob, 100.0)
        self.assertEqual(conf, spam_prob)

        spam_resp = self.client.post(
            "/predict",
            data={"email_content": "Claim your free cash reward! Exclusive offer ends today."},
        )
        self.assertEqual(spam_resp.status_code, 200)
        self.assertIn(b"SPAM DETECTED", spam_resp.data)

        # Predict ham
        ham_resp = self.client.post(
            "/predict",
            data={"email_content": "Your appointment is confirmed for this afternoon at the campus."},
        )
        self.assertEqual(ham_resp.status_code, 200)
        self.assertIn(b"NOT SPAM (HAM)", ham_resp.data)

        # History all
        hist_resp = self.client.get("/history")
        self.assertEqual(hist_resp.status_code, 200)
        self.assertIn(b"Claim your free cash reward", hist_resp.data)
        self.assertIn(b"Your appointment is confirmed", hist_resp.data)

        # History filter SPAM
        spam_filter = self.client.get("/history?filter=SPAM")
        self.assertEqual(spam_filter.status_code, 200)
        self.assertIn(b"Claim your free cash reward", spam_filter.data)
        self.assertNotIn(b"Your appointment is confirmed", spam_filter.data)

        # History search
        search_resp = self.client.get("/history?search=appointment")
        self.assertEqual(search_resp.status_code, 200)
        self.assertIn(b"Your appointment is confirmed", search_resp.data)
        self.assertNotIn(b"Claim your free cash reward", search_resp.data)

        # Delete single record (id=1)
        del_resp = self.client.post("/delete/1", follow_redirects=True)
        self.assertEqual(del_resp.status_code, 200)
        self.assertIn(b"Prediction record deleted successfully", del_resp.data)
        self.assertNotIn(b"Claim your free cash reward", del_resp.data)

        # Clear all history
        clear_resp = self.client.post("/clear-history", follow_redirects=True)
        self.assertEqual(clear_resp.status_code, 200)
        self.assertIn(b"All prediction history has been cleared", clear_resp.data)
        self.assertIn(b"No records found", clear_resp.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
