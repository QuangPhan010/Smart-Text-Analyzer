import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox

from design import Ui_MainWindow
import nlp_utils


class MainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # Connect buttons
        self.ui.openFileButton.clicked.connect(self.open_file)
        self.ui.clearButton.clicked.connect(self.clear_text)

        self.ui.tokenizeButton.clicked.connect(self.do_tokenize)
        self.ui.stopwordsButton.clicked.connect(self.do_remove_stopwords)
        self.ui.statsButton.clicked.connect(self.do_statistics)
        self.ui.top10Button.clicked.connect(self.do_top10)
        self.ui.sentimentButton.clicked.connect(self.do_sentiment)
        self.ui.negativeButton.clicked.connect(self.show_negative_sentences)

        self.ui.inputTextEdit.textChanged.connect(self.update_text_info)

        self.last_sentiment_result = None

    # -------- Utility --------
    def get_input_text(self):
        return self.ui.inputTextEdit.toPlainText().strip()

    def show_result(self, text):
        self.ui.resultTextEdit.setPlainText(text)

    # -------- File --------
    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open file", "", "Text files (*.txt)")
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.ui.inputTextEdit.setPlainText(f.read())
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def clear_text(self):
        self.ui.inputTextEdit.clear()
        self.ui.resultTextEdit.clear()

    def update_text_info(self):
        text = self.ui.inputTextEdit.toPlainText()
        lines = len(text.splitlines())
        chars = len(text)
        self.ui.infoLabel.setText(f"Lines: {lines} | Characters: {chars}")

    # -------- NLP functions --------
    def do_tokenize(self):
        text = self.get_input_text()
        if not text:
            return

        tokens = nlp_utils.tokenize_text(text)
        output = "TOKENS:\n" + ", ".join(tokens)
        self.show_result(output)

    def do_remove_stopwords(self):
        text = self.get_input_text()
        if not text:
            return

        words = nlp_utils.preprocess_text(text)
        output = "WORDS AFTER REMOVING STOPWORDS:\n" + ", ".join(words)
        self.show_result(output)

    def do_statistics(self):
        text = self.get_input_text()
        if not text:
            return

        words = nlp_utils.preprocess_text(text)
        total, unique, freq = nlp_utils.word_statistics(words)

        result = []
        result.append(f"Total words: {total}")
        result.append(f"Unique words: {unique}")
        result.append("\nWord frequency:")

        for w, c in freq.items():
            result.append(f"{w} : {c}")

        self.show_result("\n".join(result))

    def do_top10(self):
        text = self.get_input_text()
        if not text:
            return

        words = nlp_utils.preprocess_text(text)
        _, _, freq = nlp_utils.word_statistics(words)
        top10 = nlp_utils.top_10_words(freq)

        result = ["TOP 10 WORDS:"]
        for w, c in top10:
            result.append(f"{w} : {c}")

        self.show_result("\n".join(result))

    def do_sentiment(self):
        text = self.get_input_text()
        if not text:
            return

        res = nlp_utils.sentiment_analysis(text)
        self.last_sentiment_result = res

        result = []
        result.append(f"Positive sentences: {len(res['positive'])}")
        result.append(f"Neutral sentences: {len(res['neutral'])}")
        result.append(f"Negative sentences: {len(res['negative'])}")

        self.show_result("\n".join(result))

    def show_negative_sentences(self):
        if not self.last_sentiment_result:
            self.show_result("Please run Sentiment Analysis first.")
            return

        negatives = self.last_sentiment_result["negative"]
        if not negatives:
            self.show_result("No negative sentences found.")
            return

        result = ["NEGATIVE SENTENCES:\n"]
        for s in negatives:
            result.append("- " + s)

        self.show_result("\n".join(result))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec_())
