from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

# Load model (fixed + optimized)
summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    device=-1   # force CPU (avoids CUDA warning)
)

@app.route("/", methods=["GET", "POST"])
def home():
    summary = ""
    text = ""
    error = ""

    if request.method == "POST":
        text = request.form.get("text", "")

        if text.strip() == "":
            error = "⚠️ Please enter some text"
        elif len(text.split()) < 20:
            error = "⚠️ Please enter at least 20 words for better summarization"
        else:
            try:
                result = summarizer(
                    text,
                    max_length=40,
                    min_length=15,
                    do_sample=False
                )
                summary = result[0]['summary_text']
            except Exception as e:
                error = "❌ Error generating summary"

    return render_template("index.html", summary=summary, text=text, error=error)

if __name__ == "__main__":
    app.run(debug=True)