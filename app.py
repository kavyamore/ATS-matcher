from flask import *
from nltk.corpus import stopwords
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from string import punctuation
from PyPDF2 import PdfReader

app = Flask(__name__)

wnl = WordNetLemmatizer()
tv = TfidfVectorizer()

def cleaner(text):
    text=text.lower()
    text = word_tokenize(text)
    text = [t for t in text if t not in punctuation]
    text = [t for t in text if t not in stopwords.words("english")]
    text = [wnl.lemmatize(t) for t in text ]
    text = ",".join(text)
    return text

def extract_PDF(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text = text + page.extract_text()
    return text

@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "POST":
        resume_pdf = request.files.get("resume_pdf")
        jd_pdf = request.files.get("jd_pdf")
        resume_text = extract_PDF(resume_pdf)
        jd_text = extract_PDF(jd_pdf)

        clean_resume = cleaner(resume_text)
        clean_jd = cleaner(jd_text)

        vectors = tv.fit_transform([clean_resume,clean_jd])
        cs = cosine_similarity(vectors[0],vectors[1]).flatten()[0]
        cs = str(round(cs*100,2))
        msg = "Your Score is : "+cs
        return render_template("home.html",msg = msg)

    else:
        return render_template("home.html")

if __name__ == "__main__":
    app.run(use_reloader = True, debug = True)