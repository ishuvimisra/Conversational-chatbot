from flask import Flask, render_template, request, jsonify
import os

# Assuming you have these custom modules built properly!
from utils.file_loader import load_file, split_text
from models.llm import create_vectorstore, create_qa_chain

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Global variables for the RAG state
vectorstore = None
qa_chain = None

# Ensure the upload directory exists before we start
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    global vectorstore, qa_chain

    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    model_name = request.form.get("model", "llama2") # Default to llama2 if none provided

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        # Your custom logic
        text = load_file(filepath)
        chunks = split_text(text)
        vectorstore = create_vectorstore(chunks, model_name)
        qa_chain = create_qa_chain(vectorstore, model_name)
        
        print(f"File '{file.filename}' processed. QA chain created using model '{model_name}'.")
        return jsonify({"message": "File processed successfully"})
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route("/ask", methods=["POST"])
def ask():
    global qa_chain

    if qa_chain is None:
        return jsonify({"error": "Upload a file first to initialize the AI!"}), 400

    question = request.json.get("question")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        # Assuming your invoke method returns a string or a dict with an 'answer' key
        answer = qa_chain.invoke(question)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": f"Failed to get an answer: {str(e)}"}), 500


if __name__ == "__main__":
    # The true way to run it
    app.run(debug=True)