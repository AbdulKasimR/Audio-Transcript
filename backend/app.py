from flask import Flask, render_template, request
import os
from whisper import load_model  # Make sure you installed openai-whisper

# Serve project-wide static files from top-level `static/` and templates from the backend/templates folder
app = Flask(__name__, static_folder="../static", template_folder="templates")
UPLOAD_FOLDER = "audio"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Whisper model once
whisper_model = load_model("base")  

@app.route("/", methods=["GET", "POST"])
def home():
    transcript = ""
    summary = ""

    if request.method == "POST":
        # Check if file part is in request
        if "audio_file" not in request.files:
            return "No file part in request", 400

        file = request.files["audio_file"]

        if file.filename == "":
            return "No file selected", 400

        # Save file
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        # Transcribe
        result = whisper_model.transcribe(path)
        transcript = result["text"]

        # Simple summary (example: first 100 characters)
        summary = transcript[:100] + "..." if len(transcript) > 100 else transcript

    return render_template("index.html", transcript=transcript, summary=summary)


from flask import jsonify

@app.route('/api/transcribe', methods=['POST'])
def api_transcribe():
    # Handles AJAX uploads and returns JSON
    if 'audio_file' not in request.files:
        return jsonify({'error': 'No file part in request'}), 400

    f = request.files['audio_file']
    if f.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = f.filename
    path = os.path.join(UPLOAD_FOLDER, filename)
    f.save(path)

    try:
        result = whisper_model.transcribe(path)
        transcript = result.get('text', '')
        summary = transcript[:100] + '...' if len(transcript) > 100 else transcript
        return jsonify({'transcript': transcript, 'summary': summary})
    except Exception as e:
        return jsonify({'error': 'Transcription failed', 'details': str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
