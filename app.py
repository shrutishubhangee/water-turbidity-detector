from flask import Flask, render_template, request, redirect, url_for, flash
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
import numpy as np
import os
import datetime

app = Flask(__name__)
app.secret_key = "your_secret_key"
app.config['UPLOAD_FOLDER'] = 'static/reports'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ----------------------------
# Load TFLite Model
# ----------------------------
MODEL_PATH = "water_quality_model.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ----------------------------
# Constants
# ----------------------------
CLASS_NAMES = ["range_0_to_1", "range_1_to_3", "range_3_to_5", "range_over_5"]

DISPLAY_TEXT = {
    "range_0_to_1": "Water Turbidity: Less than 1 NTU",
    "range_1_to_3": "Water Turbidity: 1–3 NTU",
    "range_3_to_5": "Water Turbidity: 3–5 NTU",
    "range_over_5": "Water Turbidity: More than 5 NTU"
}

RESULT_CLASS_MAP = {
    "range_0_to_1": "safe",
    "range_1_to_3": "amber",
    "range_3_to_5": "warning",
    "range_over_5": "danger"
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# ----------------------------
# Track Last Uploaded Image
# ----------------------------
last_uploaded_path = None

# ----------------------------
# Helper Functions
# ----------------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("Uploaded file is not a valid image.")
    img = img.resize((224, 224))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_image(img_path):
    img_input = preprocess_image(img_path)
    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    pred_class = CLASS_NAMES[np.argmax(preds)]
    return pred_class

# ----------------------------
# Routes
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    global last_uploaded_path

    # Always reset state on GET (refresh)
    image_url = None
    label = None
    result_class = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            flash("No file selected. Please choose an image.")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Unsupported file type. Please upload a JPG or PNG image.")
            return redirect(request.url)

        # Delete previous image
        if last_uploaded_path and os.path.exists(last_uploaded_path):
            os.remove(last_uploaded_path)
            last_uploaded_path = None

        # Save new image
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        last_uploaded_path = filepath

        try:
            pred_class = predict_image(filepath)
            label = DISPLAY_TEXT[pred_class]
            result_class = RESULT_CLASS_MAP[pred_class]
            # Add cache-busting query string to image URL
            image_url = url_for('static', filename=f'reports/{filename}') + f"?v={timestamp}"
        except ValueError as e:
            flash(str(e))
            os.remove(filepath)
            last_uploaded_path = None
            return redirect(request.url)

    return render_template("index.html",
                           image_url=image_url,
                           label=label,
                           result_class=result_class)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')