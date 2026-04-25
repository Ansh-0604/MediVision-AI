import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, redirect, url_for, request, jsonify, session
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import google.generativeai as genai

# ----------------------
# Flask Config
# ----------------------
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

genai.configure(api_key="API_KEY")
app.secret_key = "secretkey"

# ----------------------
# Load Models
# ----------------------
mobilenet_model = tf.keras.models.load_model("model/mobilenetv2_chest_xray_model.keras")
resnet_model = tf.keras.models.load_model("model/ResNet_final.keras")
efficientnet_model = tf.keras.models.load_model("model/efficientnet_final.keras")

class_names = ["NORMAL", "PNEUMONIA", "TUBERCULOSIS"]

# ----------------------
# Preprocessing
# ----------------------
def preprocess(image_path, size):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(size)
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

# ----------------------
# GradCAM
# ----------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(img_array)

        if isinstance(predictions, list):
            predictions = predictions[0]

        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        raise ValueError("Gradients are None. Check last_conv_layer_name.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ✅ ONLY CHANGE HERE
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap)

    return heatmap.numpy()

# ----------------------
# Save GradCAM
# ----------------------
def save_cam(image_path, heatmap, tag):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (160,160))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    

    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_HOT)

    superimposed = heatmap * 0.4 + img
    superimposed = superimposed.astype("uint8")

    path = image_path.replace(".", f"_{tag}.")
    cv2.imwrite(path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))
    return path

# ----------------------
# Mask Important Region
# ----------------------
def mask_region(image_path, heatmap, threshold=0.7):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (160,160))

    mask = heatmap > threshold
    mask = np.stack([mask]*3, axis=-1)

    img[mask] = 255

    path = image_path.replace(".", "_masked.")
    cv2.imwrite(path, img)
    return path


# ----------------------
# Gemini Explanation
# ----------------------
def generate_explanation(image_path, prediction, masked_prediction):
    model = genai.GenerativeModel("gemini-3.1-flash-lite-preview")
    image = Image.open(image_path)

    prompt = f"""
You are an expert radiologist.

Original Prediction: {prediction}
Masked Prediction: {masked_prediction}

Explain:
- Activated regions
- Pattern (opacity, consolidation)
- Model importance
- Clinical relevance
- Conclusion

Keep it short.
"""

    response = model.generate_content([prompt, image])
    return response.text

# ----------------------
# Route
# ----------------------
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":
        file = request.files["file"]
        filename = secure_filename(file.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        # preprocess
        img_m = preprocess(path, (160,160))
        img_r = preprocess(path, (224,224))
        img_e = preprocess(path, (224,224))

        # predictions
        p_m = mobilenet_model.predict(img_m)
        probs = p_m[0]
        prob_dict = {
          "NORMAL": float(probs[0]) * 100,
          "PNEUMONIA": float(probs[1]) * 100,
          "TUBERCULOSIS": float(probs[2]) * 100
          }

        pred_class = np.argmax(p_m)
        confidence = float(np.max(p_m)) * 100
        prediction = class_names[pred_class]

        # GradCAMs
        h_m = make_gradcam_heatmap(img_m, mobilenet_model, "Conv_1")
        h_r = make_gradcam_heatmap(img_r, resnet_model, "conv5_block3_out")
        h_e = make_gradcam_heatmap(img_e, efficientnet_model, "top_conv")

        # resize
        h_m = cv2.resize(h_m, (160,160))
        h_r = cv2.resize(h_r, (160,160))
        h_e = cv2.resize(h_e, (160,160))

        # save separate heatmaps
        gradcam_m = save_cam(path, h_m, "m")
        gradcam_r = save_cam(path, h_r, "r")
        gradcam_e = save_cam(path, h_e, "e")

        # masking using MobileNet heatmap
        masked_path = mask_region(path, h_m)
        masked_img = preprocess(masked_path, (160,160))
        masked_pred = mobilenet_model.predict(masked_img)

        masked_class = np.argmax(masked_pred)
        masked_prediction = class_names[masked_class]
        masked_confidence = float(np.max(masked_pred)) * 100
        confidence_drop = confidence - masked_confidence
        if confidence_drop > 20:
            trust = "High Trust"
        elif confidence_drop > 10:
            trust = "Moderate Trust"
        else:
            trust = "Low Trust"

        # store
        session["prediction"] = prediction
        session["confidence"] = confidence
        session["image_path"] = path

        session["gradcam_m"] = gradcam_m
        session["gradcam_r"] = gradcam_r
        session["gradcam_e"] = gradcam_e

        session["masked_prediction"] = masked_prediction
        session["masked_confidence"] = masked_confidence
        
        session["confidence_drop"] = confidence_drop
        session["trust"] = trust
        session["prob_dict"] = prob_dict

        return redirect(url_for("index"))

    return render_template(
        "index.html",
        prediction=session.pop("prediction", None),
        confidence=session.pop("confidence", None),
        image_path=session.pop("image_path", None),

        gradcam_m=session.pop("gradcam_m", None),
        gradcam_r=session.pop("gradcam_r", None),
        gradcam_e=session.pop("gradcam_e", None),

        masked_prediction=session.pop("masked_prediction", None),
        masked_confidence=session.pop("masked_confidence", None),
        confidence_drop=session.pop("confidence_drop", None),
        trust=session.pop("trust", None),
        prob_dict=session.pop("prob_dict", None),
    )

# ----------------------
@app.route("/explain", methods=["POST"])
def explain():
    explanation = generate_explanation(
        request.form["gradcam_path"],
        request.form["prediction"],
        request.form["masked_prediction"]
    )
    return jsonify({"explanation": explanation})

# ----------------------
if __name__ == "__main__":
    app.run(debug=True)