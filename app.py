import os
import random
import torch
import ollama

from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

# =========================================================
# FLASK APP
# =========================================================
app = Flask(__name__)

# =========================================================
# CONFIG
# =========================================================
BLIP_MODEL = "Salesforce/blip-image-captioning-base"

OLLAMA_MODEL = "llama3"

UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================================================
# DEVICE
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\nUsing device: {device}")

# =========================================================
# LOAD BLIP MODEL
# =========================================================
print("Loading BLIP model...")

processor = BlipProcessor.from_pretrained(
    BLIP_MODEL
)

blip_model = BlipForConditionalGeneration.from_pretrained(
    BLIP_MODEL
).to(device)

blip_model.eval()

print("BLIP model loaded successfully.")

# =========================================================
# CAPTION HISTORY
# =========================================================
caption_history = []

# =========================================================
# GENERATE IMAGE DESCRIPTION
# =========================================================
def generate_blip_description(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        output_ids = blip_model.generate(
            **inputs,
            max_new_tokens=30
        )

    description = processor.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()

    return description

# =========================================================
# GENERATE INSTAGRAM CAPTION USING OLLAMA
# =========================================================
def generate_instagram_caption(description):

    prompt = f"""
Generate ONE stylish Instagram caption.

Image description:
{description}

Rules:
- Return ONLY one caption
- Make it aesthetic and modern
- Keep it meaningful
- Maximum 15 words
- No hashtags
- No quotation marks
- No numbering
- No explanation
- Make it sound human

Examples:
- Chasing dreams with high standards.
- Silence speaks confidence.
- Lost in the right direction.
- Built different.
"""

    try:

        response = ollama.chat(

            model=OLLAMA_MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        caption = response["message"]["content"]

        caption = caption.replace(
            "\n",
            " "
        ).strip()

        # =============================================
        # SHORT CAPTION FIX
        # =============================================
        if len(caption.split()) < 4:

            fallback = [

                "Creating moments worth remembering.",

                "Lost in the right direction.",

                "Built different from the beginning.",

                "Dreaming beyond the ordinary.",

                "Confidence speaks louder than words.",

                "Some moments deserve forever."

            ]

            caption = random.choice(fallback)

        return caption

    except Exception as e:

        print("\nOLLAMA ERROR:")
        print(str(e))

        fallback = [

            "Creating moments worth remembering.",

            "Lost in the right direction.",

            "Built different from the beginning.",

            "Dreaming beyond the ordinary."

        ]

        return random.choice(fallback)

# =========================================================
# HOME PAGE
# =========================================================
@app.route("/")
def index():

    return render_template("index.html")

# =========================================================
# GENERATE ROUTE
# =========================================================
@app.route("/generate", methods=["POST"])
def generate():

    if "image" not in request.files:

        return jsonify({

            "success": False,

            "error": "No image uploaded"

        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({

            "success": False,

            "error": "Empty filename"

        }), 400

    try:

        # =================================================
        # SAVE IMAGE
        # =================================================
        filepath = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        file.save(filepath)

        # =================================================
        # OPEN IMAGE
        # =================================================
        image = Image.open(
            filepath
        ).convert("RGB")

        # =================================================
        # GENERATE DESCRIPTION
        # =================================================
        print("\nGenerating description...")

        description = generate_blip_description(
            image
        )

        print("Description:", description)

        # =================================================
        # GENERATE INSTAGRAM CAPTION
        # =================================================
        print("Generating Instagram caption...")

        caption = generate_instagram_caption(
            description
        )

        print("Caption:", caption)

        # =================================================
        # STORE HISTORY
        # =================================================
        history_item = {

            "caption": caption,

            "description": description,

            "time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

        }

        caption_history.append(
            history_item
        )

        # =================================================
        # RETURN RESPONSE
        # =================================================
        return jsonify({

            "success": True,

            "image": filepath,

            "description": description,

            "caption": caption,

            "history": caption_history[::-1]

        })

    except Exception as e:

        print("\nERROR:")
        print(str(e))

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500

# =========================================================
# HISTORY ROUTE
# =========================================================
@app.route("/history")
def history():

    return jsonify({

        "success": True,

        "captions": caption_history[::-1]

    })

# =========================================================
# CLEAR HISTORY
# =========================================================
@app.route("/clear-history", methods=["POST"])
def clear_history():

    caption_history.clear()

    return jsonify({

        "success": True,

        "message": "History cleared"

    })

# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )