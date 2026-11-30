# Copied verbatim from ../decide.py (stage 1-4 must not edit decide.py).
QUESTIONS = {
    "hand": {"type": "choice", "instructions": "What gesture is the person making with their hand?",
             "criteria": {"thumbs_up": "A fist with the thumb pointing up",
                          "thumbs_down": "A fist with the thumb pointing down",
                          "ok": "Thumb and index finger touching in a circle, other fingers up",
                          "peace": "Index and middle finger raised in a V: the peace or victory sign",
                          "open_palm": "An open hand with the palm facing the camera, fingers spread",
                          "pointing": "One index finger pointing",
                          "fist": "A closed fist, no finger or thumb extended",
                          "none": "No hand gesture, or no hand visible"}},
    "face": {"type": "choice", "instructions": "What is the person's facial expression?",
             "criteria": {"smile": "Smiling or laughing",
                          "sad": "Sad, frowning, corners of the mouth down",
                          "surprised": "Surprised, mouth open, eyebrows raised",
                          "neutral": "Neutral, relaxed face"}},
    "hand_box": {"type": "box", "instructions": "Where is the hand making the gesture?"},
    "face_box": {"type": "box", "instructions": "Where is the person's face?"},
}

# The set the iPhone / iPad app asks while it learns a new thing (Teach d1): the default questions minus the hand box,
# plus the Mac's yes/no and box for the thing by its name (decide.py train_live_lora), so the prompt still fits the export
# (612 of 640 tokens with a name of 8 tokens, the most the app takes; 13 of 16 slots). The app gets this set once per
# name length, with a placeholder name (export_app.py), and puts the name's own embeddings in its place.
def teach(name):
    return {k: v for k, v in QUESTIONS.items() if k != "hand_box"} | {
        "thing": {"type": "noul", "instructions": f"Is there a {name} visible in the image?"},
        "thing_box": {"type": "box", "instructions": f"Where is the {name}?"},
    }
