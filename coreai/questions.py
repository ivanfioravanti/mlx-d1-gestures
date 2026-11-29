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
# plus a yes/no and a box for the thing, so the prompt still fits the export (612 of 640 tokens, 13 of 16 slots). The
# thing is "the object held up to the camera": base d1 already finds that (its box is the training target), and the
# LoRA learns which object counts. The name the user types is only a label; the app has no tokenizer.
TEACH = {k: v for k, v in QUESTIONS.items() if k != "hand_box"} | {
    "thing": {"type": "noul", "instructions": "Is the person holding up an object in front of the camera?"},
    "thing_box": {"type": "box", "instructions": "Where is the object the person is holding up in front of the camera?"},
}
