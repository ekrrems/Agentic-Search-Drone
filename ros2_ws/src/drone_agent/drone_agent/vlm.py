"""describe_view: ask a vision-language model (via Ollama) about the current camera image."""

import cv2


def describe(image_rgb, question, model="qwen2.5vl:7b", host=None):
    import ollama
    client = ollama.Client(host=host) if host else ollama.Client()
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return "error: could not encode the image"
    r = client.chat(model=model, messages=[{
        "role": "user",
        "content": question + " Answer briefly and only from what is visible.",
        "images": [jpg.tobytes()]}])
    return r.message.content.strip()


def ask(image_rgb, question, model="qwen2.5vl:7b", host=None):
    """The question as is (for JSON answers such as bounding boxes)."""
    import ollama
    client = ollama.Client(host=host) if host else ollama.Client()
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return ""
    r = client.chat(model=model, messages=[{"role": "user", "content": question, "images": [jpg.tobytes()]}],
                    options={"temperature": 0})
    return r.message.content.strip()
