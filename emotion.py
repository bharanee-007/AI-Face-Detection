import cv2
from transformers import pipeline
from PIL import Image

print("Loading AI model...")

model = pipeline(
    "image-classification",
    model="trpakov/vit-face-expression"
)

print("AI model loaded successfully!")

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if detector.empty():
    print("Face detector loading failed!")
    raise SystemExit

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Webcam not detected!")
    raise SystemExit

print("Webcam started successfully!")

expression = "Detecting..."
confidence = 0.0
count = 0

expressions = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Happy",
    "neutral": "Neutral",
    "sad": "Sad",
    "surprise": "Surprise"
}

while True:
    ret, frame = camera.read()

    if not ret:
        print("Camera reading failed!")
        break

    count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        expression = "No face detected"
        confidence = 0.0

    for (x, y, w, h) in faces:
        face = frame[y:y + h, x:x + w]

        if count % 10 == 0:
            rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_face)
            result = model(image)[0]

            label = result["label"].lower()
            confidence = result["score"] * 100
            expression = expressions.get(label, "Unknown")

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        display_text = "{} ({:.1f}%)".format(expression, confidence)

        cv2.putText(
            frame,
            display_text,
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("AI Facial Expression Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Program closed!")