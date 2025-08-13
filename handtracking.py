import cv2
from deepface import DeepFace

def get_color(emotion):
    colors = {
        'happy': (0, 255, 0),
        'sad': (255, 0, 0),
        'angry': (0, 0, 255),
        'surprise': (0, 255, 255),
        'neutral': (200, 200, 200),
        'fear': (255, 0, 255),
        'disgust': (0, 165, 255),
    }
    return colors.get(emotion, (255, 255, 255))

# تحميل كاشف الوجه
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]

        try:
            result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)

            # لو النتيجة قائمة خذ أول عنصر
            if isinstance(result, list):
                result = result[0]

            emotions = result['emotion']
            main_emotion = max(emotions, key=emotions.get)
            percentage = emotions[main_emotion]

            color = get_color(main_emotion)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

            text = f"{main_emotion}: {percentage:.1f}%"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x, y - th - baseline - 10), (x + tw, y), color, -1)
            cv2.putText(frame, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

        except Exception as e:
            print("Error in DeepFace analysis:", e)

    cv2.imshow('Face & Emotion Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
