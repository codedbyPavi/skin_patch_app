import cv2
import mediapipe as mp
from .face_utils import count_extended_fingers
from .patcher import compute_patch

mp_hands = mp.solutions.hands
mp_face  = mp.solutions.face_mesh

def draw_help(img, msg):
    h, w = img.shape[:2]
    cv2.putText(img,
                "Gestures: Open palm = PATCH | Fist = CLEAR | ESC = quit",
                (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, msg,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255,255,255), 2, cv2.LINE_AA)

def run():
    cap = cv2.VideoCapture(0)

    patched_frame = None
    have_patch = False
    status_msg = "ready"

    with mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh, mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_res = face_mesh.process(rgb)
            face_landmarks = face_res.multi_face_landmarks[0] if face_res.multi_face_landmarks else None

            hands_res = hands.process(rgb)
            open_palm, fist = False, False
            if hands_res.multi_hand_landmarks:
                hlms = hands_res.multi_hand_landmarks[0]
                n_f = count_extended_fingers(hlms)
                open_palm = (n_f >= 4)
                fist = (n_f <= 1)

            if open_palm and face_landmarks is not None:
                maybe = compute_patch(frame, face_landmarks)
                if maybe is not None:
                    patched_frame = maybe
                    have_patch = True
                    status_msg = "patched"
                else:
                    status_msg = "no scar detected"

            if fist:
                patched_frame = None
                have_patch = False
                status_msg = "cleared"

            display = patched_frame.copy() if have_patch else frame.copy()
            draw_help(display, f"Status: {status_msg}")
            cv2.imshow("Skin Patch App", display)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
