import cv2
import mediapipe as mp
import numpy as np
import random, time, math

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Volume setup
try:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
    vol_range = volume.GetVolumeRange()
    min_vol, max_vol = vol_range[0], vol_range[1]
    HAS_VOLUME = True
except:
    HAS_VOLUME = False

try:
    import screen_brightness_control as sbc
    HAS_BRIGHT = True
except:
    HAS_BRIGHT = False

base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, min_hand_detection_confidence=0.6)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
time.sleep(1)

bg = None
for i in range(30):
    ret, bg_frame = cap.read()
    bg_frame = cv2.flip(bg_frame, 1)
    if bg is None:
        bg = bg_frame.copy()
print("READY!")

particles = []
snap_done = False
snap_time = 0
pinch_start = 0
is_pinching = False
vol_per = 50
bright_per = 50

# Grey + Black ONLY - Full Solid Dust, No Yellow, No White
DUST_COLORS = [
    (40, 40, 40), (60, 60, 60), (90, 90, 90),
    (120, 120, 120), (160, 160, 160), (200, 200, 200),
    (0, 0, 0), (30, 30, 30),
]

def make_dust(w, h):
    plist = []
    for _ in range(1800):
        px = random.randint(int(w*0.15), int(w*0.85))
        py = random.randint(int(h*0.05), int(h*0.95))
        vx = random.uniform(-5, 5)
        vy = random.uniform(0.5, 4)
        size = random.randint(2, 8)
        color = random.choice(DUST_COLORS)
        life = random.randint(60, 150)
        plist.append([px, py, vx, vy, size, color, life])
    return plist

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        for idx, hand in enumerate(result.hand_landmarks):
            raw_label = result.handedness[idx][0].category_name if result.handedness else "Hand"
            # Mirror fix: raw Left = nee real Right, raw Right = nee real Left
            real_label = "Right" if raw_label == "Left" else "Left"

            thumb = hand[4]
            index = hand[8]
            middle = hand[12]

            connections = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
            for a,b in connections:
                cv2.line(frame, (int(hand[a].x*w), int(hand[a].y*h)), (int(hand[b].x*w), int(hand[b].y*h)), (0,255,255), 2)
            for pt in hand:
                cv2.circle(frame, (int(pt.x*w), int(pt.y*h)), 5, (255,0,255), -1)

            cv2.putText(frame, f"{real_label} Hand", (int(hand[0].x*w)-30, int(hand[0].y*h)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # SNAP - Real Right Hand - Pinch Hold + Snap
            if real_label == "Right" and not snap_done:
                dist = math.hypot(thumb.x-middle.x, thumb.y-middle.y)
                cv2.putText(frame, f"Snap Dist: {dist:.3f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                if dist < 0.05:
                    if not is_pinching:
                        is_pinching = True
                        pinch_start = time.time()
                    hold_time = time.time() - pinch_start
                    cv2.putText(frame, f"PINCH HOLD... {hold_time:.1f}s - Now SNAP!", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                    if hold_time > 0.4:
                        cv2.putText(frame, "READY TO SNAP!", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                elif dist > 0.13 and is_pinching and (time.time() - pinch_start > 0.4):
                    print("SNAP! EXITING...")
                    snap_done = True
                    snap_time = time.time()
                    particles = make_dust(w, h)
                    is_pinching = False
                elif dist > 0.13:
                    is_pinching = False

            # VOLUME - Real Left Hand
            if real_label == "Left":
                vol_dist = math.hypot(thumb.x-index.x, thumb.y-index.y)
                vol_per = int(np.interp(vol_dist, [0.02, 0.25], [0, 100]))
                if HAS_VOLUME:
                    volume.SetMasterVolumeLevel(np.interp(vol_dist, [0.02, 0.25], [min_vol, max_vol]), None)
                cv2.rectangle(frame, (40, 150), (70, 400), (255,255,255), 2)
                cv2.rectangle(frame, (40, int(400 - vol_per*2.5)), (70, 400), (0,255,0), -1)
                cv2.putText(frame, f"VOL {vol_per}%", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.line(frame, (int(thumb.x*w), int(thumb.y*h)), (int(index.x*w), int(index.y*h)), (255,0,0), 3)

            # BRIGHTNESS - Real Right Hand
            if real_label == "Right" and not snap_done:
                b_dist = math.hypot(thumb.x-index.x, thumb.y-index.y)
                bright_per = int(np.interp(b_dist, [0.02, 0.25], [0, 100]))
                if HAS_BRIGHT:
                    try:
                        sbc.set_brightness(bright_per)
                    except:
                        pass
                cv2.rectangle(frame, (w-70, 150), (w-40, 400), (255,255,255), 2)
                cv2.rectangle(frame, (w-70, int(400 - bright_per*2.5)), (w-40, 400), (255,255,0), -1)
                cv2.putText(frame, f"BRI {bright_per}%", (w-120, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    if snap_done:
        alpha = min(1.0, (time.time() - snap_time) * 0.6)
        frame = cv2.addWeighted(frame, 1-alpha, bg, alpha, 0)
        new_p = []
        for p in particles:
            px, py, vx, vy, size, color, life = p
            if life <= 0:
                continue
            px += vx; py += vy; vy += 0.08; life -= 1
            if life > 0:
                # Full solid grey/black - lopala white ledu, outline ye full color
                cv2.circle(frame, (int(px), int(py)), size, color, -1)
                new_p.append([px, py, vx, vy, size, color, life])
        particles = new_p
        cv2.putText(frame, "SNAPPED! You turned to DUST", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,255), 3)
        cv2.putText(frame, "Exiting in 3 sec... Bye!", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        if time.time() - snap_time > 3.0:
            print("Exiting...")
            break
    else:
        cv2.putText(frame, "Right Hand: Pinch Hold + Snap = EXIT | Left: Volume | Right Pinch: Brightness | Q: Exit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

    cv2.imshow("Thanos Snap PRO - Grey Dust + Exit", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s') and not snap_done:
        snap_done = True
        snap_time = time.time()
        particles = make_dust(w, h)
    if key == ord('r'):
        snap_done = False
        particles = []
        is_pinching = False

cap.release()
cv2.destroyAllWindows()
print("Closed!")