import cv2
import mediapipe as mp
import numpy as np
import random
import pygame

TILE_SIZE = 150
GRID_SIZE = 3
PINCH_THRESHOLD = 40
CAM_WIDTH = 1280
CAM_HEIGHT = 720

original_img = cv2.imread("puzzle_image.jpg")
if original_img is None:
    raise FileNotFoundError("Make sure 'puzzle_image.jpg' is in the same folder.")
original_img = cv2.resize(original_img, (TILE_SIZE * GRID_SIZE, TILE_SIZE * GRID_SIZE))

tiles = [original_img[y:y + TILE_SIZE, x:x + TILE_SIZE]
         for y in range(0, TILE_SIZE * GRID_SIZE, TILE_SIZE)
         for x in range(0, TILE_SIZE * GRID_SIZE, TILE_SIZE)]
shuffled_tiles = tiles[:]
random.shuffle(shuffled_tiles)
placed_tiles = [None] * (GRID_SIZE * GRID_SIZE)

pygame.mixer.init()
drop_sound = pygame.mixer.Sound("drop2.wav")

def get_tile_index(x, y, offset_x=0):
    x -= offset_x
    col = x // TILE_SIZE
    row = y // TILE_SIZE
    if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
        return row * GRID_SIZE + col
    return None

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

selected_tile_idx = None
puzzle_completed = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    index_x = index_y = thumb_x = thumb_y = None
    pinch = False

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            h, w, _ = frame.shape
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_x = int(index_tip.x * w)
            index_y = int(index_tip.y * h)
            thumb_x = int(thumb_tip.x * w)
            thumb_y = int(thumb_tip.y * h)
            dist = int(np.hypot(index_x - thumb_x, index_y - thumb_y))

            if dist < PINCH_THRESHOLD:
                pinch = True
                cv2.circle(frame, (index_x, index_y), 20, (0, 255, 255), 3)
                cv2.line(frame, (index_x, index_y), (thumb_x, thumb_y), (0, 255, 255), 2)

    if pinch and index_x and index_y:
        if selected_tile_idx is None:
            idx = get_tile_index(index_x, index_y, offset_x=0)
            if idx is not None and shuffled_tiles[idx] is not None:
                selected_tile_idx = idx
        else:
            idx = get_tile_index(index_x, index_y, offset_x=TILE_SIZE * GRID_SIZE + 100)
            if idx is not None and placed_tiles[idx] is None:
                placed_tiles[idx] = shuffled_tiles[selected_tile_idx]
                shuffled_tiles[selected_tile_idx] = None
                selected_tile_idx = None
                drop_sound.play()

    
    for i, tile in enumerate(shuffled_tiles):
        if tile is not None and i != selected_tile_idx:
            row, col = divmod(i, GRID_SIZE)
            x = col * TILE_SIZE
            y = row * TILE_SIZE
            frame[y:y + TILE_SIZE, x:x + TILE_SIZE] = tile
            cv2.rectangle(frame, (x, y), (x + TILE_SIZE, y + TILE_SIZE), (255, 255, 255), 2)

    if selected_tile_idx is not None and index_x and index_y:
        dragging_tile = shuffled_tiles[selected_tile_idx]
        if dragging_tile is not None:
            x = max(0, min(CAM_WIDTH - TILE_SIZE, index_x - TILE_SIZE // 2))
            y = max(0, min(CAM_HEIGHT - TILE_SIZE, index_y - TILE_SIZE // 2))
            frame[y:y + TILE_SIZE, x:x + TILE_SIZE] = dragging_tile

    for i, tile in enumerate(placed_tiles):
        row, col = divmod(i, GRID_SIZE)
        x = col * TILE_SIZE + TILE_SIZE * GRID_SIZE + 100
        y = row * TILE_SIZE
        if tile is not None:
            frame[y:y + TILE_SIZE, x:x + TILE_SIZE] = tile
        cv2.rectangle(frame, (x, y), (x + TILE_SIZE, y + TILE_SIZE), (0, 255, 0), 2)

    
    if not puzzle_completed and all(tile is not None for tile in placed_tiles):
        if all(np.array_equal(tile, orig) for tile, orig in zip(placed_tiles, tiles)):
            puzzle_completed = True
            cv2.putText(frame, "🎉 CONGRATULATIONS! 🎉", (300, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)

    cv2.imshow("Gesture Puzzle Game", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
