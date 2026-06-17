from ultralytics import YOLO
import cv2
import os


model = YOLO("yolov8n.pt")

video_path = "video.mp4.mp4"
if not os.path.exists(video_path):
    print("ERROR: video.mp4 file nahi mili! Folder mein rakho.")
    exit()

cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_path = "output_Usmanshahhahahaahha.jpg"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print(f"Processing video... Output save hoga: {output_path}")

unique_ids = 0
tracks = {}
iou_threshold = 0.3

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 30 == 0:
        print(f"Processing frame {frame_count}...")

    # Sirf person detect karo
    results = model(frame, classes=0, verbose=False)[0]

    current_boxes = []
    for box in results.boxes:
        if box.conf[0] > 0.5:  # confidence > 50%
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            current_boxes.append([x1, y1, x2, y2])

    # IoU based tracking
    new_tracks = {}
    for box in current_boxes:
        best_iou = 0
        best_id = None
        for tid, old_box in tracks.items():
            iou = calculate_iou(old_box, box)
            if iou > best_iou:
                best_iou = iou
                best_id = tid

        if best_iou > iou_threshold and best_id is not None:
            new_tracks[best_id] = box
        else:
            unique_ids += 1
            new_tracks[unique_ids] = box

    tracks = new_tracks

    # Draw boxes + IDs (Updated: thinner box, smaller red ID)
    for tid, box in tracks.items():
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # thinner green box
        cv2.putText(frame, f"ID: {tid}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)  # small red text

    # Total count display
    cv2.putText(frame, f"Total Unique People: {unique_ids}",
                (20, 70), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 255), 5)

    # Frame ko output video mein likho
    out.write(frame)

    # Screen pe dikhao (optional)
    cv2.imshow("People Counter - Press Q to Quit", frame)
    if cv2.waitKey(1) == ord('q'):
        break

# Sab release karo
cap.release()
out.release()
cv2.destroyAllWindows()

print("="*60)
print(f"Video successfully saved: {output_path}")
print(f"Total Unique People Detected: {unique_ids}")
print("="*60)
