import cv2
import os
import numpy as np
from ultralytics import YOLO

# मॉडल फ़ाइल का पथ
MODEL_FILE = 'models/yolo11n.pt'
# ऑब्जेक्ट डिटेक्शन के लिए क्लास आईडी (COCO dataset के अनुसार)
VEHICLE_CLASSES = [2, 3, 5, 7] # 2: car, 3: motorcycle, 5: bus, 7: truck

# स्पीड कैलकुलेशन के लिए कुछ पैरामीटर
PIXEL_PER_METER = 50 # इस मान को अपनी वीडियो के अनुसार बदलें
FPS = 30 # आपकी वीडियो के फ्रेम प्रति सेकंड
OVERSPEED_THRESHOLD_KMPH = 60 # ओवरस्पीड की सीमा (km/h में)

def process_video(input_video_path):
    # YOLO मॉडल लोड करें
    model = YOLO(MODEL_FILE)

    # वीडियो फ़ाइल को पढ़ें
    cap = cv2.VideoCapture(input_video_path)
    
    # आउटपुट वीडियो के लिए एक पथ बनाएं
    base, ext = os.path.splitext(os.path.basename(input_video_path))
    output_filename = f"processed_{base}.mp4"
    output_video_path = os.path.join(os.path.dirname(input_video_path), output_filename)

    # आउटपुट वीडियो को लिखने के लिए VideoWriter बनाएं
    fourcc = cv2.VideoWriter_fourcc(*'acv1') 
    fps_output = 10 # वीडियो को धीमा करने के लिए
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_video_path, fourcc, fps_output, (width, height))

    if not out.isOpened():
        raise IOError("Error: Could not open output video file.")

    # वर्चुअल स्पीड लाइन
    line_position = height // 28
    # यहाँ वाहनों को ट्रैक करने के लिए एक डिक्शनरी
    vehicles = {}
    vehicle_counter = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # YOLO मॉडल के साथ डिटेक्शन चलाएं
        results = model(frame)

        # वर्चुअल लाइन बनाएं
        cv2.line(frame, (0, line_position), (width, line_position), (0, 255, 255), 2)
        cv2.putText(frame, "Speed Line", (10, line_position - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # परिणामों को प्रोसेस करें
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[int(box.cls[0])]
                
                # केवल वाहनों का पता लगाएं
                if int(box.cls[0]) in VEHICLE_CLASSES:
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # वाहनों को ट्रैक करने के लिए एक अद्वितीय आईडी दें
                    track_id = -1
                    min_dist = float('inf')
                    for vid, vdata in vehicles.items():
                        dist = np.linalg.norm(np.array([center_x, center_y]) - np.array(vdata['center']))
                        if dist < min_dist:
                            min_dist = dist
                            track_id = vid

                    if min_dist > 50: # यह एक नया वाहन है
                        vehicle_counter += 1
                        track_id = vehicle_counter
                        vehicles[track_id] = {'start_frame': cap.get(cv2.CAP_PROP_POS_FRAMES), 'center': (center_x, center_y), 'speed': 'N/A', 'last_center': (center_x, center_y), 'calculated_speed': 0}
                    else: # यह एक मौजूदा वाहन है
                        vehicles[track_id]['last_center'] = vehicles[track_id]['center']
                        vehicles[track_id]['center'] = (center_x, center_y)

                    # स्पीड लाइन को पार करने पर स्पीड कैलकुलेट करें
                    
                    if vehicles[track_id]['start_frame'] is not None and center_y > line_position:
                        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
                        frames_elapsed = current_frame - vehicles[track_id]['start_frame']

                        if frames_elapsed > 0:
                            # यहाँ स्पीड कैलकुलेशन का लॉजिक है
                            distance_in_pixels = np.linalg.norm(np.array(vehicles[track_id]['center']) - np.array(vehicles[track_id]['last_center']))
                            distance_in_meters = distance_in_pixels / PIXEL_PER_METER
                            speed_mps = distance_in_meters / (1/FPS)
                            speed_kmph = speed_mps * 3.6
                            vehicles[track_id]['speed'] = f"{speed_kmph:.2f} km/h"
                            vehicles[track_id]['calculated_speed'] = speed_kmph
                            
                   
                    box_color = (0, 255, 0)
                    if 'calculated_speed' in vehicles[track_id] and vehicles[track_id]['calculated_speed'] > OVERSPEED_THRESHOLD_KMPH:
                        box_color = (0, 0, 255) 
                        
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(frame, f"{label}_{track_id} | {vehicles[track_id]['speed']}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        out.write(frame)

    cap.release()
    out.release()
    
    return output_video_path