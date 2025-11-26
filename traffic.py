import cv2
import numpy as np

# Load YOLO-Tiny for better performance
weights_path = "D:\\traffic\\yolov4-tiny.weights"
config_path = "D:\\traffic\\yolov4-tiny.cfg"
net = cv2.dnn.readNet(weights_path, config_path)

# Get the output layer names
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load COCO class labels
classes = open("D:\\traffic\\coco.names").read().strip().split("\n")
vehicle_classes = ["car", "motorbike", "bus", "truck"]  # Vehicle categories

# Load video streams
video_paths = ["D:\\traffic\\v1.avi", "D:\\traffic\\v2.avi", "D:\\traffic\\v3.avi", "D:\\traffic\\v4.avi"]
caps = [cv2.VideoCapture(video) for video in video_paths]

# Traffic light position (top-right corner)
light_x, light_y, light_size = 560, 20, 50  # X, Y, and size of the light

frame_count = 0  # Process frames at intervals to optimize performance

while True:
    frames = []
    vehicle_counts = []

    frame_count += 1
    if frame_count % 3 != 0:  # Process every 3rd frame to save memory
        continue

    for cap in caps:
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize frame to optimize memory usage
        frame = cv2.resize(frame, (640, 360))
        height, width = frame.shape[:2]

        # Convert to YOLO input format
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), swapRB=True, crop=False)
        net.setInput(blob)

        # Run detection
        detections = net.forward(output_layers[-3:])

        vehicle_count = 0
        for detection in detections:
            for obj in detection:
                scores = obj[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.5 and classes[class_id] in vehicle_classes:
                    vehicle_count += 1  # Count vehicles

        vehicle_counts.append(vehicle_count)

        # Draw vehicle count on frame
        cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Draw traffic light (Red if count > 4, Green otherwise)
        light_color = (0, 0, 255) if vehicle_count > 4 else (0, 255, 0)  # Red for high traffic, Green for normal
        cv2.circle(frame, (light_x, light_y), light_size, light_color, -1)  # Draw traffic light

        frames.append(frame)

    # Arrange frames in a 2x2 grid and display
    if len(frames) == 4:
        top_row = np.hstack((frames[0], frames[1]))
        bottom_row = np.hstack((frames[2], frames[3]))
        output_frame = np.vstack((top_row, bottom_row))

        cv2.imshow("Vehicle Detection with Traffic Lights", output_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # Press 'q' to exit
        break

# Release video resources
for cap in caps:
    cap.release()
cv2.destroyAllWindows()
