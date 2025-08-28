import cv2
import os

def crop_number_plates(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    # Haar cascade for number plates
    cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
    plate_cascade = cv2.CascadeClassifier(cascade_path)

    plate_count = 0

    for file_name in os.listdir(input_folder):
        if file_name.lower().endswith((".jpg", ".png", ".jpeg")):
            frame_path = os.path.join(input_folder, file_name)
            frame = cv2.imread(frame_path)

            if frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)  # smooth but keep edges
            gray = cv2.equalizeHist(gray)

            # --- Haar cascade detection ---
            plates = plate_cascade.detectMultiScale(
                gray,
                scaleFactor=1.03,
                minNeighbors=2,
                minSize=(30, 30)
            )

            if len(plates) > 0:
                for (x, y, w, h) in plates:
                    plate = frame[y:y+h, x:x+w]
                    cv2.imwrite(os.path.join(output_folder, f"plate_{plate_count:02d}.jpg"), plate)
                    plate_count += 1
                    print(f"✅ Cropped plate (Haar): plate_{plate_count:02d}.jpg")
            else:
                # --- Fallback: contour-based detection ---
                edged = cv2.Canny(gray, 100, 200)
                contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect_ratio = w / float(h)

                    # Basic filter: plate is usually wide rectangle
                    if 2 < aspect_ratio < 6 and w > 100 and h > 30:
                        plate = frame[y:y+h, x:x+w]
                        cv2.imwrite(os.path.join(output_folder, f"plate_{plate_count:02d}.jpg"), plate)
                        plate_count += 1
                        print(f"✅ Cropped plate (Contour): plate_{plate_count:02d}.jpg")

    print(f"\n✅ Done! Cropped {plate_count} possible plates into {output_folder}")


# ✅ USE THE FOLDER WITH YOUR EXTRACTED FRAMES
crop_number_plates("frames", "plates")
