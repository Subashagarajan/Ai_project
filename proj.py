import cv2
import numpy as np
import os
import gps
import time
import sqlite3
from geopy.distance import geodesic

# Database filename
DB_FILE = "passenger_accounts.db"

# Load known faces and names
KNOWN_FACES_DIR = "known_faces"  # Make sure the directory exists with images inside it
known_face_encodings = []
known_face_names = []

# Load each image in the known_faces directory
def load_known_faces():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')  # Load OpenCV face detector
    for filename in os.listdir(KNOWN_FACES_DIR):
        image_path = os.path.join(KNOWN_FACES_DIR, filename)
        image = cv2.imread(image_path)  # Read the image using OpenCV
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert image to grayscale

        # Detect faces in the image
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            # Crop the face from the image
            face_image = image[y:y+h, x:x+w]
            # Encode the face using ORB (You can use any other encoding technique as well)
            orb = cv2.ORB_create()
            kp, des = orb.detectAndCompute(face_image, None)
            known_face_encodings.append(des)  # Append the ORB descriptors as face encoding
            known_face_names.append(os.path.splitext(filename)[0])  # Use filename as the person's name

# Load known faces
load_known_faces()
# Initialize webcam
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert the frame to grayscale

    # Detect faces in the current frame
    faces = face_cascade.detectMultiScale(gray_frame, 1.1, 4)

    for (x, y, w, h) in faces:
        # Crop the face from the frame
        face_image = frame[y:y+h, x:x+w]
        
        # Use ORB to detect keypoints and descriptors of the face
        orb = cv2.ORB_create()
        kp, des = orb.detectAndCompute(face_image, None)

        # Compare the descriptors with known faces
        name = "Unknown"
        for known_face_encoding, known_name in zip(known_face_encodings, known_face_names):
            # Compare the descriptors (you could improve this with better comparison techniques)
            matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des, known_face_encoding)
            if matches:
                name = known_name
                break

        # Draw a rectangle around the face and display the name
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Display the resulting frame
    cv2.imshow("Face Recognition", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()

# Connect to GPSD
session = gps.gps()

# Start streaming data from gpsd
session.stream(gps.WATCH_ENABLE | gps.WATCH_NEWSTYLE)

def get_gps_location():
    try:
        # Fetch the current GPS packet
        packet = session.next()

        if packet['class'] == 'TPV':
            latitude = packet.lat
            longitude = packet.lon
            return latitude, longitude
        else:
            return None, None
    except KeyError:
        # Handle missing fields in the packet
        return None, None
    except Exception as e:
        print("Error fetching GPS data:", e)
        return None, None

# Continuously track location and print GPS coordinates
def track_location():
    while True:
        lat, lon = get_gps_location()
        if lat and lon:
            print(f"Current Location: Latitude={lat}, Longitude={lon}")
        else:
            print("Waiting for GPS signal...")
        
        time.sleep(5)  # Update every 5 seconds

track_location()
