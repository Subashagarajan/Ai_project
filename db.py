import cv2
import sqlite3
import os
import numpy as np
from geopy.distance import geodesic
import random

# Database filename
DB_FILE = "passenger_accounts.db"

# Path for the face recognition model (Haar Cascade)
CASCADE_PATH = "haarcascade_frontalface_default.xml"

# Base fare for the bus ride (e.g., 5 units)
BASE_FARE = 5.0

# Rate per kilometer (you can adjust this based on the desired fare structure)
RATE_PER_KM = 2.0  # 2 units per kilometer

# --- SETUP DATABASE AND CREATE TABLE ---
def setup_database():
    try:
        # Connect to SQLite database (it will create the file if it doesn't exist)
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Create the passengers table if it doesn't exist
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS passengers (
            name TEXT PRIMARY KEY,
            balance REAL
        )
        ''')

        # Create table for storing face data (name and face encoding)
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS faces (
            name TEXT PRIMARY KEY,
            face_encoding BLOB
        )
        ''')

        # Commit the changes and close the connection
        conn.commit()
        conn.close()
        print("Database setup complete.")
    except sqlite3.Error as e:
        print(f"Error setting up database: {e}")

# --- ADD SAMPLE PASSENGERS ---
def add_sample_passengers():
    try:
        # Connect to the database
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Insert sample data for passengers (if not already present)
        cursor.execute("INSERT OR IGNORE INTO passengers (name, balance) VALUES (?, ?)", ("Alice", 50.0))
        cursor.execute("INSERT OR IGNORE INTO passengers (name, balance) VALUES (?, ?)", ("Bob", 30.0))
        cursor.execute("INSERT OR IGNORE INTO passengers (name, balance) VALUES (?, ?)", ("Charlie", 75.0))

        # Commit the changes and close the connection
        conn.commit()
        conn.close()
        print("Sample passengers added.")
    except sqlite3.Error as e:
        print(f"Error adding sample passengers: {e}")

# --- MAIN FUNCTION TO SETUP DATABASE ---
setup_database()
add_sample_passengers()
