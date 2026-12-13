import sqlite3
from pathlib import Path
from datetime import datetime


# Find the main project folder
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# Define the database folder
DATABASE_FOLDER = PROJECT_FOLDER / "database"

# Define the database file location
DATABASE_PATH = DATABASE_FOLDER / "prediction_history.db"


# Create a connection to the database
def get_connection():

    # Create the database folder if it does not exist
    DATABASE_FOLDER.mkdir(parents=True, exist_ok=True)

    # Connect to the SQLite database
    connection = sqlite3.connect(DATABASE_PATH)

    # Allow us to access database columns by their names
    connection.row_factory = sqlite3.Row

    return connection


# Create the prediction history table
def initialize_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                churn_probability REAL NOT NULL,

                prediction TEXT NOT NULL,

                threshold REAL NOT NULL,

                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()

# Save a customer prediction
def save_prediction(churn_probability, prediction, threshold):

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO predictions (
                churn_probability,
                prediction,
                threshold,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                float(churn_probability),
                str(prediction),
                float(threshold),
                datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )
            )
        )

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


# Retrieve all saved predictions
def get_prediction_history():

    connection = get_connection()

    try:
        rows = connection.execute(
            """
            SELECT
                id,
                churn_probability,
                prediction,
                threshold,
                created_at
            FROM predictions
            ORDER BY id DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


# Delete all saved predictions
def clear_prediction_history():

    connection = get_connection()

    try:
        connection.execute("DELETE FROM predictions")

        connection.commit()

    finally:
        connection.close()

# Run this file directly to initialize the database
if __name__ == "__main__":

    initialize_database()

    print("SQLite database initialized successfully!")

    print(f"Database location: {DATABASE_PATH}")