
import sqlite3
from pathlib import Path
from datetime import datetime

import streamlit as st
import psycopg
from psycopg.rows import dict_row


# Find the main project folder
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# Define the local SQLite database folder and file
DATABASE_FOLDER = PROJECT_FOLDER / "database"
DATABASE_PATH = DATABASE_FOLDER / "prediction_history.db"


# Read Supabase credentials when they are available.
# If they are unavailable, use the local SQLite database.
def get_cloud_database_config():

    try:
        config = st.secrets.get("database")

    except Exception:
        # Docker and local environments without secrets use SQLite.
        return None

    if not config:
        return None

    required_fields = [
        "host",
        "port",
        "dbname",
        "user",
        "password",
        "sslmode"
    ]

    missing_fields = [
        field for field in required_fields
        if field not in config
    ]

    if missing_fields:
        raise RuntimeError(
            "Incomplete Supabase configuration. "
            f"Missing fields: {', '.join(missing_fields)}"
        )

    return {
        "host": config["host"],
        "port": int(config["port"]),
        "dbname": config["dbname"],
        "user": config["user"],
        "password": config["password"],
        "sslmode": config["sslmode"]
    }


# Create a connection to the selected database.
def get_connection():

    cloud_config = get_cloud_database_config()

    # Use Supabase PostgreSQL when credentials are available.
    if cloud_config is not None:

        return psycopg.connect(
            **cloud_config,
            connect_timeout=15,
            row_factory=dict_row
        )

    # Otherwise, use local SQLite.
    DATABASE_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# Create the local SQLite table or verify the cloud table.
def initialize_database():

    connection = get_connection()

    try:

        if isinstance(connection, sqlite3.Connection):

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

        else:

            result = connection.execute("""
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                    AND table_name = 'predictions'
                ) AS table_exists
            """).fetchone()

            if not result["table_exists"]:
                raise RuntimeError(
                    "The Supabase predictions table does not exist."
                )

    finally:
        connection.close()


# Save a customer prediction.
def save_prediction(
    churn_probability,
    prediction,
    threshold
):

    connection = get_connection()

    try:

        if isinstance(connection, sqlite3.Connection):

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

        else:

            cursor = connection.execute(
                """
                INSERT INTO public.predictions (
                    churn_probability,
                    prediction,
                    threshold
                )
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                (
                    float(churn_probability),
                    str(prediction),
                    float(threshold)
                )
            )

            record = cursor.fetchone()

            connection.commit()

            return record["id"]

    finally:
        connection.close()


# Retrieve all saved predictions.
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


# Delete all saved predictions.
def clear_prediction_history():

    connection = get_connection()

    try:

        connection.execute(
            "DELETE FROM predictions"
        )

        connection.commit()

    finally:
        connection.close()


# Run this file directly to initialize the selected database.
if __name__ == "__main__":

    initialize_database()

    cloud_config = get_cloud_database_config()

    if cloud_config:
        print("Supabase PostgreSQL initialized and verified!")

    else:
        print("SQLite database initialized successfully!")
        print(f"Database location: {DATABASE_PATH}")
