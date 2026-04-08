import psycopg2
from config import config

def reset_db():
    try:
        conn = psycopg2.connect(
            host=config.DB_HOST,
            port=config.DB_PORT,
            database=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASS
        )
        conn.autocommit = True
        cursor = conn.cursor()
        print("Dropping tables features and candles to apply new 'Best Model' schema...")
        cursor.execute("DROP TABLE IF EXISTS features;")
        cursor.execute("DROP TABLE IF EXISTS candles;")
        cursor.close()
        conn.close()
        print("Database reset successful. Ready for high-conviction data collection.")
    except Exception as e:
        print(f"Error resetting database: {e}")

if __name__ == "__main__":
    reset_db()
