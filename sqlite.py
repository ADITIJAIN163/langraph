import sqlite3

# 1. Connect to SQLite (creates file if not exists)
conn = sqlite3.connect("my_database.db")  # This will create a local DB file
cursor = conn.cursor()

# 2. Create a table
# cursor.execute("""
# CREATE TABLE IF NOT EXISTS users (
#     id INTEGER PRIMARY KEY AUTOINCREMENT,
#     name TEXT NOT NULL,
#     age INTEGER
# )
# """)

cursor.execute("INSERT INTO users (name, age) VALUES (?, ?)", ("Aditi", 25))

# Save (commit) changes
conn.commit()

conn.close()
