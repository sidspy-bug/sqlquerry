"""Synthetic University Management database seeder for QueryAI."""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
DEFAULT_DB_PATH = Path(__file__).parent / "university.db"

DEPARTMENTS = [
    (1, "CSE"),
    (2, "ECE"),
    (3, "ME"),
    (4, "CE"),
    (5, "AI&DS"),
    (6, "IT"),
]

COURSES = [
    (1, "Database Management Systems", 4),
    (2, "Data Structures and Algorithms", 4),
    (3, "Machine Learning", 4),
    (4, "Operating Systems", 4),
    (5, "Computer Networks", 3),
    (6, "Artificial Intelligence", 4),
    (7, "Software Engineering", 3),
    (8, "Digital Signal Processing", 3),
    (9, "Thermodynamics", 3),
    (10, "Structural Analysis", 4),
    (11, "Cloud Computing", 3),
    (12, "Deep Learning", 4),
]

FACULTY_BY_DEPT = {
    1: ["Dr. Ananya Sharma", "Prof. Rajesh Verma", "Dr. Vikram Patel"],
    2: ["Dr. Meera Iyer", "Prof. Arvind Nair", "Dr. Kavita Joshi"],
    3: ["Dr. Suresh Kulkarni", "Prof. Deepak Rao"],
    4: ["Dr. Priya Menon", "Prof. Rakesh Tiwari"],
    5: ["Dr. Neha Kapoor", "Prof. Siddharth Bose", "Dr. Amitabh Sen"],
    6: ["Dr. Pooja Deshmukh", "Prof. Harish Chawla"],
}

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Ananya", "Diya", "Saanvi", "Aadhya", "Kiara", "Myra",
    "Pari", "Riya", "Kavya", "Ira", "Rohan", "Kabir", "Nikhil", "Tanvi",
    "Sneha", "Dev", "Karan", "Neha", "Shreya", "Manav", "Yash", "Aditi",
    "Pranav", "Ritika", "Gaurav", "Simran", "Siddhant", "Megha", "Tushar", "Nisha",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Singh", "Kumar", "Joshi", "Nair",
    "Iyer", "Reddy", "Mehta", "Malhotra", "Kapoor", "Bansal", "Chopra", "Das",
    "Kulkarni", "Rao", "Mishra", "Agarwal",
]


def seed_database(db_path: Path | str = DEFAULT_DB_PATH, reset: bool = False) -> Path:
    """Create and populate the SQLite university database with deterministic synthetic data."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if reset and target.exists():
        target.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    rng = random.Random(42)

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(schema_sql)

        existing = conn.execute("SELECT COUNT(*) FROM departments").fetchone()[0]
        if existing > 0 and not reset:
            return target

        conn.executemany(
            "INSERT INTO departments (department_id, department_name) VALUES (?, ?)",
            DEPARTMENTS,
        )

        conn.executemany(
            "INSERT INTO courses (course_id, course_name, credits) VALUES (?, ?, ?)",
            COURSES,
        )

        faculty_rows = []
        faculty_id = 1
        for dept_id, names in FACULTY_BY_DEPT.items():
            for fname in names:
                faculty_rows.append((faculty_id, fname, dept_id))
                faculty_id += 1
        conn.executemany(
            "INSERT INTO faculty (faculty_id, name, department_id) VALUES (?, ?, ?)",
            faculty_rows,
        )

        # Generate 45 students with realistic CGPAs across departments
        student_rows = []
        used_names: set[str] = set()
        for sid in range(1, 46):
            while True:
                full_name = f"{FIRST_NAMES[(sid - 1) % len(FIRST_NAMES)]} {rng.choice(LAST_NAMES)}"
                if full_name not in used_names:
                    used_names.add(full_name)
                    break
            # Bias a healthy share in CSE and AI&DS for rich analytics
            dept_id = rng.choices([1, 2, 3, 4, 5, 6], weights=[12, 8, 6, 5, 8, 6], k=1)[0]
            semester = rng.randint(1, 8)
            base_cgpa = rng.uniform(6.2, 9.85) if dept_id in (1, 5, 6) else rng.uniform(5.8, 9.4)
            student_rows.append((sid, full_name, dept_id, semester, round(base_cgpa, 2)))

        conn.executemany(
            "INSERT INTO students (student_id, name, department_id, semester, cgpa) VALUES (?, ?, ?, ?, ?)",
            student_rows,
        )

        # Generate enrollments (3-4 courses per student)
        enrollment_rows = []
        eid = 1
        student_courses: list[tuple[int, int]] = []
        for sid, _, dept_id, _, cgpa in student_rows:
            if dept_id in (1, 5, 6):
                pool = [1, 2, 3, 4, 5, 6, 7, 11, 12]
            elif dept_id == 2:
                pool = [2, 4, 5, 8, 6, 1]
            elif dept_id == 3:
                pool = [9, 7, 1, 2]
            else:
                pool = [10, 7, 1, 2]

            chosen = rng.sample(pool, k=min(4, len(pool)))
            for cid in chosen:
                # Correlate marks loosely with student's CGPA
                marks = min(99.5, max(42.0, round(cgpa * 9.3 + rng.uniform(-12.0, 10.0), 1)))
                enrollment_rows.append((eid, sid, cid, marks))
                student_courses.append((sid, cid))
                eid += 1

        conn.executemany(
            "INSERT INTO enrollments (enrollment_id, student_id, course_id, marks) VALUES (?, ?, ?, ?)",
            enrollment_rows,
        )

        # Generate attendance records across 6 dates for enrolled courses
        dates = [
            "2026-10-05",
            "2026-10-12",
            "2026-10-19",
            "2026-10-26",
            "2026-11-02",
            "2026-11-09",
        ]
        attendance_rows = []
        aid = 1
        for sid, cid in student_courses:
            for d in dates[:4]:
                status = rng.choices(["Present", "Absent", "Late"], weights=[78, 14, 8], k=1)[0]
                attendance_rows.append((aid, sid, cid, d, status))
                aid += 1

        conn.executemany(
            "INSERT INTO attendance (attendance_id, student_id, course_id, date, status) VALUES (?, ?, ?, ?, ?)",
            attendance_rows,
        )

        # Generate fee records (1-2 installments per student)
        fee_rows = []
        fid = 1
        for sid, _, _, sem, _ in student_rows:
            status1 = rng.choices(["Paid", "Pending", "Overdue"], weights=[75, 17, 8], k=1)[0]
            fee_rows.append((fid, sid, 65000.0 if sem % 2 == 1 else 68000.0, status1))
            fid += 1
            if sid % 3 == 0:
                status2 = rng.choices(["Paid", "Pending", "Overdue"], weights=[60, 25, 15], k=1)[0]
                fee_rows.append((fid, sid, 12500.0, status2))
                fid += 1

        conn.executemany(
            "INSERT INTO fees (fee_id, student_id, amount, payment_status) VALUES (?, ?, ?, ?)",
            fee_rows,
        )

        conn.commit()
    finally:
        conn.close()

    return target


def ensure_database_seeded(database_url: str) -> Path | None:
    """Ensure a SQLite database exists and is seeded when using local SQLite."""
    if not database_url.startswith("sqlite:///"):
        return None
    raw_path = database_url.replace("sqlite:///", "", 1)
    db_path = Path(raw_path)
    if not db_path.is_absolute():
        db_path = Path.cwd() / db_path
    return seed_database(db_path, reset=False)


if __name__ == "__main__":
    out = seed_database(DEFAULT_DB_PATH, reset=True)
    print(f"Seeded QueryAI university database at: {out}")
