import pymysql
import sys

def verify_db():
    from src.models import get_db_connection
    try:
        conn = get_db_connection()
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            print("--- DATABASE VERIFICATION ---")
            
            # Check patients table
            cursor.execute("SELECT COUNT(*) as count FROM patients")
            p_count = cursor.fetchone()['count']
            print(f"Total Patients: {p_count}")
            
            # Check clinical_records table
            cursor.execute("SELECT COUNT(*) as count FROM clinical_records")
            cr_count = cursor.fetchone()['count']
            print(f"Total Clinical Records: {cr_count}")
            
            # Check ai_diagnoses table
            cursor.execute("SELECT COUNT(*) as count FROM ai_diagnoses")
            ad_count = cursor.fetchone()['count']
            print(f"Total AI Diagnoses: {ad_count}")
            
            if ad_count > 0:
                print("\n--- Latest Diagnosis Record ---")
                cursor.execute("SELECT * FROM ai_diagnoses ORDER BY id DESC LIMIT 1")
                latest = cursor.fetchone()
                for k, v in latest.items():
                    print(f"{k}: {v}")
                    
        conn.close()
    except Exception as e:
        print(f"Database error: {e}")

if __name__ == '__main__':
    verify_db()
