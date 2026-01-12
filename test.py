import pandas as pd
import random

# Define the column names exactly as your model expects them
columns = [
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Tuition fees up to date',
    'Age at enrollment',
    'Curricular units 2nd sem (evaluations)',
    'Admission grade',
    'Course',
    'Previous qualification (grade)',
    'Application mode',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (enrolled)',
    "Mother's occupation",
    'Curricular units 2nd sem (enrolled)'
]

# Generate 5 random students
data = []
for _ in range(5):
    student = {
        'Curricular units 2nd sem (approved)': random.randint(0, 10),
        'Curricular units 2nd sem (grade)': round(random.uniform(0, 20), 1),
        'Curricular units 1st sem (approved)': random.randint(0, 10),
        'Curricular units 1st sem (grade)': round(random.uniform(0, 20), 1),
        'Tuition fees up to date': random.choice([0, 1]),
        'Age at enrollment': random.randint(18, 40),
        'Curricular units 2nd sem (evaluations)': random.randint(0, 15),
        'Admission grade': round(random.uniform(95, 200), 1),
        'Course': random.randint(1, 17),
        'Previous qualification (grade)': round(random.uniform(95, 200), 1),
        'Application mode': random.randint(1, 57),
        'Curricular units 1st sem (evaluations)': random.randint(0, 15),
        'Curricular units 1st sem (enrolled)': random.randint(5, 10),
        "Mother's occupation": random.randint(1, 150),
        'Curricular units 2nd sem (enrolled)': random.randint(5, 10)
    }
    data.append(student)

# Create DataFrame
df_test = pd.DataFrame(data)

# Save to CSV
df_test.to_csv('test_students.csv', index=False)
print("test_students.csv created successfully!")
print(df_test.head())