from sklearn.linear_model import LinearRegression
import numpy as np

# data ตัวอย่าง
"""
X = ชั่วโมงที่อ่านหนังสือ
Y = คะแนนที่ได้จากการสอบ
โมเดลของ scikit-learn ต้องการ array 2 มิติ ดังนั้นเราจึงต้องแปลงข้อมูล X ให้เป็น array 2 มิติ
ชั่วโมงอ่าน	คะแนน
1	10
2	20
3	30
4	40
5	50

AI จะใช้ข้อมูลนี้เพื่อเรียนรู้ความสัมพันธ์
"""

X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
])
y = np.array([10, 20, 30, 40, 50])

# train model 
"""
Linear Regression

โมเดลนี้จะพยายามหา
y = ax + b
"""
model = LinearRegression()
"""นี่คือขั้นตอน Training

AI จะ
1️อ่านข้อมูล X
2️อ่านคำตอบ y
3️คำนวณหาสมการที่เหมาะสมที่สุด
"""
model.fit(X, y)

# Predict ค่าใหม่
print(model.predict([[6]]))
"""
เราส่งข้อมูลใหม่เข้าไปเพื่อให้ AI ทำนายผลลัพธ์
X = 6
AI จะใช้สมการที่เรียนรู้
y = 10x
y = 10 × 6
y = 60
"""