# Microbiome Prediction Project

פרויקט למידת מכונה לחיזוי התפלגות אוכלוסיות חיידקים בצואה של בבונים.

## מטרת הפרויקט

הפרויקט נועד לבנות מודלים לחיזוי התפלגות אוכלוסיות חיידקים בצואה של בבונים על בסיס נתוני מטהדאטה. הפרויקט כולל שלושה מודלים שונים:

1. **מודל כללי** - לוקח בחשבון את כל הפרמטרים באופן שווה
2. **מודל מבוסס עונה** - מודלים נפרדים לעונה היבשה והרטובה
3. **מודל Time Series** - מודל LSTM שמתחשב ברצף הזמני של הבדיקות

## מבנה הפרויקט

```
microbiom_workshop/
├── data/                          # קבצי נתונים
│   ├── train_data.csv            # נתוני התפלגות חיידקים
│   └── train_metadata.csv        # מטהדאטה
├── src/                          # קוד המקור
│   ├── data_loader.py            # טעינת ועיבוד נתונים
│   ├── preprocessing.py          # עיבוד מקדים
│   ├── models/                   # המודלים
│   │   ├── base_model.py         # מודל בסיס
│   │   ├── general_model.py      # מודל כללי
│   │   ├── seasonal_model.py     # מודל מבוסס עונה
│   │   └── timeseries_model.py   # מודל time series
│   └── evaluation.py             # הערכה ומטריקות
├── config/                       # הגדרות
│   └── config.yaml              # קובץ הגדרות
├── models/                       # מודלים מאומנים (נוצרים אוטומטית)
├── main_new.py                   # הרצה ראשית
├── requirements.txt              # תלויות
└── README.md                     # קובץ זה
```

## התקנה

1. התקן את התלויות:
```bash
pip install -r requirements.txt
```

2. וודא שקבצי הנתונים נמצאים בתיקיית `data/`:
   - `train_data.csv` - נתוני התפלגות חיידקים
   - `train_metadata.csv` - מטהדאטה

## הרצה

הרץ את הפרויקט הראשי:
```bash
python main_new.py
```

הסקריפט יריץ את כל שלושת המודלים ויציג:
- סיכום נתונים
- תוצאות אימון לכל מודל
- השוואה בין המודלים
- דוח הערכה מפורט

## המודלים

### 1. מודל כללי (General Model)
- משתמש בכל הפרמטרים באופן שווה
- מבוסס על XGBoost עם MultiOutputRegressor
- מתאים למקרים שבהם כל הפרמטרים חשובים באותה מידה

### 2. מודל מבוסס עונה (Seasonal Model)
- מודלים נפרדים לעונה היבשה והרטובה
- מאפשר למודל ללמוד דפוסים שונים לכל עונה
- מתאים למקרים שבהם יש הבדלים משמעותיים בין העונות

### 3. מודל Time Series (LSTM)
- מודל LSTM שמתחשב ברצף הזמני
- משתמש ב-5 בדיקות קודמות לחיזוי הבדיקה הבאה
- מתאים למקרים שבהם יש תלות זמנית בין הבדיקות

## מטריקות הערכה

הפרויקט משתמש במספר מטריקות להערכת המודלים:

- **Bray-Curtis Distance** - מרחק בין התפלגויות חיידקים
- **Cosine Similarity** - דמיון קוסינוס
- **Euclidean Distance** - מרחק אוקלידי
- **Compositional Accuracy** - דיוק בהתפלגות
- **MSE/MAE** - שגיאות רגילות

## קבצי פלט

הפרויקט יוצר את הקבצים הבאים:

- `models/` - תיקייה עם המודלים המאומנים
- `evaluation_report.txt` - דוח הערכה מפורט
- גרפים השוואתיים (מוצגים על המסך)

## הגדרות

ניתן לשנות את ההגדרות בקובץ `config/config.yaml`:

- פרמטרי המודלים
- גודל קבוצת הבדיקה
- מטריקות הערכה
- פרמטרי LSTM

## דוגמה לשימוש

```python
from src.data_loader import DataLoader
from src.models.general_model import GeneralModel
from src.evaluation import ModelEvaluator

# טעינת נתונים
data_loader = DataLoader()
X, y = data_loader.prepare_features_targets()

# אימון מודל
model = GeneralModel(config)
model.train(X_train, y_train)

# חיזוי
predictions = model.predict(X_test)

# הערכה
evaluator = ModelEvaluator()
metrics = evaluator.evaluate_predictions(y_test, predictions)
```

## הערות חשובות

1. הנתונים חייבים להיות בפורמט הנכון עם עמודת `sample` שמחברת בין הקבצים
2. המודל Time Series דורש רצפים של לפחות 6 בדיקות לכל בבון
3. המודלים שומרים את עצמם אוטומטית בתיקיית `models/`
4. ניתן לטעון מודלים מאומנים באמצעות `load_model()`

## פתרון בעיות

אם אתה נתקל בבעיות:

1. וודא שכל התלויות מותקנות: `pip install -r requirements.txt`
2. וודא שקבצי הנתונים נמצאים בתיקיית `data/`
3. בדוק שהנתונים בפורמט הנכון
4. אם יש בעיות עם TensorFlow, נסה להתקין גרסה תואמת למערכת ההפעלה שלך 