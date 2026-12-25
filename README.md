# AR Word Search Solver

نظام رؤية حاسوبية كلاسيكية يقرأ ورقة Word Search من الكاميرا، يكتشف الشبكة ويحوّلها إلى مستطيل منتظم، يقرأ الحروف بـTemplate Matching، يبحث عن الكلمات في الاتجاهات الثمانية، ويتتبّع الورقة على الفيديو.

المكتبات: Python، OpenCV، NumPy فقط (بدون Deep Learning أو OCR).

## بنية المشروع

| المجلد | المهمة | الوظيفة |
|---|---|---|
| `ar_wordsearch/video_pipeline/` | T1 | قراءة الكاميرا/الفيديو/الصور، الفلاتر (Gaussian, Median, Bilateral)، Otsu/Adaptive، Motion Blur، قياس FPS |
| `ar_wordsearch/grid_detection/` | T2 | كشف الشبكة (Contours + Quadrilaterals)، ترتيب الزوايا، Perspective Warp، Homography، عدد الصفوف والأعمدة، Cell Map والجيران |
| `ar_wordsearch/letter_recognition/` | T3 | قوالب A–Z × 4 خطوط، Connected Components، Template Matching، أفضل 3 Candidates، Confusion Matrix، تحليل الأخطاء، الحروف المتشابهة، Orientation، Search Engine، Tolerant Search |
| `ar_wordsearch/tracking/` | T4 | State Machine (SEARCH/LOCK/READ/TRACK/LOST)، Lucas-Kanade + RANSAC، ORB Recovery، Voting زمني، Occlusion، Illumination، كشف استبدال الورقة |

## التشغيل

من مجلد `ar_wordsearch`:

```bash
python main.py --source 0 --words ../data/words/word.txt
python main.py --source ../sample_videos/test_video.mp4 --words ../data/words/word.txt
python main.py --source ../snapshot --words ../data/words/word.txt
```

أو من جذر المشروع:

```bash
python -m ar_wordsearch --source 0 --words data/words/word.txt
```

خيارات مفيدة: `--mirror`، `--debug`، `--no-display`، `--max-frames`، `--stats stats.json`، `--save-reads`.

المفاتيح: `q` خروج، `p` إيقاف مؤقت، `r` إعادة تهيئة التتبع، `d` لوحة الحروف، `s` حفظ Snapshot.

## الاختبارات

من مجلد `ar_wordsearch`:

```bash
PYTHONPATH=. python letter_recognition/test_template_builder.py
PYTHONPATH=. python letter_recognition/test_letter_features.py
PYTHONPATH=. python letter_recognition/test_letter_reader.py
PYTHONPATH=. python letter_recognition/test_search_engine.py
PYTHONPATH=. python letter_recognition/test_tolerant_search.py
PYTHONPATH=. python letter_recognition/test_orientation_detector.py
PYTHONPATH=. python tracking/test_tracking.py
PYTHONPATH=. python grid_detection/test_grid_detector.py
```

التقييم:

```bash
PYTHONPATH=. python letter_recognition/confusion_matrix.py
PYTHONPATH=. python letter_recognition/confusion_evaluator.py
```
