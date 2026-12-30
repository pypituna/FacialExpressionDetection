#coding:utf-8

# 图片及视频检测结果保存路径
save_path = 'save_data'

# 使用的模型路径
face_model_path = 'models/yolov8n-face.pt'
expression_model_path = 'models/expression_cls.pt'


# In Config.py (or relevant config file)
names = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Make sure CH_names also corresponds if used elsewhere, e.g.:
CH_names = ["生气", "厌恶", "害怕", "高兴", "中立", "伤心", "惊讶"]
# Or if CH_names is meant to be English:
# CH_names = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
# But ensure 'names' matches the UI keys.
