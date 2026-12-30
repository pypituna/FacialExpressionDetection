# -*- coding: utf-8 -*-
from PyQt5.QtWidgets import QApplication , QMainWindow, QFileDialog
import sys
import os

# Make sure the path is correct relative to where this script is run
# If UIProgram is in the same directory, this might not be needed
# Or adjust as necessary: sys.path.append(os.path.dirname(__file__))
# sys.path.append('UIProgram') # Keep if UIProgram is a subdir

from UIProgram.UiMain import Ui_MainWindow # Import the updated UI class
from PyQt5 import QtCore
from PyQt5.QtCore import QTimer, Qt, QCoreApplication
import detect_tools as tools
import Config
from PyQt5 import QtGui
from PyQt5.QtGui import QPixmap
from UIProgram.QssLoader import QSSLoader # Assuming this exists and works
from ultralytics import YOLO
import cv2
import numpy as np
import torch


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super(QMainWindow, self).__init__(parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.initMain()
        self.signalconnect()
        # 加载css渲染效果 - Keep if you have a style.css
        try:
            style_file = 'UIProgram/style.css' # Adjust path if needed
            qssStyleSheet = QSSLoader.read_qss_file(style_file)
            self.setStyleSheet(qssStyleSheet)
        except FileNotFoundError:
            print(f"Warning: CSS file '{style_file}' not found. Skipping styling.")
        except Exception as e:
            print(f"Warning: Error loading CSS file '{style_file}': {e}")


        self.conf = 0.5
        self.iou = 0.7

    def initMain(self):
        # 初始化
        self.labeldict = Config.names
        self.labelchinese = Config.CH_names
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")

        # 加载模型
        try:
            # 人脸检测模型
            self.face_model = YOLO(Config.face_model_path, task='detect')
            # 预热/预加载模型
            print("Warming up face detection model...")
            self.face_model(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False, device=self.device)
            print("Face detection model ready.")

            # 表情识别模型
            self.expression_model = YOLO(Config.expression_model_path, task='classify')
            # 预热/预加载模型
            print("Warming up expression recognition model...")
            # Use appropriate size if known (e.g., 48x48 if that's the training size)
            self.expression_model(np.zeros((48, 48, 3), dtype=np.uint8), verbose=False, device=self.device)
            print("Expression recognition model ready.")

        except Exception as e:
            print(f"Error loading models: {e}")
            # Optionally disable buttons or show error message to user
            self.ui.PicBtn.setEnabled(False)
            self.ui.VideoBtn.setEnabled(False)
            self.ui.CapBtn.setEnabled(False)
            self.ui.resLb.setText("模型加载失败!")
        
        # --- ADD / MODIFY ---
        # Define fixed display area size (adjust as needed)
        self.display_width = 640
        self.display_height = 480
        # Set the initial minimum size for the label to guide the layout
        # This helps prevent it from collapsing initially.
        self.ui.label_show.setMinimumSize(QtCore.QSize(self.display_width, self.display_height))
        # Optional: Set a fixed size if you NEVER want it to change, even if space is available
        # self.ui.label_show.setFixedSize(QtCore.QSize(self.display_width, self.display_height))
        # --- END ADD / MODIFY ---

        # self.show_width = 770 # Obsolete - will use label size
        # self.show_height = 460 # Obsolete - will use label size

        self.org_path = None
        self.cv_img = None # Store the original image for redraws if needed

        self.is_camera_open = False
        self.cap = None

        # Video File Playback State
        self.is_video_playing = False
        self.is_video_paused = False

        # 更新视频图像
        self.timer_camera = QTimer() # Timer used for both camera and video file

        # Initial UI State
        self.ui.comboBox.setDisabled(True)
        self.ui.resLb.setText("请打开文件或摄像头")
        self.clear_results() # Clear probabilities and icon


    def signalconnect(self):
        # 建立信号链接
        self.ui.PicBtn.clicked.connect(self.open_img)
        # Connect Video Button to the new handler
        self.ui.VideoBtn.clicked.connect(self.handle_video_button_click)
        self.ui.CapBtn.clicked.connect(self.camera_show)
        self.ui.comboBox.activated.connect(self.combox_change)
        self.ui.exitBtn.clicked.connect(self.close) # Use self.close for cleaner exit

    def clear_results(self):
        """Clears the result labels, icon, and probability bars."""
        _translate = QtCore.QCoreApplication.translate
        self.ui.resLb.setText("暂无结果")
        self.ui.confLb.setText("")
        self.ui.resIcon.clear() # Clear the pixmap
        # Reset probability bars using the dictionary
        if hasattr(self.ui, 'prob_bars'):
            for emotion in self.ui.prob_bars:
                self.ui.prob_bars[emotion]['progress'].setValue(0)
                # Use _translate for safety if needed in future
                self.ui.prob_bars[emotion]['percent_label'].setText(_translate("MainWindow", "0%"))
        else:
             print("Warning: self.ui.prob_bars dictionary not found. Cannot clear probabilities.")
        self.ui.comboBox.clear()
        self.ui.comboBox.setDisabled(True)

    def combox_change(self):
        # 多个人脸，进行人脸选择时触发

        # --- CHANGE THIS LINE ---
        # Original: if not hasattr(self, 'all_face_infos') or not self.cv_img:
        # Fixed: Check for None explicitly
        if not hasattr(self, 'all_face_infos') or self.cv_img is None:
        # --- END OF CHANGE ---
            print("combox_change: Missing data (all_face_infos or cv_img is None)") # Added print
            return # No data to process

        com_text = self.ui.comboBox.currentText()
        if not com_text: # Handle empty combobox case
             return

        face_cvimg_display = self.cv_img.copy() # Start with the original image for display

        infos_to_draw = []
        selected_prob = None
        selected_label = "暂无结果"
        selected_chinese = ""
        selected_conf_text = ""
        selected_icon_path = None

        if com_text == '全部':
            infos_to_draw = self.all_face_infos
            if infos_to_draw: # Display info for the first face in 'All' mode
                selected_prob = infos_to_draw[0][1]
        else:
            try:
                index = int(com_text.split('_')[-1])
                if 0 <= index < len(self.all_face_infos):
                    infos_to_draw = [self.all_face_infos[index]]
                    selected_prob = infos_to_draw[0][1]
                else:
                    print(f"Warning: Invalid index {index} selected.")
                    self.clear_results()
                    # Keep the original image displayed without boxes
                    self.display_image(self.cv_img)
                    return
            except (ValueError, IndexError) as e:
                print(f"Error parsing combobox selection: {e}")
                self.clear_results()
                self.display_image(self.cv_img)
                return

        # Draw boxes and labels for selected faces
        for location, prob in infos_to_draw:
            left, top, right, bottom = location
            num = np.argmax(prob)
            label = self.labeldict[num]
            face_cvimg_display = cv2.rectangle(face_cvimg_display, (left, top), (right, bottom), (50, 50, 250), 3)
            # Ensure text doesn't go off-screen (simple check)
            text_y = top - 10 if top - 10 > 10 else top + 15
            face_cvimg_display = cv2.putText(face_cvimg_display, label, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 250), 2, cv2.LINE_AA)

        # Update results display based on the *first* selected face (or the single selected one)
        if selected_prob is not None:
            num = np.argmax(selected_prob)
            selected_label = self.labeldict[num]
            selected_chinese = self.labelchinese[num]
            icon_name = selected_label + '.png'
            selected_icon_path = os.path.join('UIProgram/ui_imgs', icon_name) # Adjust path if needed
            max_conf = max(selected_prob) * 100
            selected_conf_text = '{:.2f}%'.format(max_conf)
            self.set_prob(selected_prob) # Update progress bars for this selection

        # Update UI elements
        self.ui.resLb.setText(f"{selected_label}({selected_chinese})")
        if selected_icon_path and os.path.exists(selected_icon_path):
             pix = QPixmap(selected_icon_path)
             self.ui.resIcon.setPixmap(pix)
             self.ui.resIcon.setScaledContents(True)
        else:
             self.ui.resIcon.clear()
             if selected_icon_path: # Only print warning if a path was expected
                 print(f"Warning: Icon file not found: {selected_icon_path}")

        self.ui.confLb.setText(selected_conf_text)

        # Display the image with drawn boxes
        self.display_image(face_cvimg_display)


    def open_img(self):
        # 打开图片
        self.video_stop() # Stop video/camera if running
        self.camera_stop() # Ensure camera is also fully stopped and button reset

        file_path, _ = QFileDialog.getOpenFileName(self, '打开图片', './', "Image files (*.jpg *.jpeg *.png *.bmp *.tiff)")
        if not file_path:
            return

        self.org_path = file_path
        self.cv_img = tools.img_cvread(self.org_path) # Load the image

        if self.cv_img is None:
             print(f"Error: Could not read image file: {file_path}")
             self.clear_results()
             self.ui.label_show.setText("无法加载图片")
             return

        # Perform detection and recognition
        processed_img, self.all_face_infos = self.process_single_image(self.cv_img)

        if self.all_face_infos:
            # Enable and populate combobox
            choose_list = ['全部'] + [f'face_{index}' for index in range(len(self.all_face_infos))]
            self.ui.comboBox.clear()
            self.ui.comboBox.addItems(choose_list)
            self.ui.comboBox.setDisabled(False)
            # Trigger display update for the first face ('全部' selection)
            self.combox_change()
            # Display the image with all boxes drawn initially
            # self.display_image(processed_img) # combox_change handles display now
        else:
            # No faces found
            self.clear_results()
            self.ui.resLb.setText("未检测到人脸")
            self.display_image(self.cv_img) # Display original image

    def process_single_image(self, cv_image):
        """Detects faces and recognizes expressions in a single OpenCV image."""
        face_cvimg, faces, locations = self.face_detect(cv_image, self.face_model)
        all_infos = []

        if faces: # Check if faces is not None and not empty
            for i in range(len(faces)):
                left, top, right, bottom = locations[i]
                # --- Expression Recognition ---
                try:
                    # 彩色图片变灰度图
                    img_gray = cv2.cvtColor(faces[i], cv2.COLOR_BGR2GRAY)
                    # 灰度图变3通道 (Model might expect 3 channels)
                    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
                    # Recognize - make sure input size matches model if necessary
                    # img_resized = cv2.resize(img_rgb, (48, 48)) # Example resize if model expects 48x48
                    rec_res = self.expression_model(img_rgb, verbose=False, device=self.device) # Pass preprocessed img
                    probs = rec_res[0].probs.data.cpu().tolist() # Get probs from GPU if needed
                except Exception as e:
                    print(f"Error during expression recognition for face {i}: {e}")
                    probs = [0.0] * len(self.labeldict) # Assign zero probs on error

                # --- Add Label to Image ---
                num = np.argmax(probs)
                label = self.labeldict[num]
                # Ensure text doesn't go off-screen (simple check)
                text_y = top - 10 if top - 10 > 10 else top + 15
                face_cvimg = cv2.putText(face_cvimg, label, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 250), 2, cv2.LINE_AA)

                all_infos.append([locations[i], probs])

        return face_cvimg, all_infos


    def get_video_path(self):
        # Allow common video formats
        file_path, _ = QFileDialog.getOpenFileName(self, '打开视频', './', "Video files (*.avi *.mp4 *.mov *.mkv *.wmv)")
        if not file_path:
            return None
        self.org_path = file_path
        return file_path

    def video_start(self):
        # 定时器开启，每隔一段时间，读取一帧
        if not self.timer_camera.isActive():
            self.timer_camera.start(30) # ~33 FPS timeout
            self.timer_camera.timeout.connect(self.open_frame)
            print("Timer started")


    def video_stop(self):
        # Stop timer and release resources, reset state
        print("Stopping video...")
        self.timer_camera.stop()
        if self.cap is not None:
            self.cap.release()
            print("Capture released.")
        self.cap = None
        self.is_video_playing = False
        self.is_video_paused = False
        self.ui.VideoBtn.setText('打开视频') # Reset button text
        self.ui.label_show.clear() # Clear display area
        # self.clear_results() # Optionally clear results area too

    def camera_stop(self):
         # Stops the camera if it's running
         if self.is_camera_open:
              print("Stopping camera...")
              self.timer_camera.stop()
              if self.cap:
                   self.cap.release()
                   print("Capture released.")
              self.cap = None
              self.is_camera_open = False
              self.ui.CapBtn.setText('打开摄像头')
              self.ui.label_show.clear()
              # self.clear_results() # Optionally clear


    def toggle_video_pause(self):
        """ Toggles pause/resume state for video file playback """
        if not self.is_video_playing:
            return # Do nothing if no video is loaded

        self.is_video_paused = not self.is_video_paused

        if self.is_video_paused:
            self.timer_camera.stop()
            self.ui.VideoBtn.setText('继续视频')
            print("Video paused.")
        else:
            self.timer_camera.start(30) # Resume timer
            self.ui.VideoBtn.setText('暂停视频')
            print("Video resumed.")


    def handle_video_button_click(self):
        """ Handles clicks on the Video button """
        if self.is_video_playing:
            # If a video is loaded, toggle pause/resume
            self.toggle_video_pause()
        else:
            # If no video is loaded, open a new one
            self.vedio_show()


    def open_frame(self):
        # Process frame for both video file and camera
        if self.cap is None or not self.cap.isOpened():
             print("Warning: Capture device not open.")
             self.video_stop() # Stop cleanly if cap fails
             self.camera_stop()
             return

        ret, image = self.cap.read()
        if ret:
            processed_img, all_infos = self.process_single_image(image)

            # Display results (e.g., for the first detected face)
            if all_infos:
                 location, probs = all_infos[0] # Get info for the first face
                 num = np.argmax(probs)
                 label = self.labeldict[num]
                 chinese_label = self.labelchinese[num]
                 self.ui.resLb.setText(f"{label}({chinese_label})")

                 icon_name = label + '.png'
                 icon_path = os.path.join('UIProgram/ui_imgs', icon_name) # Adjust path
                 if os.path.exists(icon_path):
                     pix = QPixmap(icon_path)
                     self.ui.resIcon.setPixmap(pix)
                     self.ui.resIcon.setScaledContents(True)
                 else:
                     self.ui.resIcon.clear()

                 max_conf = max(probs) * 100
                 self.ui.confLb.setText('{:.2f}%'.format(max_conf))
                 self.set_prob(probs)
            else:
                 # Optionally clear results if no face found in frame
                 self.clear_results()
                 self.ui.resLb.setText("未检测到人脸")


            # Display the processed frame
            self.display_image(processed_img)

        else:
            # End of video file or camera error
            print("End of video or cannot read frame.")
            self.video_stop()
            self.camera_stop()


    def vedio_show(self):
        # Handles opening a new video file
        self.camera_stop() # Stop camera if running
        # Stop previous video if any (video_stop handles cap release and timer)
        self.video_stop()

        self.clear_results()
        self.ui.comboBox.setDisabled(True) # Disable combobox for video/camera

        video_path = self.get_video_path()
        if not video_path:
            return # User cancelled

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            print(f"Error: Cannot open video file: {video_path}")
            self.ui.label_show.setText("无法打开视频")
            self.cap = None
            return

        # Set state for video playback
        self.is_video_playing = True
        self.is_video_paused = False
        self.ui.VideoBtn.setText('暂停视频') # Update button text
        self.video_start() # Start the timer to process frames


    def camera_show(self):
        # Toggles the camera feed ON/OFF
        if self.is_video_playing:
            self.video_stop() # Stop video file if playing

        self.clear_results()
        self.ui.comboBox.setDisabled(True)

        self.is_camera_open = not self.is_camera_open

        if self.is_camera_open:
            self.ui.CapBtn.setText('关闭摄像头')
            self.cap = cv2.VideoCapture(0) # Use camera index 0
            if not self.cap.isOpened():
                 print("Error: Cannot open camera.")
                 self.ui.label_show.setText("无法打开摄像头")
                 self.is_camera_open = False # Reset state
                 self.ui.CapBtn.setText('打开摄像头')
                 self.cap = None
                 return
            print("Camera opened.")
            self.video_start() # Start timer for camera frames
        else:
            self.camera_stop() # Handles timer stop, release, button text, clear


    def get_resize_size(self, img):
        # Calculates resize dimensions to fit label_show while maintaining aspect ratio.
        if img is None:
            return 0, 0

        # Get the current size of the label display area
        label_width = self.ui.label_show.width()
        label_height = self.ui.label_show.height()

        if label_width <= 0 or label_height <= 0:
            return 320, 240 # Return a default small size if label isn't rendered yet

        img_height, img_width, _ = img.shape
        if img_width <= 0 or img_height <= 0:
             return label_width, label_height # Should not happen with valid image

        # Determine aspect ratios
        img_ratio = img_width / img_height
        label_ratio = label_width / label_height

        if img_ratio >= label_ratio:
            # Image is wider or same ratio as label: Fit width
            target_width = label_width
            target_height = int(target_width / img_ratio)
        else:
            # Image is taller than label: Fit height
            target_height = label_height
            target_width = int(target_height * img_ratio)

        # Ensure dimensions are at least 1x1
        target_width = max(1, target_width)
        target_height = max(1, target_height)

        return target_width, target_height

    def display_image(self, cv_img):
        """ Resizes OpenCV image to fit fixed display dimensions and displays it. """
        if cv_img is None:
            # Clear the label to the defined minimum size
            # Create a transparent pixmap of the target size to maintain layout space
            placeholder = QPixmap(self.display_width, self.display_height)
            placeholder.fill(QtCore.Qt.transparent) # Or a background color from your theme
            self.ui.label_show.setPixmap(placeholder)
            # self.ui.label_show.clear() # Might cause layout collapse, use placeholder instead
            return

        try:
            img_height, img_width = cv_img.shape[:2]
            if img_width <= 0 or img_height <= 0:
                print("Warning: Invalid image dimensions in display_image.")
                # Display placeholder on error
                placeholder = QPixmap(self.display_width, self.display_height)
                placeholder.fill(QtCore.Qt.transparent)
                self.ui.label_show.setPixmap(placeholder)
                return

            # Calculate target size maintaining aspect ratio to fit WITHIN display_width/height
            img_ratio = img_width / img_height
            target_w = self.display_width
            target_h = int(target_w / img_ratio)

            # If calculated height exceeds target, recalculate based on height
            if target_h > self.display_height:
                target_h = self.display_height
                target_w = int(target_h * img_ratio)

            # Ensure dimensions are at least 1x1
            target_w = max(1, target_w)
            target_h = max(1, target_h)

            # Resize the OpenCV image
            resized_cvimg = cv2.resize(cv_img, (target_w, target_h), interpolation=cv2.INTER_AREA)

            # Convert the resized OpenCV image to QPixmap
            pix_img = tools.cvimg_to_qpiximg(resized_cvimg)

            # Create a final QPixmap of the *fixed* display size, transparent background
            final_pixmap = QPixmap(self.display_width, self.display_height)
            final_pixmap.fill(QtCore.Qt.transparent) # Fill with transparency

            # Paint the scaled image onto the center of the fixed-size pixmap
            painter = QtGui.QPainter(final_pixmap)
            # Calculate top-left corner to center the image
            x_offset = (self.display_width - pix_img.width()) // 2
            y_offset = (self.display_height - pix_img.height()) // 2
            painter.drawPixmap(x_offset, y_offset, pix_img)
            painter.end()

            # Set the final fixed-size pixmap on the label
            self.ui.label_show.setPixmap(final_pixmap)
            # Alignment is less critical now but doesn't hurt
            self.ui.label_show.setAlignment(Qt.AlignCenter)

        except Exception as e:
            print(f"Error resizing or displaying image: {e}")
            # Display placeholder on error
            placeholder = QPixmap(self.display_width, self.display_height)
            placeholder.fill(QtCore.Qt.transparent)
            self.ui.label_show.setPixmap(placeholder)


    def face_detect(self, image, face_model):
        # 进行人脸检测，并截取人脸图片
        image_copy = image.copy()
        faces = []
        face_locations = []
        try:
            results = face_model(image, conf=self.conf, iou=self.iou, verbose=False, device=self.device)
            # Ensure results[0].boxes is not None and has data
            if results and results[0].boxes is not None and len(results[0].boxes.data):
                face_locations_float = results[0].boxes.xyxy.cpu().tolist() # Ensure tensor is on CPU
                for each in face_locations_float:
                    # Clamp coordinates to image boundaries and ensure valid ranges
                    left, top, right, bottom = map(int, each)
                    h, w = image.shape[:2]
                    left = max(0, left)
                    top = max(0, top)
                    right = min(w - 1, right)
                    bottom = min(h - 1, bottom)

                    # Ensure coordinates define a valid area (width/height > 0)
                    if right > left and bottom > top:
                         face_locations.append([left, top, right, bottom])
                         faces.append(image[top:bottom, left:right])
                         image_copy = cv2.rectangle(image_copy, (left, top), (right, bottom), (50, 50, 250), 3)
                    else:
                         print(f"Warning: Invalid face box skipped: {[left, top, right, bottom]}")


        except Exception as e:
             print(f"Error during face detection: {e}")
             return image, None, None # Return original image on error

        if not faces: # Check if lists are empty after processing
            return image, None, None
        else:
            return image_copy, faces, face_locations


    def set_prob(self, probs):
        # 显示各表情概率值 using the prob_bars dictionary from the UI
        _translate = QtCore.QCoreApplication.translate # For potential future use
        if not hasattr(self.ui, 'prob_bars'):
             print("Error: UI object does not have 'prob_bars' dictionary.")
             return

        if len(probs) != len(self.labeldict):
             print(f"Error: Number of probabilities ({len(probs)}) does not match expected number ({len(self.labeldict)}).")
             # Optionally clear bars
             for emotion in self.ui.prob_bars:
                  self.ui.prob_bars[emotion]['progress'].setValue(0)
                  self.ui.prob_bars[emotion]['percent_label'].setText(_translate("MainWindow", "0%"))
             return

        # Iterate through the *expected* order defined in Config.names (self.labeldict)
        for i, emotion_key in enumerate(self.labeldict):
             if emotion_key in self.ui.prob_bars:
                 prob_value = probs[i] # Get probability using index matching Config.names order
                 percent_value = round(prob_value * 100)
                 label_text = '{:.2f}%'.format(prob_value * 100)

                 self.ui.prob_bars[emotion_key]['progress'].setValue(percent_value)
                 self.ui.prob_bars[emotion_key]['percent_label'].setText(label_text)
             else:
                 print(f"Warning: Emotion key '{emotion_key}' not found in ui.prob_bars.")

    def closeEvent(self, event):
        # Clean up resources on closing the application window
        print("Closing application...")
        self.video_stop()
        self.camera_stop()
        # Add any other cleanup needed
        event.accept() # Accept the close event


if __name__ == "__main__":
    app = QApplication(sys.argv)
    # Apply fusion style for more modern look (optional)
    # app.setStyle('Fusion')
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())