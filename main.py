import cv2
import numpy as np
import tensorflow as tf

# ======================
# PATHS
# ======================
MODEL_DET = r"C:\Users\HP\Downloads\Straw_HoaQua_int8.tflite"
MODEL_STAGE = r"C:\Users\HP\Downloads\Straw_4stages_int8.tflite"

IMAGE_PATH = r"C:\Users\HP\Downloads\test images\test23.png"

INPUT_SIZE = 320
CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.45

det_classes = ["Strawberry", "Flower"]
stage_classes = ["Green", "Ripe", "Damaged", "Turning"]

# ======================
# LOAD MODEL
# ======================
def load_model(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

det_model = load_model(MODEL_DET)
stage_model = load_model(MODEL_STAGE)

det_in = det_model.get_input_details()
det_out = det_model.get_output_details()

stage_in = stage_model.get_input_details()
stage_out = stage_model.get_output_details()

# ======================
# PREPROCESS
# ======================
def preprocess(image, input_details):
    img = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    scale, zero = input_details[0]['quantization']

    img = img.astype(np.float32) / 255.0
    img = img / scale + zero
    img = img.astype(np.int8)

    return np.expand_dims(img, axis=0)

# ======================
# INFERENCE
# ======================
def run_inference(interpreter, input_details, output_details, image):
    inp = preprocess(image, input_details)

    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])

    scale, zero = output_details[0]['quantization']
    output = (output.astype(np.float32) - zero) * scale

    return output[0]

# ======================
# DETECTION PARSER
# ======================
def parse_detections(pred, orig_w, orig_h):
    boxes = pred[0:4]
    class_probs = pred[4:]

    boxes_xywh = []
    conf_list = []
    class_ids = []

    for i in range(class_probs.shape[1]):
        class_id = np.argmax(class_probs[:, i])
        conf = class_probs[class_id][i]

        if conf < CONF_THRESHOLD:
            continue

        x, y, w, h = boxes[:, i]

        x1 = int((x - w/2) * orig_w)
        y1 = int((y - h/2) * orig_h)
        x2 = int((x + w/2) * orig_w)
        y2 = int((y + h/2) * orig_h)

        boxes_xywh.append([x1, y1, x2-x1, y2-y1])
        conf_list.append(float(conf))
        class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(
        boxes_xywh,
        conf_list,
        CONF_THRESHOLD,
        NMS_THRESHOLD
    )

    results = []
    if len(indices) > 0:
        for i in indices:
            i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
            results.append({
                "box": boxes_xywh[i],
                "class_id": class_ids[i],
                "conf": conf_list[i]
            })

    return results

# ======================
# DRAW
# ======================
def draw_label(image, x, y, w, h, label, color):
    cv2.rectangle(image, (x, y), (x+w, y+h), color, 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1

    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

    center_x = x + w // 2
    center_y = y + h // 2

    text_x = int(center_x - text_w / 2)
    text_y = int(center_y + text_h / 2)

    cv2.putText(image, label, (text_x, text_y),
                font, font_scale, color, thickness)

# ======================
# MAIN
# ======================
image = cv2.imread(IMAGE_PATH)
orig_h, orig_w = image.shape[:2]

flower_count = 0
stage_counts = [0, 0, 0, 0]  # Green, Ripe, Damaged, Turning

# ---------- STEP 1 ----------
det_pred = run_inference(det_model, det_in, det_out, image)
detections = parse_detections(det_pred, orig_w, orig_h)

# ---------- STEP 2 ----------
for det in detections:
    x, y, w, h = det["box"]
    class_id = det["class_id"]

    label = det_classes[class_id]

    # FLOWER → draw directly
    if label == "Flower":
        flower_count += 1

        label_text = f"Flower {det['conf']:.2f}"
        draw_label(image, x, y, w, h, label_text, (0,255,0))

    # STRAWBERRY → run stage model
    elif label == "Strawberry":

        crop = image[max(0,y):max(0,y+h), max(0,x):max(0,x+w)]
        if crop.size == 0:
            continue

        stage_pred = run_inference(stage_model, stage_in, stage_out, crop)
        stage_dets = parse_detections(stage_pred, w, h)

        if len(stage_dets) > 0:
            best = max(stage_dets, key=lambda x: x["conf"])
            stage_id = best["class_id"]
            stage_label = stage_classes[stage_id]

            stage_counts[stage_id] += 1

            label_text = f"{stage_label} {best['conf']:.2f}"
            draw_label(image, x, y, w, h, label_text, (0,0,255))

# ======================
# SHOW
# ======================
screen_w, screen_h = 1280, 720
h, w = image.shape[:2]
scale = min(screen_w/w, screen_h/h)

resized = cv2.resize(image, (int(w*scale), int(h*scale)))

print("\n===== COUNT RESULT =====")
print(f"Flower: {flower_count}")
print(f"Green: {stage_counts[0]}")
print(f"Turning: {stage_counts[3]}")
print(f"Ripe: {stage_counts[1]}")
print(f"Damaged: {stage_counts[2]}")

cv2.imshow("Result", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("result.jpg", image)