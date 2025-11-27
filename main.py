import cv2
import torch
from collections import Counter
from datetime import datetime


YOLO_CLASSES_UK = {
    'person': 'людина',
    'bicycle': 'велосипед',
    'car': 'автомобіль',
    'motorcycle': 'мотоцикл',
    'airplane': 'літак',
    'bus': 'автобус',
    'train': 'потяг',
    'truck': 'вантажівка',
    'boat': 'човен',
    'traffic light': 'світлофор',
    'fire hydrant': 'пожежний гідрант',
    'stop sign': 'знак стоп',
    'bench': 'лава',
    'bird': 'птах',
    'cat': 'кіт',
    'dog': 'собака',
    'horse': 'кінь',
    'sheep': 'вівця',
    'cow': 'корова',
    'elephant': 'слон',
    'zebra': 'зебра',
    'giraffe': 'жирафа',
    'backpack': 'рюкзак',
    'umbrella': 'парасолька',
    'handbag': 'сумка',
    'tie': 'краватка',
    'suitcase': 'валіза',
    'frisbee': 'фрісбі',
    'skis': 'лижі',
    'snowboard': 'сноуборд',
    'sports ball': 'м’яч',
    'kite': 'повітряний змій',
    'bottle': 'пляшка',
    'cup': 'чашка',
    'chair': 'стілець',
    'couch': 'диван',
    'potted plant': 'кімнатна рослина',
    'tv': 'телевізор',
    'laptop': 'ноутбук',
    'cell phone': 'телефон',
    'clock': 'годинник',
    'book': 'книга',
    'teddy bear': 'плюшевий ведмедик'

}

def translate_label(class_name: str) -> str:
    """
    Повертає українську назву класу, якщо вона є в словнику.
    Інакше повертає оригінальну назву.
    """
    return YOLO_CLASSES_UK.get(class_name, class_name)


def main():

    log_file = open('detections_log.txt', 'a', encoding='utf-8')


    print("Завантаження моделі YOLOv5s...")
    model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
    model.conf = 0.4  # поріг впевненості (0–1)


    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Не вдалося відкрити вебкамеру")
        log_file.close()
        return

    print("✅ Старт розпізнавання. Натисни 'q' для виходу.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Не вдалося зчитати кадр з камери")
                break


            results = model(frame)
            df = results.pandas().xyxy[0]


            object_counts = Counter()


            for _, row in df.iterrows():
                x1 = int(row['xmin'])
                y1 = int(row['ymin'])
                x2 = int(row['xmax'])
                y2 = int(row['ymax'])
                conf = float(row['confidence'])
                class_name = str(row['name'])

                label_uk = translate_label(class_name)
                confidence_percent = conf * 100.0

                # Лічильник об'єктів
                object_counts[label_uk] += 1

                # Малюємо рамку
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Текст над рамкою
                text = f"{label_uk} {confidence_percent:.1f}%"
                cv2.putText(
                    frame,
                    text,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_COMPLEX, 0.6,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA
                )


                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                log_line = f"[{timestamp}] Виявлено: {label_uk} ({confidence_percent:.1f}%)\n"
                log_file.write(log_line)


            log_file.flush()


            y0 = 25
            dy = 25
            cv2.rectangle(frame, (0, 0), (320, 110), (0, 0, 0), -1)  # фон під текст (напівпрозорий можна зробити через addWeighted)

            cv2.putText(
                frame,
                "Статистика (топ-3):",
                (10, y0),
                cv2.FONT_HERSHEY_COMPLEX,
                0.7,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            for i, (label_uk, count) in enumerate(object_counts.most_common(3), start=1):
                line = f"{i}. {label_uk}: {count}"
                cv2.putText(
                    frame,
                    line,
                    (10, y0 + i * dy),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )


            cv2.imshow("YOLOv5 - Розпізнавання об'єктів (натисни 'q' для виходу)", frame)

            # Вихід по клавіші 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        log_file.close()
        print("👋 Роботу завершено, камера та файл закриті.")


if __name__ == "__main__":
    main()
