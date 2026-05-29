import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import os

# --- NUEVA CONFIGURACIÓN MEDIAPIPE (Compatible con Python 3.12) ---
# MediaPipe moderno requiere un archivo de modelo llamado 'hand_landmarker.task'
# Si no lo tienes, el programa intentará descargarlo automáticamente.
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Descargando modelo de reconocimiento de manos (hand_landmarker.task)...")
    import urllib.request
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.8,
    min_hand_presence_confidence=0.8
)
detector = vision.HandLandmarker.create_from_options(options)

# Configuración de dibujo manual (reemplazo ligero de drawing_utils)
def dibujar_puntos(frame, landmarks):
    for lm in landmarks:
        x = int(lm.x * frame.shape[1])
        y = int(lm.y * frame.shape[0])
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

# Ruta del video y configuración de la cámara
video_path = 'gato.mp4'
cap_cat = None
cap = cv2.VideoCapture(0)  # Abrir la cámara web
video_encendido = False

# Función para verificar si dos puntos están cerca en el espacio de la mano
def puntos_cerca(p1, p2, umbral=0.1):
    distancia = math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    return distancia < umbral

# Verificar si la mano está en un puño cerrado
def verificar_punio(lm):
    puntas = [8, 12, 16, 20]  # Puntas de los dedos
    base_palma = lm[0]  # Muñeca
    # Ajustamos un poco el umbral a 0.28 para que sea más responsivo a la distancia
    cerrados = [puntos_cerca(lm[p], base_palma, 0.28) for p in puntas]
    return all(cerrados)

# Verificar si la palma está completamente abierta
def verificar_palma_abierta(lm):
    puntas_bases = [(8, 6), (12, 10), (16, 14), (20, 18)]  # Puntas y bases de los dedos
    return all([lm[p].y < lm[b].y for p, b in puntas_bases])

# Bucle principal para la detección de gestos y control del video
while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)  # Efecto espejo
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Crear la imagen compatible con el nuevo MediaPipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    resultado = detector.detect(mp_image)

    hay_punio = False
    hay_palma = False

    # Si se detectan manos, procesamos los gestos
    if resultado.hand_landmarks:
        for hand_landmarks in resultado.hand_landmarks:
            dibujar_puntos(frame, hand_landmarks)  # Dibujar puntos en pantalla
            lm = hand_landmarks

            # Verificar si es un puño o una palma abierta
            if verificar_punio(lm):
                hay_punio = True
            elif verificar_palma_abierta(lm):
                hay_palma = True 

    # Control del video: Iniciar si detecta puño, detener si detecta palma
    if hay_punio and not video_encendido:
        if os.path.exists(video_path):
            cap_cat = cv2.VideoCapture(video_path)  # Abrir video
            if cap_cat.isOpened():
                video_encendido = True
                print("¡Puño detectado! Gato ON.")
        else:
            print(f"Error: No se encuentra el archivo de video '{video_path}' en la carpeta.")

    elif hay_palma and video_encendido:
        video_encendido = False  # Detener video
        if cap_cat: cap_cat.release()
        try:
            cv2.destroyWindow("Scubacat")
        except cv2.error:
            pass  # Evita errores si la ventana ya se había cerrado
        print("Palma detectada: Gato OFF.")

    # Mostrar el video si está encendido
    if video_encendido and cap_cat is not None:
        ret_v, frame_cat = cap_cat.read()
        if not ret_v:
            cap_cat.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reiniciar video si termina
            ret_v, frame_cat = cap_cat.read()

        if ret_v:
            frame_cat = cv2.resize(frame_cat, (400, 400))  # Redimensionar video
            cv2.imshow("Scubacat", frame_cat)  # Mostrar video

    cv2.imshow("Camara Principal", frame)  # Mostrar cámara en vivo

    # Salir del bucle si se presiona 'Esc'
    if cv2.waitKey(1) & 0xFF == 27: break

# Liberar recursos
cap.release()
if cap_cat: cap_cat.release()
cv2.destroyAllWindows()