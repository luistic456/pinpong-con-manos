import cv2
import numpy as np
import mediapipe as mp

# ─────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────
ANCHO = 900
ALTO  = 600

RADIO_PELOTA = 16
RADIO_MAZO   = 40
POS_MAZO_X   = 60          # distancia al borde de cada mazo
UMBRAL_COL   = RADIO_PELOTA + RADIO_MAZO   # 56 px
VEL_INICIAL  = 8
VEL_REBOTE   = 13
VEL_MAX      = 16
VEL_MIN_Y    = 2.5         # evita que la pelota vaya totalmente horizontal
PUNTOS_GANAR = 5

GOL_ZONA_Y1  = 150
GOL_ZONA_Y2  = 450

# ─────────────────────────────────────────
#  ESTADO DEL JUEGO
# ─────────────────────────────────────────
x = float(ANCHO // 2)
y = float(ALTO  // 2)
vel_x = float(VEL_INICIAL)
vel_y = float(VEL_INICIAL * 0.6)

score_izq = 0
score_der = 0
ganador   = None
cooldown  = 0

# Flash de gol
gol_flash      = 0
gol_flash_lado = None   # "izq" | "der"

pala_izq_y = ALTO // 2
pala_der_y = ALTO // 2

# ─────────────────────────────────────────
#  MEDIAPIPE
# ─────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                          min_tracking_confidence=0.5)
mp_draw  = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la cámara.")

# ─────────────────────────────────────────
#  FUNCIONES
# ─────────────────────────────────────────
def reset_pelota(hacia_izq: bool = True):
    """Reinicia solo la pelota al centro, lanzada hacia el lado indicado."""
    global x, y, vel_x, vel_y, cooldown
    x, y   = float(ANCHO // 2), float(ALTO // 2)
    dir_x  = -1 if hacia_izq else 1
    vel_x  = dir_x * VEL_INICIAL
    vel_y  = VEL_INICIAL * 0.6
    cooldown = 20   # pausa breve antes de que la pelota arranque


def reset_todo():
    """Reinicia score y pelota (tecla R)."""
    global score_izq, score_der, ganador, gol_flash, gol_flash_lado
    score_izq = score_der = 0
    ganador   = None
    gol_flash = 0
    gol_flash_lado = None
    reset_pelota(hacia_izq=True)


def velocidad_minima_y():
    """Garantiza que vel_y no sea demasiado pequeña (evita pelota horizontal)."""
    global vel_y
    if abs(vel_y) < VEL_MIN_Y:
        vel_y = VEL_MIN_Y * (1 if vel_y >= 0 else -1)


def dibujar_campo(frame):
    """Dibuja línea central, círculo central y porterías."""
    # Línea central punteada
    for yy in range(0, ALTO, 30):
        cv2.line(frame, (ANCHO//2, yy), (ANCHO//2, min(yy+16, ALTO)), (255,255,255), 2)

    # Círculo central
    cv2.circle(frame, (ANCHO//2, ALTO//2), 70, (255,255,255), 2)

    # Porterías
    cv2.rectangle(frame, (0,     GOL_ZONA_Y1), (30,          GOL_ZONA_Y2), (0,140,255), 3)
    cv2.rectangle(frame, (ANCHO-30, GOL_ZONA_Y1), (ANCHO, GOL_ZONA_Y2), (0,140,255), 3)


def dibujar_elementos(frame):
    """Dibuja mazos, pelota y marcador."""
    # Mazos con borde
    cv2.circle(frame, (POS_MAZO_X,        pala_izq_y), RADIO_MAZO,   (0, 0, 200), -1)
    cv2.circle(frame, (POS_MAZO_X,        pala_izq_y), RADIO_MAZO,   (0, 0, 255),  2)

    cv2.circle(frame, (ANCHO-POS_MAZO_X, pala_der_y), RADIO_MAZO,   (0, 200,  0), -1)
    cv2.circle(frame, (ANCHO-POS_MAZO_X, pala_der_y), RADIO_MAZO,   (0, 255,  0),  2)

    # Pelota con brillo
    cv2.circle(frame, (int(x), int(y)), RADIO_PELOTA,   (0, 220, 220), -1)
    cv2.circle(frame, (int(x)-4, int(y)-4), 5, (255,255,255), -1)

    # Marcador con pastilla semitransparente de fondo
    texto_score = f"{score_izq}  :  {score_der}"
    (tw, th), _ = cv2.getTextSize(texto_score, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)
    pad_x, pad_y = 18, 10
    rx1 = ANCHO//2 - tw//2 - pad_x
    ry1 = 8
    rx2 = ANCHO//2 + tw//2 + pad_x
    ry2 = 8 + th + pad_y * 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 165, 255), 2)
    tx = ANCHO//2 - tw//2
    ty = 8 + th + pad_y - 2
    cv2.putText(frame, texto_score, (tx+2, ty+2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 5)
    cv2.putText(frame, texto_score, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3)


# ─────────────────────────────────────────
#  BUCLE PRINCIPAL
# ─────────────────────────────────────────
reset_todo()

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (ANCHO, ALTO))
    frame = cv2.flip(frame, 1)

    # ── Detección de manos ──────────────────
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            # Dibujar puntos y conexiones de la mano
            mp_draw.draw_landmarks(
                frame,
                handLms,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4),
                mp_draw.DrawingSpec(color=(255, 255, 0), thickness=2)
            )

            lm = handLms.landmark[9]   # nudillo central (punto 9 = base del dedo medio)
            cx = int(lm.x * ANCHO)
            cy = int(lm.y * ALTO)

            if cx < ANCHO // 2:
                # Cancha izquierda: rango completo vertical con margen del radio del mazo
                cy_izq = int(np.clip(cy, RADIO_MAZO, ALTO - RADIO_MAZO))
                pala_izq_y = int(pala_izq_y * 0.65 + cy_izq * 0.35)
            else:
                # Cancha derecha: rango completo vertical con margen del radio del mazo
                cy_der = int(np.clip(cy, RADIO_MAZO, ALTO - RADIO_MAZO))
                pala_der_y = int(pala_der_y * 0.65 + cy_der * 0.35)

    # ── Dibujo del campo ───────────────────
    dibujar_campo(frame)

    # ── Flash de gol ───────────────────────
    if gol_flash > 0:
        color_flash = (0, 80, 200) if gol_flash_lado == "der" else (0, 200, 80)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (ANCHO, ALTO), color_flash, -1)
        alpha = 0.25 * (gol_flash / 15)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        gol_flash -= 1

    # ── Cooldown ───────────────────────────
    if cooldown > 0:
        cooldown -= 1

    # ── Física del juego ───────────────────
    if ganador is None:
        if cooldown == 0:
            x += vel_x
            y += vel_y

            # Paredes superior e inferior
            if y <= RADIO_PELOTA:
                vel_y  = abs(vel_y)
                y      = float(RADIO_PELOTA + 2)
                velocidad_minima_y()
            elif y >= ALTO - RADIO_PELOTA:
                vel_y  = -abs(vel_y)
                y      = float(ALTO - RADIO_PELOTA - 2)
                velocidad_minima_y()

            # ── Colisión mazo izquierdo ────
            dx_i   = x - POS_MAZO_X
            dy_i   = y - pala_izq_y
            dist_i = np.hypot(dx_i, dy_i)

            if dist_i < UMBRAL_COL:
                dist_i = max(dist_i, 1.0)
                nx = dx_i / dist_i
                ny = dy_i / dist_i

                # La pelota siempre sale hacia la derecha desde el mazo izquierdo
                vel_x = abs(VEL_REBOTE * nx) if nx > 0 else VEL_REBOTE * 0.8
                vel_y = VEL_REBOTE * ny
                velocidad_minima_y()

                # Sacar la pelota fuera del radio de colisión
                x = POS_MAZO_X   + (UMBRAL_COL + 2) * nx
                y = pala_izq_y   + (UMBRAL_COL + 2) * ny
                cooldown = 8

            # ── Colisión mazo derecho ─────
            dx_d   = x - (ANCHO - POS_MAZO_X)
            dy_d   = y - pala_der_y
            dist_d = np.hypot(dx_d, dy_d)

            if dist_d < UMBRAL_COL:
                dist_d = max(dist_d, 1.0)
                nx = dx_d / dist_d
                ny = dy_d / dist_d

                # La pelota siempre sale hacia la izquierda desde el mazo derecho
                vel_x = -abs(VEL_REBOTE * nx) if nx < 0 else -VEL_REBOTE * 0.8
                vel_y = VEL_REBOTE * ny
                velocidad_minima_y()

                x = (ANCHO - POS_MAZO_X) + (UMBRAL_COL + 2) * nx
                y = pala_der_y           + (UMBRAL_COL + 2) * ny
                cooldown = 8

            # ── Límite de velocidad ───────
            vel_x = float(np.clip(vel_x, -VEL_MAX, VEL_MAX))
            vel_y = float(np.clip(vel_y, -VEL_MAX, VEL_MAX))

            # ── Goles ─────────────────────
            # Pelota sale por la izquierda → punto para la derecha
            if x < 0:
                if GOL_ZONA_Y1 < y < GOL_ZONA_Y2:
                    score_der      += 1
                    gol_flash       = 15
                    gol_flash_lado  = "der"
                reset_pelota(hacia_izq=False)

            # Pelota sale por la derecha → punto para la izquierda
            elif x > ANCHO:
                if GOL_ZONA_Y1 < y < GOL_ZONA_Y2:
                    score_izq      += 1
                    gol_flash       = 15
                    gol_flash_lado  = "izq"
                reset_pelota(hacia_izq=True)

            # ── Verificar ganador ─────────
            if score_izq >= PUNTOS_GANAR:
                ganador = "IZQUIERDA"
            elif score_der >= PUNTOS_GANAR:
                ganador = "DERECHA"

    # ── Dibujar elementos ──────────────────
    dibujar_elementos(frame)

    # ── Pantalla de ganador ────────────────
    if ganador:
        overlay = frame.copy()
        cv2.rectangle(overlay, (ANCHO//2 - 260, ALTO//2 - 70),
                                (ANCHO//2 + 260, ALTO//2 + 70), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        msg = f"{ganador} GANA!"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
        cv2.putText(frame, msg,
                    (ANCHO//2 - tw//2, ALTO//2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,255,100), 4)
        cv2.putText(frame, "Presiona R para jugar de nuevo",
                    (ANCHO//2 - 220, ALTO//2 + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

    # ── HUD instrucciones ──────────────────
    cv2.putText(frame, "R = reiniciar | ESC = salir",
                (10, ALTO - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

    cv2.imshow("Air Hockey con Manos", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:          # ESC
        break
    if key == ord('r'):
        reset_todo()

cap.release()
cv2.destroyAllWindows()