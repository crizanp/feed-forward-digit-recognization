"""
Neural Network Visualizer — MNIST Digit Recognition
====================================================
Controls:
  T        — start / pause training
  D        — toggle Draw mode
  R        — clear drawing
  S        — save model weights
  SPACE    — predict from your drawing
  C        — reset accuracy counter
  ESC/Q    — quit
"""

import sys
import os
import numpy as np
import pandas as pd
import pygame
from pygame.locals import *
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim

from Objects import Box, Neuron, Connection

# ─────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────
print("Loading CSV...")
data = pd.read_csv("mnist_test.csv")

label_col = None
for col in data.columns:
    if "label" in col.lower():
        label_col = col
        break
if label_col is None:
    label_col = data.columns[0]
print(f"Label column: '{label_col}'")

labels   = data[label_col].values
features = data.drop(columns=[label_col]).values.astype(np.float32) / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
print(f"Train: {len(X_train)}  Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model     = MNISTNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ── Auto-load saved weights ──────────────────────────────────────
if os.path.exists("model_weights.pth"):
    model.load_state_dict(torch.load("model_weights.pth",
                                     map_location=torch.device("cpu")))
    model.eval()
    print(">>> Saved model loaded — no training needed!")
    print(">>> Press D to draw and SPACE to predict!")
else:
    print(">>> No saved model — press T to train, then S to save.")

def softmax_np(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def run_inference(pixel_array):
    with torch.no_grad():
        inp    = torch.tensor(pixel_array, dtype=torch.float32).unsqueeze(0)
        logits = model(inp)[0].numpy()
    p = softmax_np(logits)
    return int(np.argmax(p)), p

# ─────────────────────────────────────────────────────────────────
# PYGAME SETUP
# ─────────────────────────────────────────────────────────────────
pygame.init()

WIDTH, HEIGHT = 1280, 800
win   = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Neural Network Visualizer")
fnt   = pygame.font.SysFont("consolas", 20, bold=True)
fnt_s = pygame.font.SysFont("consolas", 14)
fnt_b = pygame.font.SysFont("consolas", 52, bold=True)
fnt_h = pygame.font.SysFont("consolas", 26, bold=True)
clk   = pygame.time.Clock()

BG     = (10, 12, 22)
WHITE  = (230, 235, 255)
GREY   = (100, 110, 140)
GREEN  = (50, 210, 80)
RED    = (220, 55, 55)
CYAN   = (50, 200, 220)
GOLD   = (255, 200, 50)
ORANGE = (255, 140, 30)
PURPLE = (160, 80, 255)

DIGIT_COLORS = [
    (255, 80, 80), (80, 180, 255), (80, 220, 100), (255, 200, 50),
    (190, 80, 255), (255, 130, 50), (50, 210, 200), (210, 210, 80),
    (150, 100, 255), (255, 80, 160),
]

# ─────────────────────────────────────────────────────────────────
# GRID LAYOUT
# ─────────────────────────────────────────────────────────────────
INPUT_SIZE = 28
GRID_W     = WIDTH // 4 - 10
CELL       = GRID_W / INPUT_SIZE
GRID_X     = 8
GRID_Y     = int(HEIGHT // 2 - GRID_W // 2)

box_list = []
for row in range(INPUT_SIZE):
    for col in range(INPUT_SIZE):
        x = GRID_X + col * CELL
        y = GRID_Y + row * CELL
        box_list.append(Box((x, y), CELL))

# ─────────────────────────────────────────────────────────────────
# NETWORK DIAGRAM
# ─────────────────────────────────────────────────────────────────
NET_X_START = WIDTH // 4 + 10
NET_X_END   = WIDTH - 130
NET_Y_TOP   = 40
NET_Y_BOT   = HEIGHT - 40

SHOW        = [20, 32, 20, 10]
LAYER_NAMES = ["Input\n(784)", "Hidden 1\n(128)", "Hidden 2\n(64)", "Output\n(10)"]

layer_xs = [
    NET_X_START + i * (NET_X_END - NET_X_START) // (len(SHOW) - 1)
    for i in range(len(SHOW))
]

def make_ys(n):
    if n == 1: return [(NET_Y_TOP + NET_Y_BOT) // 2]
    return [int(NET_Y_TOP + i * (NET_Y_BOT - NET_Y_TOP) / (n - 1)) for i in range(n)]

neural      = []
connections = []

for li, (n, lx) in enumerate(zip(SHOW, layer_xs)):
    layer = [Neuron(lx, y) for y in make_ys(n)]
    neural.append(layer)

for li in range(1, len(neural)):
    layer_conns = [Connection(a, b) for a in neural[li-1] for b in neural[li]]
    connections.append(layer_conns)

inp_idx = np.linspace(0, 783, SHOW[0], dtype=int)
h1_idx  = np.linspace(0, 127, SHOW[1], dtype=int)
h2_idx  = np.linspace(0,  63, SHOW[2], dtype=int)

def update_weights():
    W1 = model.fc1.weight.detach().cpu().numpy()
    W2 = model.fc2.weight.detach().cpu().numpy()
    W3 = model.fc3.weight.detach().cpu().numpy()
    for ci, conn in enumerate(connections[0]):
        ai, bi = ci // SHOW[1], ci % SHOW[1]
        conn.val = float(W1[h1_idx[bi], inp_idx[ai]])
    for ci, conn in enumerate(connections[1]):
        ai, bi = ci // SHOW[2], ci % SHOW[2]
        conn.val = float(W2[h2_idx[bi], h1_idx[ai]])
    for ci, conn in enumerate(connections[2]):
        ai, bi = ci // SHOW[3], ci % SHOW[3]
        conn.val = float(W3[bi, h2_idx[ai]])

def update_activations(pixel_array, probs):
    with torch.no_grad():
        x_t = torch.tensor(pixel_array, dtype=torch.float32).unsqueeze(0)
        a1  = torch.relu(model.fc1(x_t)).squeeze().numpy()
        a2  = torch.relu(model.fc2(
              torch.relu(model.fc1(x_t)))).squeeze().numpy()
    def norm(v): mx = v.max(); return v/mx if mx > 0 else v
    a1n = norm(a1); a2n = norm(a2)
    for i, n in enumerate(neural[0]): n.activation = float(pixel_array[inp_idx[i]])
    for i, n in enumerate(neural[1]): n.activation = float(a1n[h1_idx[i]])
    for i, n in enumerate(neural[2]): n.activation = float(a2n[h2_idx[i]])
    for i, n in enumerate(neural[3]): n.activation = float(probs[i])

def draw_text(surf, text, x, y, f, color=WHITE):
    surf.blit(f.render(text, True, color), (x, y))

update_weights()

# ─────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────
mode         = "stopped"
draw_mode    = False
user_canvas  = np.zeros(784, dtype=np.float32)
has_result   = False       # True only after SPACE is pressed
predicted    = -1
probs        = np.ones(10) * 0.1
target_label = None
batch_count  = 0
correct      = 0
epoch_count  = 0
batch_iter   = iter(train_loader)
sample_x     = np.zeros(784)
running      = True

# ─────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────
while running:
    clk.tick(30)
    win.fill(BG)

    # ── TRAINING ────────────────────────────────────────────────
    if mode == "train" and not draw_mode:
        try:
            batch_data, batch_labels = next(batch_iter)
        except StopIteration:
            batch_iter   = iter(train_loader)
            epoch_count += 1
            batch_data, batch_labels = next(batch_iter)

        sample_x = batch_data[0].numpy()
        for b, box in enumerate(box_list):
            box.val = float(sample_x[b])

        optimizer.zero_grad()
        output = model(batch_data)
        loss   = criterion(output, batch_labels)
        loss.backward()
        optimizer.step()

        logits       = output[0].detach().cpu().numpy()
        target_label = int(batch_labels[0].item())
        probs        = softmax_np(logits)
        predicted    = int(np.argmax(probs))
        has_result   = True

        update_weights()
        update_activations(sample_x, probs)

        batch_count += 1
        if predicted == target_label:
            correct += 1

    # ── DRAW CONNECTIONS ────────────────────────────────────────
    for layer_conns in connections:
        for conn in layer_conns:
            conn.draw(win)

    # ── DRAW NEURONS ────────────────────────────────────────────
    for li, layer in enumerate(neural):
        for ni, neuron in enumerate(layer):
            if li == len(neural) - 1:
                is_best = (ni == predicted and has_result)
                col = DIGIT_COLORS[ni] if is_best else (40, 40, 60)
                neuron.draw(win, color=col, radius=14)
                p_txt = fnt_s.render(
                    f"{probs[ni]*100:.1f}%" if has_result else "-- ",
                    True, DIGIT_COLORS[ni] if is_best else GREY)
                win.blit(p_txt, (neuron.x + 18, neuron.y - 8))
                d_txt = fnt.render(str(ni), True, DIGIT_COLORS[ni])
                win.blit(d_txt, (neuron.x - 8, neuron.y - 10))
            else:
                neuron.draw(win)

    # ── DRAW PIXEL GRID ─────────────────────────────────────────
    for box in box_list:
        box.draw(win)
    border_col = ORANGE if draw_mode else CYAN
    pygame.draw.rect(win, border_col,
                     (GRID_X-2, GRID_Y-2, GRID_W+4, GRID_W+4), 3)

    # ── LAYER LABELS ────────────────────────────────────────────
    for lx, name in zip(layer_xs, LAYER_NAMES):
        for row, line in enumerate(name.split("\n")):
            t = fnt_s.render(line, True, GREY)
            win.blit(t, (lx - t.get_width()//2, HEIGHT - 36 + row * 15))

    # ── HUD ─────────────────────────────────────────────────────
    hy = 10
    if draw_mode:
        # --- DRAW MODE HUD ---
        draw_text(win, "DRAW MODE", GRID_X, hy, fnt, ORANGE); hy += 30

        pixels_drawn = int((user_canvas > 0.05).sum())

        if not has_result:
            # Prompt user to draw and press SPACE
            draw_text(win, f"Pixels: {pixels_drawn}/784", GRID_X, hy, fnt_s, GREY); hy += 22
            pygame.draw.rect(win, (30, 80, 30),
                             (GRID_X, hy, GRID_W, 44), border_radius=8)
            pygame.draw.rect(win, GREEN,
                             (GRID_X, hy, GRID_W, 44), 2, border_radius=8)
            draw_text(win, "  SPACE = Predict", GRID_X + 10, hy + 12, fnt, GREEN)
            hy += 56
            draw_text(win, "R = clear drawing", GRID_X, hy, fnt_s, GREY); hy += 20
            draw_text(win, "D = exit draw mode", GRID_X, hy, fnt_s, GREY)
        else:
            # Show result
            draw_text(win, "RESULT:", GRID_X, hy, fnt_s, GREY); hy += 22
            big_col = DIGIT_COLORS[predicted]
            draw_text(win, str(predicted), GRID_X + 10, hy, fnt_b, big_col); hy += 65
            conf = probs[predicted] * 100
            conf_col = GREEN if conf > 70 else GOLD if conf > 40 else RED
            draw_text(win, f"Confidence: {conf:.1f}%", GRID_X, hy, fnt, conf_col); hy += 28

            # confidence bar
            bw = GRID_W
            pygame.draw.rect(win, (30, 35, 55), (GRID_X, hy, bw, 14), border_radius=4)
            pygame.draw.rect(win, conf_col,
                             (GRID_X, hy, int(bw * conf / 100), 14), border_radius=4)
            hy += 24

            draw_text(win, "R = draw again", GRID_X, hy, fnt_s, GREY); hy += 18
            draw_text(win, "D = exit draw mode", GRID_X, hy, fnt_s, GREY)

    else:
        # --- TRAINING HUD ---
        mode_col = GREEN if mode == "train" else RED
        draw_text(win, f"[T] {'TRAINING' if mode=='train' else 'PAUSED'}",
                  GRID_X, hy, fnt, mode_col); hy += 28
        if target_label is not None:
            draw_text(win, f"Target : {target_label}", GRID_X, hy, fnt, WHITE);  hy += 26
            draw_text(win, f"Predict: {predicted}",    GRID_X, hy, fnt,
                      GREEN if predicted == target_label else RED); hy += 26
            acc = (correct / batch_count * 100) if batch_count > 0 else 0
            draw_text(win, f"Accuracy: {acc:.1f}%  ({correct}/{batch_count})",
                      GRID_X, hy, fnt, GOLD); hy += 26
            draw_text(win, f"Batches: {batch_count}  Epoch: {epoch_count}",
                      GRID_X, hy, fnt_s, GREY)

    # ── BOTTOM HINT BAR ─────────────────────────────────────────
    hints = "T=Train/Pause   D=Draw digit   SPACE=Predict   R=Clear   S=Save model   ESC=Quit"
    ht = fnt_s.render(hints, True, (55, 60, 85))
    win.blit(ht, (GRID_X, HEIGHT - 18))

    # ── PREDICTION BOX TOP RIGHT ────────────────────────────────
    if has_result and predicted >= 0:
        rx = WIDTH - 120
        pygame.draw.rect(win, (18, 22, 38), (rx-10, 8, 125, 85), border_radius=8)
        pygame.draw.rect(win, DIGIT_COLORS[predicted],
                         (rx-10, 8, 125, 85), 2, border_radius=8)
        draw_text(win, "Prediction", rx, 12, fnt_s, GREY)
        bt = fnt_b.render(str(predicted), True, DIGIT_COLORS[predicted])
        win.blit(bt, (rx + 35, 26))

    pygame.display.flip()

    # ── EVENTS ──────────────────────────────────────────────────
    for event in pygame.event.get():
        if event.type == QUIT:
            running = False

        elif event.type == KEYDOWN:

            if event.key in (K_ESCAPE, K_q):
                running = False

            # T — train / pause
            elif event.key == K_t:
                if draw_mode:
                    draw_mode  = False
                    has_result = False
                mode = "stopped" if mode == "train" else "train"

            # D — toggle draw mode
            elif event.key == K_d:
                draw_mode = not draw_mode
                if draw_mode:
                    mode       = "stopped"
                    has_result = False
                    predicted  = -1
                    probs      = np.ones(10) * 0.1
                    user_canvas[:] = 0
                    for box in box_list: box.val = 0
                    print(">>> DRAW MODE ON  — draw then press SPACE to predict")
                else:
                    has_result = False
                    print(">>> DRAW MODE OFF")

            # SPACE — predict from drawing
            elif event.key == K_SPACE:
                if draw_mode and user_canvas.max() > 0.05:
                    predicted, probs = run_inference(user_canvas)
                    update_activations(user_canvas, probs)
                    has_result = True
                    print(f">>> Predicted: {predicted}  ({probs[predicted]*100:.1f}%)")
                elif draw_mode:
                    print(">>> Draw something first!")

            # R — clear canvas
            elif event.key == K_r:
                user_canvas[:] = 0
                for box in box_list: box.val = 0
                has_result = False
                predicted  = -1
                probs      = np.ones(10) * 0.1
                print(">>> Canvas cleared — draw again")

            # S — save model
            elif event.key == K_s:
                torch.save(model.state_dict(), "model_weights.pth")
                print(">>> Model saved to model_weights.pth")

            # C — reset stats
            elif event.key == K_c:
                batch_count = 0
                correct     = 0
                print(">>> Stats reset")

        # ── MOUSE DRAWING ────────────────────────────────────────
        elif event.type in (MOUSEMOTION, MOUSEBUTTONDOWN):
            if draw_mode and pygame.mouse.get_pressed()[0]:
                mx, my = pygame.mouse.get_pos()
                col = int((mx - GRID_X) / CELL)
                row = int((my - GRID_Y) / CELL)
                if 0 <= col < 28 and 0 <= row < 28:
                    for dr in range(-2, 3):
                        for dc in range(-2, 3):
                            r2, c2 = row + dr, col + dc
                            if 0 <= r2 < 28 and 0 <= c2 < 28:
                                dist = (dr*dr + dc*dc) ** 0.5
                                strength = max(0, 1 - dist / 2.5)
                                idx = r2 * 28 + c2
                                user_canvas[idx] = min(1.0,
                                    user_canvas[idx] + strength * 0.6)
                    for b, box in enumerate(box_list):
                        box.val = float(user_canvas[b])
                    # reset result when drawing changes
                    if has_result:
                        has_result = False
                        predicted  = -1
                        probs      = np.ones(10) * 0.1

pygame.quit()
sys.exit()